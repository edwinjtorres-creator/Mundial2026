"""Ejecución de la estrategia en Binance spot mediante ccxt.

Modos:
  dry      (por defecto) calcula y registra las órdenes, NO envía nada. No necesita claves.
  testnet  envía órdenes a testnet.binance.vision (dinero falso). Claves de testnet.
  live     dinero real. Exige --confirm-live y la variable QUANTLAB_LIVE=SI.

Claves: SOLO por variables de entorno (nunca en el repositorio):
  BINANCE_TESTNET_KEY / BINANCE_TESTNET_SECRET   o   BINANCE_KEY / BINANCE_SECRET
  La clave real debe tener SOLO permiso de trading spot (sin retiros) y restricción por IP.

Uso:
  python -m quantlab.live                       # simulación con capital ficticio de 10.000 USDT
  python -m quantlab.live --mode testnet
  python -m quantlab.live --mode live --confirm-live --max-capital 500
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(__file__))
LOG = os.path.join(ROOT, "results", "live_log.jsonl")
STATE = os.path.join(ROOT, "results", "live_state.json")
KILL = os.path.join(ROOT, "KILL")   # si este archivo existe, no se envía ninguna orden
QUOTE = "USDT"


@dataclass
class Limits:
    max_capital: float = 1_000.0        # USDT máximos que gestiona la estrategia (aunque haya más en la cuenta)
    max_order: float = 500.0            # USDT máximos por orden
    min_order: float = 15.0             # no operar diferencias menores (evita polvo y comisiones inútiles)
    max_slippage_bps: float = 30.0      # precio límite = último ± 0,30%
    max_daily_loss: float = 0.25        # caída del capital gestionado desde la última ejecución que detiene todo
    max_data_age_h: float = 30.0        # no operar si la última vela cerrada es más antigua
    max_turnover: float = 2.1           # suma de |órdenes| / capital; 2,0 = rotación completa legítima
    max_adv_frac: float = 0.02          # tope de posición: ≤ 2% del volumen diario medio (30 d) de cada moneda
    max_participation: float = 0.02     # tope de orden: ≤ 2% del volumen diario por moneda y ejecución


# ---------------------------------------------------------------- utilidades
def market_symbol(col: str) -> str:
    """'BTCUSDT' → 'BTC/USDT'; los tramos '#2' (relistados) se operan con el símbolo actual."""
    base = col.split("#")[0]
    assert base.endswith(QUOTE), col
    return f"{base[:-len(QUOTE)]}/{QUOTE}"


def log(event: dict):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    event = {"ts": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), **event}
    with open(LOG, "a") as f:
        f.write(json.dumps(event, ensure_ascii=False, default=float) + "\n")
    return event


def alert(msg: str):
    """Aviso. Por defecto imprime; con TELEGRAM_TOKEN y TELEGRAM_CHAT lo envía por Telegram."""
    print(msg)
    tok, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT")
    if tok and chat:
        try:
            import requests
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": msg[:4000]}, timeout=15)
        except Exception as e:
            print("aviso: Telegram falló:", e)


# ---------------------------------------------------------------- señal
def target_weights(refresh=True, top_n=20):
    """Pesos objetivo de la estrategia (la misma función que el backtest y el paper trading), la hora de la última
    vela y el volumen diario medio de 30 días (USDT) de cada mercado, para los topes de liquidez.
    top_n=20 es la estrategia congelada; top_n=10 es la versión para capitales grandes (ver QUANTLAB.md, capacidad)."""
    from .data import BROAD, load
    if refresh:
        for s in BROAD:
            try:
                load(s, "1d", refresh=True)
            except Exception:
                pass
    from .evolve import Lab
    from .final import ensemble_weights
    if top_n == 20:
        lab = Lab()
    else:
        from .universe import build
        lab = Lab(build(top_n=top_n))
    w = ensemble_weights(lab).iloc[-1]
    w = w[w > 1e-6]
    adv_s = lab.P["quote_volume"].rolling(30, min_periods=1).mean().iloc[-1]
    agg, adv = {}, {}
    for col, v in w.items():
        agg[market_symbol(col)] = agg.get(market_symbol(col), 0.0) + float(v)
        adv[market_symbol(col)] = float(adv_s.get(col, 0.0) or 0.0)
    return agg, lab.c.index[-1], adv


# ---------------------------------------------------------------- exchange
class PaperExchange:
    """Exchange simulado para el modo dry y para los tests. Imita filtros de Binance."""

    def __init__(self, prices: dict, balances: dict | None = None, markets: dict | None = None, fee=0.001):
        self.prices = prices
        self.bal = dict(balances or {QUOTE: 10_000.0})
        self.fee = fee
        self.markets = markets or {s: {"active": True, "limits": {"cost": {"min": 5.0}, "amount": {"min": 1e-8}},
                                       "precision": {"amount": 1e-8, "price": 1e-12}} for s in prices}
        self.orders = []

    def load_markets(self):
        return self.markets

    def fetch_balance(self):
        return {"free": dict(self.bal), "total": dict(self.bal)}

    def fetch_tickers(self, symbols=None):
        return {s: {"last": p} for s, p in self.prices.items() if symbols is None or s in symbols}

    def amount_to_precision(self, s, a):
        step = self.markets[s]["precision"]["amount"]
        return str(math.floor(a / step) * step)

    def price_to_precision(self, s, p):
        step = self.markets[s]["precision"]["price"]
        return str(round(p / step) * step)

    def create_order(self, symbol, type_, side, amount, price, params=None):
        base = symbol.split("/")[0]
        px = self.prices[symbol]
        cross = (side == "buy" and price >= px) or (side == "sell" and price <= px)
        filled = amount if cross else 0.0
        cost = filled * px
        if side == "buy":
            self.bal[QUOTE] = self.bal.get(QUOTE, 0) - cost * (1 + self.fee)
            self.bal[base] = self.bal.get(base, 0) + filled
        else:
            self.bal[base] = self.bal.get(base, 0) - filled
            self.bal[QUOTE] = self.bal.get(QUOTE, 0) + cost * (1 - self.fee)
        o = {"id": str(len(self.orders) + 1), "symbol": symbol, "side": side, "amount": amount,
             "filled": filled, "average": px if filled else None, "status": "closed" if filled else "canceled"}
        self.orders.append(o)
        return o


def connect(mode: str):
    import ccxt
    if mode == "testnet":
        key, sec = os.environ.get("BINANCE_TESTNET_KEY"), os.environ.get("BINANCE_TESTNET_SECRET")
    else:
        key, sec = os.environ.get("BINANCE_KEY"), os.environ.get("BINANCE_SECRET")
    if not key or not sec:
        raise SystemExit(f"Faltan las claves de {mode} en variables de entorno.")
    ex = ccxt.binance({"apiKey": key, "secret": sec, "enableRateLimit": True,
                       "options": {"defaultType": "spot"}})
    if mode == "testnet":
        ex.set_sandbox_mode(True)
    return ex


# ---------------------------------------------------------------- planificación
def portfolio(ex, symbols):
    bal = ex.fetch_balance()["total"]
    held = {f"{a}/{QUOTE}" for a, q in bal.items() if a != QUOTE and q and q > 0}
    universe = sorted(set(symbols) | (held & set(ex.load_markets())))
    tick = ex.fetch_tickers(universe) if universe else {}
    prices = {s: float(tick[s]["last"]) for s in universe if s in tick and tick[s].get("last")}
    qty = {s: float(bal.get(s.split("/")[0], 0) or 0) for s in prices}
    usdt = float(bal.get(QUOTE, 0) or 0)
    return usdt, qty, prices


def plan(target: dict, usdt: float, qty: dict, prices: dict, markets: dict, L: Limits, adv: dict | None = None):
    """Devuelve (órdenes, resumen). Ventas primero, luego compras. Solo toca activos del universo o ya mantenidos.
    adv: volumen diario medio (USDT) por mercado; si se da, se aplican los topes de liquidez (quantlab.liquidity)."""
    positions = {s: qty.get(s, 0.0) * prices[s] for s in prices}
    equity = usdt + sum(positions.values())
    capital = min(equity, L.max_capital)
    skipped = {s: "sin mercado en el exchange" for s in target if s not in markets or not markets[s].get("active", True)}
    tgt = {s: w for s, w in target.items() if s not in skipped and s in prices}
    capped = {}
    if adv and tgt:
        from .liquidity import cap_weights
        w0 = pd.Series(tgt, dtype=float)
        w1 = cap_weights(w0, pd.Series(adv, dtype=float), capital, L.max_adv_frac)
        capped = {s: round(float(w0[s] - w1[s]), 4) for s in w0.index if w0[s] - w1[s] > 1e-6}
        tgt = {s: float(v) for s, v in w1.items() if v > 1e-9}
    orders = []
    for s in prices:
        want = tgt.get(s, 0.0) * capital
        have = positions.get(s, 0.0)
        # fuera del capital gestionado no se toca nada salvo que la estrategia tenga ese activo como objetivo
        if s not in tgt and have > 0 and s not in target:
            want = 0.0
        diff = want - have
        if abs(diff) < L.min_order:
            continue
        side = "buy" if diff > 0 else "sell"
        total = min(abs(diff), have) if side == "sell" else abs(diff)
        close_all = side == "sell" and want == 0.0
        if adv and adv.get(s, 0) > 0 and total > L.max_participation * adv[s]:
            total = L.max_participation * adv[s]          # el resto se completa en las próximas ejecuciones
            close_all = False
        m = markets.get(s, {})
        min_cost = (m.get("limits", {}).get("cost", {}) or {}).get("min") or 0
        if total < max(min_cost or 0, L.min_order):
            continue
        # dividir en órdenes de como máximo max_order (el tope limita cada orden, no el objetivo)
        n = max(1, math.ceil(total / L.max_order))
        for i in range(n):
            part = total / n
            o = {"symbol": s, "side": side, "notional": round(part, 2), "price": prices[s]}
            if close_all:
                o["amount"] = qty[s] / n   # vender la cantidad exacta: sin restos
            orders.append(o)
    orders.sort(key=lambda o: o["side"] != "sell")
    turnover = sum(o["notional"] for o in orders) / capital if capital > 0 else 0
    summary = {"equity": round(equity, 2), "capital": round(capital, 2), "turnover": round(turnover, 3),
               "target": {s: round(w, 4) for s, w in tgt.items()}, "skipped": skipped,
               "liquidity_capped": capped}
    return orders, summary


def execute(ex, orders, L: Limits):
    fills = []
    for o in orders:
        s, side = o["symbol"], o["side"]
        slip = L.max_slippage_bps / 10_000
        limit = o["price"] * (1 + slip if side == "buy" else 1 - slip)
        amount = float(ex.amount_to_precision(s, o.get("amount", o["notional"] / o["price"])))
        price = float(ex.price_to_precision(s, limit))
        if amount <= 0:
            continue
        try:
            r = ex.create_order(s, "limit", side, amount, price, {"timeInForce": "IOC"})
            fills.append({"symbol": s, "side": side, "amount": amount, "limit": price,
                          "filled": r.get("filled"), "avg": r.get("average"), "status": r.get("status")})
        except Exception as e:
            fills.append({"symbol": s, "side": side, "error": str(e)[:300]})
        time.sleep(0.2)
    return fills


# ---------------------------------------------------------------- ciclo diario
def run(mode="dry", L: Limits = Limits(), ex=None, target=None, data_time=None, refresh=True, top_n=20, adv=None):
    if mode == "live" and os.environ.get("QUANTLAB_LIVE") != "SI":
        raise SystemExit("Modo live bloqueado: define QUANTLAB_LIVE=SI y pasa --confirm-live.")
    if target is None:
        target, data_time, adv = target_weights(refresh, top_n)
    age_h = (pd.Timestamp.now(tz="UTC") - (pd.Timestamp(data_time) + pd.Timedelta(days=1))).total_seconds() / 3600
    if ex is None:
        if mode == "dry":
            from .data import load
            px = {market_symbol(s): float(load(s.split("#")[0], "1d")["close"].iloc[-1]) for s in
                  [k.replace("/", "") for k in target] + ["BTCUSDT"]}
            ex = PaperExchange(px)
        else:
            ex = connect(mode)
    markets = ex.load_markets()
    usdt, qty, prices = portfolio(ex, list(target))
    orders, summary = plan(target, usdt, qty, prices, markets, L, adv)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    halts = []
    if os.path.exists(KILL):
        halts.append("interruptor KILL activado")
    if age_h > L.max_data_age_h:
        halts.append(f"datos viejos ({age_h:.0f} h)")
    if summary["turnover"] > L.max_turnover:
        halts.append(f"rotación {summary['turnover']:.2f} > {L.max_turnover}")
    prev = state.get(mode, {}).get("capital")
    if prev and summary["capital"] < prev * (1 - L.max_daily_loss):
        halts.append(f"caída {summary['capital']/prev-1:.0%} desde la última ejecución")
    fills = [] if halts else execute(ex, orders, L)
    # conciliación
    usdt2, qty2, prices2 = portfolio(ex, list(target))
    eq2 = usdt2 + sum(qty2[s] * prices2[s] for s in prices2)
    cap2 = min(eq2, L.max_capital)
    actual = {s: qty2[s] * prices2[s] / cap2 for s in prices2 if cap2 > 0 and qty2[s] * prices2[s] > 1}
    dev = max([abs(actual.get(s, 0) - summary["target"].get(s, 0)) for s in set(actual) | set(summary["target"])] or [0])
    errors = [f for f in fills if "error" in f]
    ev = log({"mode": mode, "data_time": str(pd.Timestamp(data_time).date()), "summary": summary, "orders": orders,
              "fills": fills, "halts": halts, "actual": {s: round(v, 4) for s, v in actual.items()},
              "max_deviation": round(dev, 4), "limits": asdict(L)})
    state[mode] = {"capital": summary["capital"], "ts": ev["ts"]}
    json.dump(state, open(STATE, "w"), indent=1)
    lines = [f"[quantlab {mode}] vela {ev['data_time']} · capital gestionado {summary['capital']:.2f} USDT",
             f"objetivo: {summary['target'] or '100% USDT'}",
             f"órdenes: {len(orders)} · ejecutadas: {sum(1 for f in fills if f.get('filled'))} · errores: {len(errors)}",
             f"desviación máx. vs objetivo: {dev:.1%}"]
    if summary["skipped"]:
        lines.append(f"sin mercado (se quedan en USDT): {list(summary['skipped'])}")
    if halts:
        lines.insert(0, "⛔ DETENIDO: " + "; ".join(halts))
    elif errors or dev > 0.05:
        lines.insert(0, "⚠ REVISAR: errores o desviación > 5%")
    alert("\n".join(lines))
    return ev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["dry", "testnet", "live"], default="dry")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--max-capital", type=float, default=Limits.max_capital)
    ap.add_argument("--max-order", type=float, default=Limits.max_order)
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--top-n", type=int, default=20, choices=[10, 20],
                    help="20 = estrategia congelada (la del paper trading); 10 = versión para capitales grandes")
    ap.add_argument("--max-adv-frac", type=float, default=Limits.max_adv_frac)
    ap.add_argument("--max-participation", type=float, default=Limits.max_participation)
    a = ap.parse_args(argv)
    if a.mode == "live" and not a.confirm_live:
        raise SystemExit("Para operar con dinero real pasa --confirm-live (y QUANTLAB_LIVE=SI).")
    run(a.mode, Limits(max_capital=a.max_capital, max_order=a.max_order, max_adv_frac=a.max_adv_frac,
                       max_participation=a.max_participation), refresh=not a.no_refresh, top_n=a.top_n)


if __name__ == "__main__":
    main()
