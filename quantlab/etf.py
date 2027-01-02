"""Momentum sectorial con ETFs Select Sector SPDR: validación con precios reales y paper trading semanal.

Regla (misma que la investigada con 12 sectores de Kenneth French, declarada de antemano):
  Cada semana, al cierre del último día hábil:
    para n ∈ {126,252} días, salto ∈ {0,21}, k ∈ {2,3}, tendencia ∈ {100,200}:
      si SPY > SMA(SPY, tendencia): comprar los k ETFs con mayor retorno a n días (saltando los últimos `salto`)
      si no: efectivo
    peso final = promedio de las 16 combinaciones. El efectivo cobra letras del Tesoro (BIL / FRED DTB3).

Uso (en tu ordenador; necesita `pip install yfinance`):
  python -m quantlab.etf validate            # backtest con precios reales de ETFs (1999 → hoy)
  python -m quantlab.etf paper               # ejecutar cada fin de semana: registra la semana y la nueva cartera
  python -m quantlab.etf signal              # cartera objetivo actual
  Opción --csv-dir CARPETA: usar CSV propios (TICKER.csv con columnas Date y Adj Close) en lugar de yfinance.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(__file__))
LOG = os.path.join(ROOT, "results", "etf_paper_log.csv")
STATUS = os.path.join(ROOT, "results", "etf_paper_status.json")
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "XLRE", "XLC"]
MARKET = "SPY"
CASH = "BIL"
FEE = 0.0005
ANN = 252
MEMBERS = [dict(n=n, skip=s, k=k, trend=t) for n, s, k, t in itertools.product([126, 252], [0, 21], [2, 3], [100, 200])]


# ------------------------------------------------------------------ datos
def load_prices(csv_dir: str | None = None, start="1998-12-01") -> pd.DataFrame:
    """Precios ajustados (dividendos incluidos) de sectores + SPY + BIL."""
    tickers = SECTORS + [MARKET, CASH]
    if csv_dir:
        out = {}
        for t in tickers:
            p = os.path.join(csv_dir, f"{t}.csv")
            if os.path.exists(p):
                d = pd.read_csv(p, parse_dates=["Date"]).set_index("Date")
                out[t] = d["Adj Close"] if "Adj Close" in d else d["Close"]
        px = pd.DataFrame(out)
    else:
        try:
            import yfinance as yf
        except ImportError as e:
            raise SystemExit("Instala yfinance (pip install yfinance) o usa --csv-dir") from e
        d = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
        px = d if isinstance(d, pd.DataFrame) else d.to_frame()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px.sort_index()


def cash_returns(px: pd.DataFrame) -> pd.Series:
    """Rentabilidad diaria del efectivo: BIL cuando existe; antes, letras a 3 meses de FRED (DTB3)."""
    r = pd.Series(0.0, index=px.index)
    try:
        from .macro import fetch
        tb = fetch("DTB3").reindex(px.index).ffill() / 100 / ANN
        r = tb.fillna(0.0)
    except Exception:
        pass
    if CASH in px:
        b = px[CASH].pct_change(fill_method=None)
        r = b.where(b.notna(), r)
    return r.fillna(0.0)


# ------------------------------------------------------------------ estrategia
def week_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("W-FRI")).max().values)


def weights(px: pd.DataFrame, members=MEMBERS, rebalance="weekly") -> pd.DataFrame:
    """Pesos objetivo decididos al cierre de cada día de rebalanceo (solo con datos hasta ese día)."""
    sec = px[[c for c in px.columns if c not in (MARKET, CASH)]]
    mkt = px[MARKET]
    acc = pd.DataFrame(0.0, index=px.index, columns=sec.columns)
    for p in members:
        mom = sec.shift(p["skip"]) / sec.shift(p["skip"] + p["n"]) - 1
        rk = mom.rank(axis=1, ascending=False)
        w = (rk <= p["k"]).astype(float) / p["k"]
        reg = (mkt > mkt.rolling(p["trend"]).mean()).astype(float)
        acc += w.mul(reg, axis=0)
    acc /= len(members)
    if rebalance == "weekly":
        we = week_ends(px.index)
        acc = acc.loc[we].reindex(px.index).ffill()
    return acc.fillna(0.0)


def backtest(px: pd.DataFrame, w: pd.DataFrame, rf: pd.Series, fee=FEE) -> pd.Series:
    ret = px[w.columns].pct_change(fill_method=None).fillna(0.0)
    held = w.shift(1).fillna(0.0)
    cash = (1 - held.sum(axis=1)).clip(lower=0)
    cost = (w.diff().abs().sum(axis=1) * fee).shift(1).fillna(0.0)
    return (held * ret).sum(axis=1) + cash * rf - cost


def stats(r: pd.Series, rf: pd.Series) -> dict:
    x = (r - rf).dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / ANN
    return {"sharpe_exceso": float(x.mean() / x.std() * math.sqrt(ANN)) if x.std() > 0 else 0.0,
            "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1), "maxdd": float((eq / eq.cummax() - 1).min()),
            "vol": float(r.std() * math.sqrt(ANN))}


# ------------------------------------------------------------------ comandos
def validate(px: pd.DataFrame):
    rf = cash_returns(px)
    w = weights(px)
    start = px[MARKET].dropna().index[0] + pd.Timedelta(days=380)
    r = backtest(px, w, rf).loc[start:]
    spy = px[MARKET].pct_change(fill_method=None).fillna(0).loc[start:]
    sec = px[[c for c in SECTORS if c in px]]
    ew = sec.pct_change(fill_method=None).mean(axis=1).fillna(0).loc[start:]
    rf = rf.loc[start:]
    print(f"Validación con ETFs reales: {r.index[0].date()} → {r.index[-1].date()} (todo posterior al diseño 1946–1999)")
    rows = {"Estrategia": r, "SPY": spy, "Sectores equiponderados": ew,
            "Estrategia comisiones x2": backtest(px, w, cash_returns(px), 2 * FEE).loc[start:]}
    for name, x in rows.items():
        s = stats(x, rf)
        print(f"  {name:<26} Sharpe exceso {s['sharpe_exceso']:.2f} | CAGR {s['cagr']:.1%} | "
              f"caída máx. {s['maxdd']:.0%} | vol {s['vol']:.0%}")
    yr = pd.DataFrame({"estrategia": r, "SPY": spy}).groupby(r.index.year).apply(lambda d: (1 + d).prod() - 1)
    print((yr * 100).round(1).to_string())
    print("Referencia esperada (12 sectores de French, 2000–2026): Sharpe exceso 0,66, CAGR 10,3%, caída −21%")
    return r, w


def signal(px: pd.DataFrame):
    w = weights(px, rebalance="none").iloc[-1]
    w = w[w > 1e-6].sort_values(ascending=False)
    mkt = px[MARKET]
    print(f"Datos hasta {px.index[-1].date()} | SPY {mkt.iloc[-1]:.2f} SMA100 {mkt.rolling(100).mean().iloc[-1]:.2f} "
          f"SMA200 {mkt.rolling(200).mean().iloc[-1]:.2f}")
    if w.empty:
        print("Cartera objetivo: 100% efectivo (letras del Tesoro / BIL)")
    else:
        for t, v in w.items():
            print(f"  {t:<5} {v:6.1%}")
        print(f"  efectivo {1 - w.sum():6.1%}")
    return w


def paper(px: pd.DataFrame, start: str | None = None, log_path=LOG, status_path=STATUS):
    """Registra cada semana cerrada: P&L con la cartera de la semana anterior y la nueva cartera.
    Solo añade filas; nunca reescribe las existentes."""
    rf = cash_returns(px)
    W = weights(px)                           # pesos decididos en cada cierre semanal
    daily = backtest(px, W, rf)               # mismo cálculo que el backtest
    we = week_ends(px.index)
    today = pd.Timestamp.now().normalize()
    we = we[we < today] if we[-1] >= today else we   # la semana en curso no está cerrada
    log = pd.read_csv(log_path, parse_dates=["semana"]) if os.path.exists(log_path) else pd.DataFrame()
    if len(log):
        last = log["semana"].max()
        todo = we[we > last]
    else:
        first = pd.Timestamp(start) if start else we[-1]
        todo = we[we >= first]
    rows = []
    cap = float(log.iloc[-1]["capital"]) if len(log) else 1.0
    prev = log.iloc[-1]["semana"] if len(log) else None
    for d in todo:
        if prev is None:
            pnl = 0.0                          # primera semana: solo se fija la cartera
        else:
            pnl = float((1 + daily.loc[(daily.index > prev) & (daily.index <= d)]).prod() - 1)
        cap *= 1 + pnl
        wd = W.loc[d]
        wd = wd[wd > 1e-6]
        spy = px[MARKET]
        rows.append({"semana": d.date().isoformat(), "pnl": round(pnl, 6), "capital": round(cap, 6),
                     "exposicion": round(float(wd.sum()), 4),
                     "spy": round(float(spy.loc[d]), 2), "spy_sma200": round(float(spy.rolling(200).mean().loc[d]), 2),
                     "pesos": json.dumps({k: round(float(v), 4) for k, v in wd.sort_values(ascending=False).items()})})
        prev = d
    if rows:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        pd.DataFrame(rows).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
    log = pd.read_csv(log_path)
    eq = log["capital"].astype(float)
    dd = float((eq / eq.cummax() - 1).min())
    status = {"semanas": len(log), "caida_max_papel": round(dd, 4), "estado": "ACTIVA", "motivos": []}
    if dd < -0.35:   # peor caída del backtest ≈ −21–24%; −35% queda fuera de lo normal
        status["motivos"].append("caída en papel peor que −35% (backtest ≈ −21%)")
    if len(log) >= 52:
        r = log["pnl"].astype(float)
        sr = r.mean() / r.std() * math.sqrt(52) if r.std() > 0 else 0
        status["sharpe_papel_52s"] = round(float(sr), 2)
    if status["motivos"]:
        status["estado"] = "DEGRADADA: no operar con dinero real"
    json.dump(status, open(status_path, "w"), ensure_ascii=False, indent=1)
    changed = len(log) >= 2 and log.iloc[-1]["pesos"] != log.iloc[-2]["pesos"]
    print(f"Semanas nuevas: {len(rows)} | última: {log.iloc[-1]['semana']} | capital papel {log.iloc[-1]['capital']:.4f}")
    print("Cartera objetivo:", log.iloc[-1]["pesos"], "| exposición", f"{log.iloc[-1]['exposicion']:.0%}")
    print("CAMBIO DE CARTERA:", "sí" if changed else "no")
    print("Monitor:", json.dumps(status, ensure_ascii=False))
    return status


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["validate", "paper", "signal"])
    ap.add_argument("--csv-dir")
    ap.add_argument("--start", help="primera semana del paper trading (por defecto, la última cerrada)")
    a = ap.parse_args(argv)
    px = load_prices(a.csv_dir)
    missing = [t for t in SECTORS + [MARKET] if t not in px or px[t].dropna().empty]
    if MARKET in missing:
        raise SystemExit("Falta SPY: no se puede calcular el régimen de mercado.")
    if missing:
        print("aviso: sin datos de", missing)
    {"validate": lambda: validate(px), "signal": lambda: signal(px),
     "paper": lambda: paper(px, a.start)}[a.cmd]()


if __name__ == "__main__":
    main()
