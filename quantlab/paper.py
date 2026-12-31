"""Paper trading hacia delante del candidato final (sin dinero real).

Cada ejecución procesa todas las velas diarias cerradas desde el último registro:
  1. P&L del día con los pesos fijados en el cierre anterior (comisiones 0,15% por lado).
  2. Nuevos pesos objetivo al cierre de hoy.
El registro (results/paper_log.csv) solo se amplía: las filas existentes no se reescriben nunca.
Incluye un monitor de degradación que compara lo observado con el backtest."""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from . import engine as E
from .data import BROAD, load
from .evolve import Lab
from .final import ensemble_weights

ROOT = os.path.dirname(os.path.dirname(__file__))
LOG = os.path.join(ROOT, "results", "paper_log.csv")
STATUS = os.path.join(ROOT, "results", "paper_status.json")
START = "2026-12-31"  # primer día de cierre hacia delante (después de la investigación)


def refresh():
    for s in BROAD:
        try:
            load(s, "1d", refresh=True)
        except Exception as e:
            print("aviso: no se actualizó", s, e)


def _fmt(w: pd.Series) -> str:
    w = w[w > 1e-6].sort_values(ascending=False)
    return json.dumps({k: round(float(v), 4) for k, v in w.items()})


def run(do_refresh=True):
    if do_refresh:
        refresh()
    lab = Lab()
    W = ensemble_weights(lab)
    ret = lab.ret.fillna(0.0)
    log = pd.read_csv(LOG, parse_dates=["fecha"]) if os.path.exists(LOG) else pd.DataFrame()
    last = log["fecha"].max().tz_localize("UTC") if len(log) else None
    days = W.index[W.index >= pd.Timestamp(START, tz="UTC")]
    if last is not None:
        days = days[days > last]
    rows = []
    prev_w = (pd.Series(json.loads(log.iloc[-1]["pesos"]), dtype=float) if len(log)
              else pd.Series(dtype=float))
    equity = float(log.iloc[-1]["capital"]) if len(log) else 1.0
    for d in days:
        w_prev = prev_w.reindex(W.columns).fillna(0.0)
        r_day = float((w_prev * ret.loc[d]).sum()) if len(log) or rows else 0.0
        w_new = W.loc[d].fillna(0.0)
        cost = float((w_new - w_prev).abs().sum() * E.FEE)
        pnl = r_day - cost
        equity *= 1 + pnl
        btc = lab.c["BTCUSDT"]
        rows.append({"fecha": d.date().isoformat(), "ret_dia": round(r_day, 6), "coste": round(cost, 6),
                     "pnl": round(pnl, 6), "capital": round(equity, 6),
                     "exposicion": round(float(w_new.sum()), 4),
                     "btc": round(float(btc.loc[d]), 2),
                     "btc_sma100": round(float(btc.rolling(100).mean().loc[d]), 2),
                     "pesos": _fmt(w_new)})
        prev_w = w_new[w_new > 1e-6]
    if rows:
        new = pd.DataFrame(rows)
        header = not os.path.exists(LOG)
        new.to_csv(LOG, mode="a", header=header, index=False)
    if not os.path.exists(LOG):
        print(f"Sin velas cerradas desde {START} todavía (último dato: {lab.c.index[-1].date()}). Nada que registrar.")
        return {"estado": "ESPERANDO_PRIMERA_VELA"}, False
    log = pd.read_csv(LOG)
    status = monitor(log, lab)
    json.dump(status, open(STATUS, "w"), ensure_ascii=False, indent=1)
    changed = len(log) >= 2 and log.iloc[-1]["pesos"] != log.iloc[-2]["pesos"]
    print(f"Días nuevos registrados: {len(rows)} | último cierre: {log.iloc[-1]['fecha']}")
    print(f"Capital papel: {log.iloc[-1]['capital']:.4f} | exposición: {log.iloc[-1]['exposicion']:.0%}")
    print("Pesos objetivo:", log.iloc[-1]["pesos"])
    print("CAMBIO DE CARTERA: sí" if changed else "CAMBIO DE CARTERA: no")
    print("Monitor:", json.dumps(status, ensure_ascii=False))
    return status, changed


def monitor(log: pd.DataFrame, lab: Lab) -> dict:
    """Degrada la estrategia si lo observado sale de lo que el backtest considera normal."""
    r = log["pnl"].astype(float)
    eq = log["capital"].astype(float)
    dd = float((eq / eq.cummax() - 1).min()) if len(eq) else 0.0
    bt = E.strat_returns(ensemble_weights(lab), lab.c).sum(axis=1).loc[lab.start:]
    bt_dd = float(((1 + bt).cumprod() / (1 + bt).cumprod().cummax() - 1).min())
    invested = r[log["exposicion"].astype(float).shift(1, fill_value=0) > 0]
    n = len(invested)
    status = {"dias": int(len(log)), "dias_invertido": int(n), "caida_max_papel": round(dd, 4),
              "caida_max_backtest": round(bt_dd, 4), "estado": "ACTIVA", "motivos": []}
    if dd < bt_dd:
        status["motivos"].append("caída en papel peor que la peor del backtest")
    if n >= 120:
        # Sharpe observado frente al esperado (backtest OOS 0,93) con su error estándar
        sr = invested.mean() / invested.std() * math.sqrt(365) if invested.std() > 0 else 0
        se = math.sqrt((1 + 0.5 * (0.93 / math.sqrt(365)) ** 2) / n) * math.sqrt(365)
        status["sharpe_papel"] = round(float(sr), 2)
        if sr < 0.93 - 2 * se:
            status["motivos"].append(f"Sharpe en papel {sr:.2f} más de 2 errores estándar bajo lo esperado")
    if status["motivos"]:
        status["estado"] = "DEGRADADA: no operar con dinero real"
    return status


if __name__ == "__main__":
    run()
