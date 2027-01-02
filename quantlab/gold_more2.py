"""Ronda 12: oro (III). TODO declarado antes de ver resultados. Mensual; salto de un mes en todas las señales.
H Rotación entre metales preciosos (oro, plata, platino; plata y platino hasta 2024): mantener los k con mayor
  rentabilidad de n meses, solo si esa rentabilidad > letras; si no, letras. Reglas sueltas n∈{3,6,12}, k=1 (3) y
  candidata ensemble n∈{3,6,9,12} × k∈{1,2} (1).
I Estrés de crédito: oro si el diferencial BAA − bono a 10 años (FRED BAA, GS10) subió en n meses; si no, letras. n∈{3,6} (2).
J Momentum dual: entre acciones EE. UU. y oro, el de mayor rentabilidad de n meses si supera a las letras. n∈{6,12} (2).
K Valoración: oro si su precio real (deflactado por IPC) < media de 120 meses (1); K2: ídem o tendencia C1 ≥ 50% (1).
N = 1.352 + 10 = 1.362. IS 1975–1999, OOS 2000–. Coste 0,10% por cambio."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .engine import deflated_sharpe
from .french import load
from .gold_long import _cache, alpha, candidates, data, sharpe, stats
from .gold_more import pnl
from .macro import fetch

IS_END, OOS_START = "1999-12-31", "2000-01-01"
N_TRIALS = 1352 + 10


def rotation(P, rfm, n, k):
    mom = P / P.shift(n) - 1
    bill = (1 + rfm).rolling(n).apply(np.prod, raw=True) - 1
    ok = mom.gt(bill, axis=0)
    rk = mom.where(ok).rank(axis=1, ascending=False)
    return (rk <= k).astype(float) / k


def main():
    df = data()
    px = df["oro"].dropna(); idx = px.index
    rfm = df["rf"].reindex(idx).ffill()
    _, fac = load()
    mkt_r = ((1 + fac["Mkt-RF"] + fac["RF"]).resample("ME").prod() - 1).reindex(idx)
    mkt = (1 + mkt_r.fillna(0)).cumprod()
    metals = pd.DataFrame({"oro": px, "plata": df["plata"].reindex(idx), "platino": df["platino"].reindex(idx)})
    end_m = metals[["plata", "platino"]].dropna().index[-1]
    Pm = metals.loc[:end_m]
    R = {}
    for n in (3, 6, 12):
        R[f"H rotación metales n{n} k1"] = pnl(Pm, rotation(Pm, rfm.loc[:end_m], n, 1), rfm.loc[:end_m])
    Wh = sum(rotation(Pm, rfm.loc[:end_m], n, k) for n, k in itertools.product((3, 6, 9, 12), (1, 2))) / 8
    R["H ensemble (candidata)"] = pnl(Pm, Wh, rfm.loc[:end_m])
    def spread():
        s = (fetch("BAA") - fetch("GS10")).rename("spread"); s.index = s.index + pd.offsets.MonthEnd(0); return s.to_frame()
    sp = _cache("baa_spread_monthly.csv", spread)["spread"].reindex(idx)
    one = lambda s: pd.DataFrame({"oro": s.fillna(0)})
    A = pd.DataFrame({"oro": px, "acciones": mkt})
    for n in (3, 6):
        R[f"I estrés crédito {n}m"] = pnl(A, one((sp > sp.shift(n)).astype(float)), rfm)
    for n in (6, 12):
        mo = A / A.shift(n) - 1
        bill = (1 + rfm).rolling(n).apply(np.prod, raw=True) - 1
        best = mo.fillna(-np.inf).idxmax(axis=1)
        ok = mo.max(axis=1) > bill
        W = pd.DataFrame({c: ((best == c) & ok).astype(float) for c in A.columns})
        R[f"J dual acciones/oro {n}m"] = pnl(A, W, rfm)
    real = px / df["cpi"].reindex(idx)
    cheap = (real < real.rolling(120).mean()).astype(float)
    R["K valoración (real < media 10 años)"] = pnl(A, one(cheap), rfm)
    c1, _ = candidates(px, rfm, df["real"].reindex(idx))
    R["K2 valoración o tendencia"] = pnl(A, one(((cheap > 0) | (c1 >= 0.5)).astype(float)), rfm)
    R["C1 tendencia (ronda 10)"] = pnl(A, one(c1), rfm)
    bh = px.pct_change().dropna()
    R["Oro comprar y mantener"] = bh
    R["Metales a partes iguales"] = Pm.pct_change().mean(axis=1).dropna()
    R["Mercado EE. UU."] = mkt_r.dropna()
    R["50% acciones / 50% oro"] = (0.5 * mkt_r + 0.5 * px.pct_change()).dropna()
    print(f"{'':<36}{'IS anual':>9}{'IS Sh':>7}{'OOS anual':>10}{'OOS Sh':>7}{'caída OOS':>10}{'10a Sh':>7}{'α oro OOS':>10}{'t':>5}  2000–11 / 2012–19 / 2020–")
    var = []
    for k, r in R.items():
        i, o, l10 = r.loc["1975":IS_END], r.loc[OOS_START:], r.loc["2016-12":]
        si, so, s10 = stats(i, rfm), stats(o, rfm), stats(l10, rfm)
        a, t, _ = alpha(o, bh.loc[OOS_START:], rfm)
        if k[0] in "HIJK":
            var.append(so["sharpe"] / np.sqrt(12))
        sub = " / ".join(f"{sharpe(r.loc[a_:b_], rfm):5.2f}" for a_, b_ in (("2000", "2011"), ("2012", "2019"), ("2020", None)))
        print(f"{k:<36}{si['cagr']:9.1%}{si['sharpe']:7.2f}{so['cagr']:10.1%}{so['sharpe']:7.2f}{so['mdd']:10.0%}{s10['sharpe']:7.2f}{a:+10.1%}{t:5.1f}  {sub}")
    v = float(np.var(var))
    print(f"\nDeflated Sharpe OOS (N={N_TRIALS}):  " + "  ".join(
        f"{k.split(' (')[0]}: {deflated_sharpe((R[k] - rfm.reindex(R[k].index)).loc[OOS_START:].dropna(), N_TRIALS, v):.2f}"
        for k in R if k[0] in "HIJK"))
    print(f"(plata y platino hasta {end_m.date()}: las reglas H terminan ahí)")
    return R


if __name__ == "__main__":
    main()
