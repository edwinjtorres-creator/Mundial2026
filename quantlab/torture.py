"""Pruebas adicionales para el mejor candidato."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import engine as E
from .search import run, OOS_START
from .strategies import FAMILIES, grid, CROSS_SECTIONAL
from .universe import build


def effective_trials(P, start):
    R = []
    for fam, (_, space) in FAMILIES.items():
        for p in grid(space):
            R.append(run(fam, p, P)[0].loc[start:])
    M = pd.concat(R, axis=1).fillna(0)
    C = np.corrcoef(M.values.T)
    C = np.nan_to_num(C)
    ev = np.linalg.eigvalsh(C)
    ev = ev[ev > 0]
    return M, ev.sum() ** 2 / (ev ** 2).sum()


def main(fam="xs_momentum_filtered", params=None):
    params = params or dict(n=14, k=3, rebal=1, trend=100)
    P = build()
    close = P["close"]
    start = close.index[0] + pd.Timedelta(days=365)
    r, ar = run(fam, params, P)
    r, ar = r.loc[start:], ar.loc[start:]
    bench = E.portfolio(close.pct_change(fill_method=None), P["mask"]).loc[start:]
    btc = close["BTCUSDT"].pct_change(fill_method=None).loc[start:].fillna(0)

    print("== Año a año (retorno) ==")
    yr = pd.DataFrame({"estrategia": r, "EW_top20": bench, "BTC": btc}).groupby(r.index.year).apply(lambda d: (1 + d).prod() - 1)
    print((yr * 100).round(0).to_string())

    print("\n== Concentración: Sharpe quitando los mejores días ==")
    for q in [0, 5, 10, 20, 50]:
        rr = r.drop(r.nlargest(q).index) if q else r
        print(f"  sin top {q:>2} días: SR={E.sharpe(rr):.2f}")
    bb = bench.drop(bench.nlargest(20).index)
    print(f"  (referencia EW sin top 20 días: SR={E.sharpe(bb):.2f})")

    print("\n== Contribución por activo (suma de retornos diarios) ==")
    contrib = ar.sum().sort_values(ascending=False)
    print("  top:", {k: round(v, 2) for k, v in contrib.head(6).items()})
    print("  peor:", {k: round(v, 2) for k, v in contrib.tail(4).items()})

    print("\n== Quitar cada uno de los 6 activos que más aportan ==")
    for s in contrib.head(6).index:
        Ps = {f: P[f].drop(columns=[s]) for f in P}
        rs, _ = run(fam, params, Ps)
        rs = rs.loc[start:]
        print(f"  sin {s:<10} SR={E.sharpe(rs):.2f}  OOS={E.sharpe(rs.loc[OOS_START:]):.2f}")

    print("\n== Retraso de ejecución ==")
    func = FAMILIES[fam][0]
    base = func(P, **params) / params["k"]
    for lag in [0, 1, 2]:
        pos = base.shift(lag).fillna(0).where(close.notna(), 0)
        a = E.strat_returns(pos, close).sum(axis=1).loc[start:]
        print(f"  +{lag} día(s): SR={E.sharpe(a):.2f} OOS={E.sharpe(a.loc[OOS_START:]):.2f}")

    print("\n== Rotación ==")
    pos = base.where(close.notna(), 0)
    to = pos.diff().abs().sum(axis=1).loc[start:]
    print(f"  rotación media diaria: {to.mean():.2f} (x capital) → coste anual aprox {to.mean()*365*E.FEE*100:.0f}%")
    print(f"  exposición media: {pos.sum(axis=1).loc[start:].mean():.2f}")

    print("\n== ¿Aporta la rotación o solo el filtro de régimen? ==")
    regime = (close["BTCUSDT"] > close["BTCUSDT"].rolling(params["trend"]).mean()).astype(float)
    ew = E.portfolio(E.strat_returns(P["mask"].astype(float).mul(regime, axis=0).where(P["mask"], 0), close), P["mask"]).loc[start:]
    btcf = E.strat_returns(regime.to_frame("BTCUSDT"), close[["BTCUSDT"]])["BTCUSDT"].loc[start:].fillna(0)
    print(f"  EW top20 con filtro régimen: SR={E.sharpe(ew):.2f} OOS={E.sharpe(ew.loc[OOS_START:]):.2f}")
    print(f"  BTC con filtro régimen:       SR={E.sharpe(btcf):.2f} OOS={E.sharpe(btcf.loc[OOS_START:]):.2f}")
    print(f"  Estrategia:                   SR={E.sharpe(r):.2f} OOS={E.sharpe(r.loc[OOS_START:]):.2f}")
    d = r - ew
    print(f"  diferencia (estrategia − EW filtrado): SR={E.sharpe(d):.2f} OOS={E.sharpe(d.loc[OOS_START:]):.2f}")

    print("\n== DSR con número efectivo de intentos ==")
    M, neff = effective_trials(P, start)
    srv = (M.mean() / M.std()).var()
    for n in [len(M.columns), int(round(neff))]:
        print(f"  N={n:>4}: DSR={E.deflated_sharpe(r, n, srv):.3f}")
    print(f"  N efectivo (autovalores) = {neff:.1f}")


if __name__ == "__main__":
    main()
