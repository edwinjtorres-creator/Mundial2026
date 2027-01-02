"""Candidato sectorial declarado antes de mirar: ensemble sin optimizar de la familia superviviente
(n ∈ {126,252}, skip ∈ {0,21}, k ∈ {5,10}, tendencia del mercado ∈ {100,200}, rebalanceo semanal)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import engine as E
from .search import alpha_t
from .sectors import ANN, FEE, IS_END, IS_START, OOS_START, Sectors, ex_sharpe

MEMBERS = [dict(n=n, skip=s, k=k, rebal=5, trend=t)
           for n, s, k, t in itertools.product([126, 252], [0, 21], [5, 10], [100, 200])]
N_TRIALS = 1129 + 1


def ensemble(S):
    return sum(S.weights("xs_mom_regime", p) for p in MEMBERS) / len(MEMBERS)


def main():
    S = Sectors()
    rf, mk = S.rf, S.mkt
    w = ensemble(S)
    r = S.run(w)
    x = (r - rf).loc[IS_START:]
    xm = (mk - rf).loc[IS_START:]
    print("=== Ensemble momentum sectorial con filtro de mercado (16 miembros) ===")
    print(f"Sharpe exceso IS={ex_sharpe(r.loc[IS_START:IS_END], rf):.2f} OOS={ex_sharpe(r.loc[OOS_START:], rf):.2f} "
          f"| 1927–45={ex_sharpe(r.loc[:'1945'], rf):.2f}")
    print(f"Mercado:        IS={ex_sharpe(mk.loc[IS_START:IS_END], rf):.2f} OOS={ex_sharpe(mk.loc[OOS_START:], rf):.2f} "
          f"| 1927–45={ex_sharpe(mk.loc[:'1945'], rf):.2f}")
    from .sectors import FAMILIES, grid
    srd = []
    for fam, space in FAMILIES.items():
        for p in grid(space):
            xx = (S.run(S.weights(fam, p)) - rf).loc[IS_START:]
            srd.append(xx.mean() / xx.std())
    print(f"DSR: {E.deflated_sharpe(x, N_TRIALS, float(np.var(srd))):.3f} (N={N_TRIALS}, varianza real de {len(srd)} intentos)")
    a, t, b = alpha_t(x, xm); ao, to, _ = alpha_t((r - rf).loc[OOS_START:], (mk - rf).loc[OOS_START:])
    print(f"Alfa anual {a:.1%} (t={t:.1f}) beta {b:.2f} | OOS alfa {ao:.1%} (t={to:.1f})")
    print("\n== Sharpe en exceso por década: estrategia / mercado ==")
    for d in range(1930, 2030, 10):
        rr, mm = r.loc[str(d):str(d + 9)], mk.loc[str(d):str(d + 9)]
        if len(rr) > 200:
            print(f"  {d}s: {ex_sharpe(rr, rf):5.2f} / {ex_sharpe(mm, rf):5.2f}")
    print("\n== Años clave (retorno): estrategia / mercado ==")
    yr = pd.DataFrame({"s": r, "m": mk}).groupby(r.index.year).apply(lambda d: (1 + d).prod() - 1)
    for y in [1929, 1930, 1931, 1973, 1974, 1987, 2000, 2001, 2002, 2008, 2009, 2020, 2022, 2023, 2024, 2025, 2026]:
        if y in yr.index:
            print(f"  {y}: {yr.loc[y, 's']*100:6.1f}% / {yr.loc[y, 'm']*100:6.1f}%")
    rec = yr.loc[2016:]
    print(f"  Últimos 10 años: estrategia gana al mercado en {int((rec.s > rec.m).sum())} de {len(rec)} años")
    print("\n== Tortura ==")
    for q in [0, 20, 50, 100]:
        xx = x.drop(x.nlargest(q).index) if q else x
        print(f"  sin top {q:>3} días: Sharpe exceso {E.sharpe(xx, ANN):.2f}")
    for lag in [1, 2]:
        rl = S.run(w.shift(lag).fillna(0))
        print(f"  ejecución +{lag} día(s): OOS {ex_sharpe(rl.loc[OOS_START:], rf):.2f}")
    r2 = S.run(w, fee=2 * FEE)
    print(f"  comisiones x2: OOS {ex_sharpe(r2.loc[OOS_START:], rf):.2f} | x4: {ex_sharpe(S.run(w, fee=4 * FEE).loc[OOS_START:], rf):.2f}")
    print(f"  rotación anual ≈ {w.diff().abs().sum(axis=1).loc[IS_START:].sum() / ((len(w.loc[IS_START:])) / ANN):.1f}x el capital"
          f" | exposición media {w.sum(axis=1).loc[IS_START:].mean():.0%}")
    member_oos = [ex_sharpe(S.run(S.weights('xs_mom_regime', p)).loc[OOS_START:], rf) for p in MEMBERS]
    print(f"  miembros OOS: min {min(member_oos):.2f} mediana {np.median(member_oos):.2f} max {max(member_oos):.2f}")
    m, mo, mm = E.metrics(r.loc[IS_START:], ANN), E.metrics(r.loc[OOS_START:], ANN), E.metrics(mk.loc[OOS_START:], ANN)
    print(f"\nCAGR 1946–2026 {m['cagr']:.1%} maxDD {m['maxdd']:.0%} | OOS CAGR {mo['cagr']:.1%} maxDD {mo['maxdd']:.0%} "
          f"(mercado OOS CAGR {mm['cagr']:.1%} maxDD {mm['maxdd']:.0%})")
    last = w.iloc[-1]; last = last[last > 1e-6].sort_values(ascending=False)
    print("Cartera objetivo al", S.R.index[-1].date(), ":", {k: round(v, 3) for k, v in last.items()} or "efectivo")
    return r, w


def twelve():
    """Mismo ensemble en 12 sectores (≈ 11 ETFs Select Sector SPDR). k escalado a {2,3}. Declarado antes."""
    from .french import load12
    S = Sectors(load12())
    rf, mk = S.rf, S.mkt
    mem = [dict(n=n, skip=s, k=k, rebal=5, trend=t)
           for n, s, k, t in itertools.product([126, 252], [0, 21], [2, 3], [100, 200])]
    w = sum(S.weights("xs_mom_regime", p) for p in mem) / len(mem)
    r = S.run(w)
    ew = S.run(S.weights("equal_weight", {}))
    print("\n=== Mismo ensemble en 12 sectores (operable con ETFs sectoriales) ===")
    for name, x in [("Estrategia", r), ("12 sectores equiponderados", ew), ("Mercado", mk)]:
        m = E.metrics(x.loc[OOS_START:], ANN)
        print(f"  {name:<27} Sharpe exceso IS={ex_sharpe(x.loc[IS_START:IS_END], rf):.2f} "
              f"OOS={ex_sharpe(x.loc[OOS_START:], rf):.2f} | OOS CAGR {m['cagr']:.1%} maxDD {m['maxdd']:.0%}")
    ao, to, b = alpha_t((r - rf).loc[OOS_START:], (mk - rf).loc[OOS_START:])
    print(f"  OOS alfa {ao:.1%} (t={to:.1f}) beta {b:.2f} | comisiones x2 OOS {ex_sharpe(S.run(w, fee=2*FEE).loc[OOS_START:], rf):.2f}")
    last = w.iloc[-1]; last = last[last > 1e-6].sort_values(ascending=False)
    print("  Cartera objetivo al", S.R.index[-1].date(), ":", {k: round(v, 3) for k, v in last.items()} or "efectivo")


if __name__ == "__main__":
    main()
    twelve()
