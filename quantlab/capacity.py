"""¿Cuánto capital admite la estrategia cripto? Simulación diaria con impacto de mercado y topes de liquidez.

Costes: comisión+deslizamiento 0,15% + impacto Y·σ·sqrt(orden/volumen diario) (modelo de raíz cuadrada, Y=1).
Escenarios: universo top 20 (la estrategia congelada) y top 10; sin topes y con topes de liquidez (quantlab.liquidity).
Es una medición de capacidad, no una búsqueda de estrategias: no cambia la estrategia en paper trading."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import engine as E
from .evolve import Lab
from .final import ensemble_weights
from .liquidity import ORDER_FRAC, POS_FRAC, cap_weights, impact_cost
from .universe import build


def simulate(lab, W, capital, start, capped=True, pos_frac=POS_FRAC, order_frac=ORDER_FRAC, fee=E.FEE):
    c = lab.c
    ret = c.pct_change(fill_method=None)
    adv = lab.P["quote_volume"].rolling(30, min_periods=1).mean()
    sig = ret.rolling(30, min_periods=10).std()
    dates = W.loc[start:].index
    h = pd.Series(0.0, index=c.columns); cash = float(capital)
    eq, costs, imp = [], 0.0, 0.0
    for i, d in enumerate(dates):
        if i > 0:
            r = ret.loc[d]
            dead = (h > 0) & r.isna()
            cash += float(h[dead].sum()); h[dead] = 0.0      # retirada: se vende al último precio
            h = h * (1 + r.fillna(0.0))
        E_ = cash + float(h.sum())
        w = W.loc[d].fillna(0.0)
        a = adv.loc[d].fillna(0.0)
        if capped:
            w = cap_weights(w, a, E_, pos_frac)
        tgt = w * E_
        tr = (tgt - h).where(c.loc[d].notna(), 0.0)
        if capped:
            lim = order_frac * a
            tr = tr.clip(lower=-lim, upper=lim)
            tr = tr.where(~((tgt == 0) & (h > 0) & (h <= lim)), -h)     # salida completa si cabe en el tope
        tr[tr.abs() < 15] = 0.0
        ic = impact_cost(tr.values, a.values, sig.loc[d].values)
        cost = float((tr.abs() * (fee + ic)).sum())
        h = h + tr; cash -= float(tr.sum()) + cost
        costs += cost; imp += float((tr.abs() * ic).sum())
        eq.append(cash + float(h.sum()))
    eq = pd.Series(eq, index=dates)
    return eq, costs, imp


def stats(eq):
    r = eq.pct_change().dropna(); yrs = len(r) / 365
    return dict(final=eq.iloc[-1], mult=eq.iloc[-1] / eq.iloc[0], cagr=(eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
                sharpe=r.mean() / r.std() * np.sqrt(365), mdd=(eq / eq.cummax() - 1).min())


def main():
    labs = {"top20": Lab(), "top10": Lab(build(top_n=10))}
    Ws = {k: ensemble_weights(v) for k, v in labs.items()}
    rows = []
    for start in ("2023-01-01",):
        for uni in ("top20", "top10"):
            for cap in (10_000, 1_000_000, 5_000_000, 20_000_000):
                for capped in (False, True):
                    eq, cost, imp = simulate(labs[uni], Ws[uni], cap, start, capped)
                    s = stats(eq)
                    rows.append(dict(universo=uni, capital=cap, topes="sí" if capped else "no", **s,
                                     impacto_pct_capital_ini=imp / cap))
                    print(f"{uni} {cap:>11,} topes={'sí' if capped else 'no'}: x{s['mult']:6.2f}  CAGR {s['cagr']:6.1%}  "
                          f"Sharpe {s['sharpe']:.2f}  caída {s['mdd']:.0%}  impacto {imp/cap:6.1%} del capital inicial", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = main()
    df.to_csv("results/capacidad.csv", index=False)
