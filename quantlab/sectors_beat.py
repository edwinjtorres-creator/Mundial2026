"""Ronda 6: ¿se puede ganar al mercado con momentum sectorial? Variantes DECLARADAS ANTES de ver resultados.
Base = estrategia de quantlab.etf (12 sectores, ensemble 16 reglas, rebalanceo viernes, efectivo en letras del Tesoro).
  V1 siempre_invertida: mismo ranking de momentum, sin filtro de mercado (nunca en efectivo).
  V2 mercado_en_vez_de_efectivo: con filtro; cuando el filtro dice "fuera", se tiene el mercado en lugar de letras.
  V3 base_vol_mercado: la base escalada para tener la volatilidad del mercado (vol 63 días, apalancamiento máx. 1,5x).
  V4 v2_vol_mercado: V2 escalada igual.
  V5 base_1.4x (añadida tras ver que V3 casi no apalanca cuando está invertida): base con apalancamiento fijo 1,4x.
Apalancamiento: el dinero prestado cuesta letras del Tesoro + 1% anual. Coste 0,05% por operación.
IS 1946–1999 (diseño), OOS 2000–2026. Intentos previos: 1130 → N = 1134."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import etf
from .engine import deflated_sharpe
from .report_sectors import prices

PRIOR_TRIALS, N_NEW = 1130, 5
N_TRIALS = PRIOR_TRIALS + N_NEW
SPREAD = 0.01 / 252
MAXLEV = 1.5


def raw_weights(px, regime=True):
    sec = px[[c for c in px.columns if c != etf.MARKET]]
    mkt = px[etf.MARKET]
    acc = pd.DataFrame(0.0, index=px.index, columns=list(sec.columns) + [etf.MARKET])
    for p in etf.MEMBERS:
        mom = sec.shift(p["skip"]) / sec.shift(p["skip"] + p["n"]) - 1
        w = (mom.rank(axis=1, ascending=False) <= p["k"]).astype(float) / p["k"]
        on = (mkt > mkt.rolling(p["trend"]).mean()).astype(float) if regime else pd.Series(1.0, index=px.index)
        acc[sec.columns] += w.mul(on, axis=0)
        acc[etf.MARKET] += 1 - on if regime == "market" else 0.0
    acc /= len(etf.MEMBERS)
    we = etf.week_ends(px.index)
    return acc.loc[we].reindex(px.index).ffill().fillna(0.0)


def run(px, rf, w, lev=None):
    rets = px.pct_change().fillna(0)
    if lev is not None:
        w = w.mul(lev, axis=0)
    wl = w.shift(1).fillna(0)
    gross = (wl * rets[w.columns]).sum(axis=1)
    expo = wl.sum(axis=1)
    cash = (1 - expo)
    fin = np.where(cash >= 0, cash * rf, cash * (rf + SPREAD))
    cost = w.diff().abs().sum(axis=1).fillna(0) * etf.FEE
    return gross + fin - cost


def vol_scale(px, rf, w):
    r0 = run(px, rf, w)
    mkt = px[etf.MARKET].pct_change()
    ratio = mkt.rolling(63).std() / r0.rolling(63).std().replace(0, np.nan)
    lev = ratio.clip(upper=MAXLEV).fillna(1.0)
    we = etf.week_ends(px.index)
    return lev.loc[we].reindex(px.index).ffill().fillna(1.0)


def stats(r, rf):
    ex = r - rf.reindex(r.index).fillna(0)
    eq = (1 + r).cumprod(); yrs = len(r) / 252
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, sharpe=ex.mean() / ex.std() * np.sqrt(252),
                vol=r.std() * np.sqrt(252), mdd=(eq / eq.cummax() - 1).min())


def main():
    px, rf = prices()
    mkt = px[etf.MARKET].pct_change().fillna(0)
    base = raw_weights(px, True)
    v1 = raw_weights(px, False)
    v2 = raw_weights(px, "market")
    R = {"Mercado EE. UU.": mkt, "Base (actual)": run(px, rf, base), "V1 siempre invertida": run(px, rf, v1),
         "V2 mercado en vez de efectivo": run(px, rf, v2),
         "V3 base a vol. de mercado": run(px, rf, base, vol_scale(px, rf, base)),
         "V4 V2 a vol. de mercado": run(px, rf, v2, vol_scale(px, rf, v2)),
         "V5 base apalancada 1,4x": run(px, rf, base, pd.Series(1.4, index=px.index))}
    periods = {"IS 1946–1999": ("1946-01-01", "1999-12-31"), "OOS 2000–2026": ("2000-01-01", None),
               "Últimos 10 años": ("2016-10-31", None), "1927–1945 (no usado)": ("1927-07-01", "1945-12-31")}
    rows = []
    for name, r in R.items():
        for pn, (a, b) in periods.items():
            s = stats(r.loc[a:b], rf); rows.append(dict(estrategia=name, periodo=pn, **s))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for pn in periods:
        d = df[df.periodo == pn].set_index("estrategia")[["cagr", "sharpe", "vol", "mdd"]]
        print(f"\n== {pn} =="); print(d.round(3).to_string())
    # alfa OOS frente al mercado y DSR
    print("\n== OOS 2000–2026: exceso anual sobre el mercado, t del exceso, beta ==")
    o = slice("2000-01-01", None)
    for name, r in R.items():
        if name == "Mercado EE. UU.":
            continue
        d = (r - mkt).loc[o]; t = d.mean() / d.std() * np.sqrt(len(d))
        beta = np.cov(r.loc[o], mkt.loc[o])[0, 1] / mkt.loc[o].var()
        ex = (r - rf).loc[o]
        years = (1 + r.loc[o]).groupby(r.loc[o].index.year).prod() - (1 + mkt.loc[o]).groupby(mkt.loc[o].index.year).prod()
        print(f"{name:<32} exceso {d.mean()*252:+.2%}/año  t={t:4.1f}  beta={beta:.2f}  años que gana al mercado: {(years>0).mean():.0%}")
    return R, df


if __name__ == "__main__":
    main()
