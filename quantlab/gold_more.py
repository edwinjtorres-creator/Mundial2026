"""Ronda 11: más estrategias para el oro (mensual 1975–2026). TODO declarado antes de ver resultados.
Todas las señales esperan un mes extra (promedios mensuales / publicación de datos): ver quantlab.gold_long.run.
A Ratio oro/plata: oro por defecto; plata si z-score del ratio (ventana w) > z. w∈{36,60}, z∈{1,1.5} (4 reglas).
B Refugio: acciones (mercado EE. UU.) si mercado > media de m meses; si no, oro si la tendencia C1 ≥ 50%; si no, letras.
  m∈{10,12} (2). Comparación clave: el mismo timing con letras en lugar de oro.
C Dólar: oro si el dólar (TWEXMMTH hasta 2005, DTWEXAFEGS desde 2006, empalmados) bajó en n meses. n∈{6,12} (2).
D Inflación: oro si la inflación interanual > la de hace 12 meses (1) / > su media de 36 meses (1).
E Estacionalidad: oro solo en los meses del año con rentabilidad media > 0 en 1975–1999 (1).
F C1 (tendencia) escalada a volatilidad 10% (vol de 12 meses, máx. 1,5x) (1).
G Combinada: media de C1, C(12) y D(12 meses) (1).
N = 1.339 + 13 = 1.352. IS 1975–1999, OOS 2000–. Coste 0,10% por cambio."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .engine import deflated_sharpe
from .french import load
from .gold_long import _cache, alpha, candidates, data, sharpe, stats
from .macro import fetch

IS_END, OOS_START = "1999-12-31", "2000-01-01"
FEE = 0.001
N_TRIALS = 1339 + 13


def pnl(assets: pd.DataFrame, W: pd.DataFrame, rfm: pd.Series, fee=FEE):
    """W: pesos decididos con datos hasta t; salto de un mes; aplicados a t+1. El resto, en letras."""
    e = W.shift(1)
    held = e.shift(1)
    r = assets.pct_change()
    out = (held * r).sum(axis=1, min_count=1) + (1 - held.sum(axis=1)) * rfm - e.diff().abs().sum(axis=1).shift(1) * fee
    return out.loc[held.dropna(how="all").index].dropna()


def dollar():
    def f():
        a, b = fetch("TWEXMMTH"), fetch("DTWEXAFEGS")
        b = b.resample("ME").mean(); a.index = a.index + pd.offsets.MonthEnd(0)
        k = a.loc["2006-01":"2006-12"].mean() / b.loc["2006-01":"2006-12"].mean()
        return pd.concat([a.loc[:"2005-12"], b.loc["2006-01":] * k]).rename("usd").to_frame()
    return _cache("usd_monthly.csv", f)["usd"]


def main():
    df = data()
    px = df["oro"].dropna(); idx = px.index
    rfm = df["rf"].reindex(idx).ffill()
    _, fac = load()
    mkt_r = ((1 + fac["Mkt-RF"] + fac["RF"]).resample("ME").prod() - 1).reindex(idx)
    mkt = (1 + mkt_r.fillna(0)).cumprod()
    silver = df["plata"].reindex(idx)
    usd = dollar().reindex(idx)
    cpi = df["cpi"].reindex(idx); infl = cpi / cpi.shift(12) - 1
    c1, _ = candidates(px, rfm, df["real"].reindex(idx))
    A = pd.DataFrame({"oro": px, "plata": silver, "acciones": mkt})
    one = lambda s: pd.DataFrame({"oro": s.fillna(0)})
    R = {}
    ratio = px / silver
    for w in (36, 60):
        for z in (1.0, 1.5):
            zs = (ratio - ratio.rolling(w).mean()) / ratio.rolling(w).std()
            sw = (zs > z).astype(float).where(silver.notna())
            R[f"A ratio w{w} z{z}"] = pnl(A, pd.DataFrame({"oro": 1 - sw, "plata": sw}), rfm)
    for m in (10, 12):
        on = (mkt > mkt.rolling(m).mean()).astype(float)
        g = ((1 - on) * (c1 >= 0.5)).astype(float)
        R[f"B refugio m{m}"] = pnl(A, pd.DataFrame({"acciones": on, "oro": g}), rfm)
        R[f"(ref) timing m{m} con letras"] = pnl(A, pd.DataFrame({"acciones": on}), rfm)
    for n in (6, 12):
        R[f"C dólar {n}m"] = pnl(A, one((usd < usd.shift(n)).astype(float).where(usd.notna())), rfm)
    R["D inflación > hace 12m"] = pnl(A, one((infl > infl.shift(12)).astype(float)), rfm)
    R["D inflación > media 36m"] = pnl(A, one((infl > infl.rolling(36).mean()).astype(float)), rfm)
    mr = px.pct_change()
    good = mr.loc["1975":IS_END].groupby(mr.loc["1975":IS_END].index.month).mean() > 0
    # la decisión para el mes t+2 (por el salto) se toma en t: se marca el mes objetivo
    season = pd.Series([float(good.get(((d.month + 1) % 12) + 1, False)) for d in idx], index=idx)
    R["E estacionalidad"] = pnl(A, one(season), rfm)
    c1r = pnl(A, one(c1), rfm)
    vol = c1r.rolling(12).std() * np.sqrt(12)
    lev = (0.10 / vol).clip(upper=1.5).reindex(idx).shift(0)
    R["F C1 a vol 10%"] = pnl(A, one((c1 * lev).fillna(0)), rfm)
    dsig = (usd < usd.shift(12)).astype(float).fillna(0.5)
    R["G combinada"] = pnl(A, one((c1 + dsig + (infl > infl.shift(12)).astype(float)) / 3), rfm)
    R["C1 tendencia (ronda 10)"] = c1r
    bh = px.pct_change().dropna()
    R["Oro comprar y mantener"] = bh
    R["Mercado EE. UU."] = mkt_r.dropna()
    print("Meses 'buenos' según 1975–1999:", [m for m, v in good.items() if v])
    hdr = f"{'':<30}{'IS anual':>9}{'IS Sh':>7}{'OOS anual':>10}{'OOS Sh':>7}{'caída OOS':>10}{'10a anual':>10}{'10a Sh':>7}{'α oro OOS':>10}{'t':>5}"
    print(hdr)
    var = []
    for k, r in R.items():
        i, o, l10 = r.loc["1975":IS_END], r.loc[OOS_START:], r.loc["2016-12":]
        si, so, s10 = stats(i, rfm), stats(o, rfm), stats(l10, rfm)
        a, t, _ = alpha(o, bh.loc[OOS_START:], rfm)
        if not k.startswith(("(ref)", "Oro", "Mercado", "C1")):
            var.append(so["sharpe"] / np.sqrt(12))
        print(f"{k:<30}{si['cagr']:9.1%}{si['sharpe']:7.2f}{so['cagr']:10.1%}{so['sharpe']:7.2f}{so['mdd']:10.0%}{s10['cagr']:10.1%}{s10['sharpe']:7.2f}{a:+10.1%}{t:5.1f}")
    v = float(np.var(var))
    print(f"\nDeflated Sharpe OOS (N={N_TRIALS}):")
    for k in [k for k in R if k[0] in "ABCDEFG"]:
        o = (R[k] - rfm.reindex(R[k].index)).loc[OOS_START:].dropna()
        print(f"  {k:<30} {deflated_sharpe(o, N_TRIALS, v):.3f}")
    # décadas para las más prometedoras
    print("\nSharpe por subperiodo OOS:")
    for k in R:
        print(f"  {k:<30}" + "".join(f"{p}: {sharpe(R[k].loc[a:b], rfm):5.2f}   " for p, (a, b) in
                                      {"2000–11": ("2000", "2011"), "2012–19": ("2012", "2019"), "2020–": ("2020", None)}.items()))
    return R


if __name__ == "__main__":
    main()
