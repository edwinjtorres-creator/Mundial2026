"""Ronda 8: opciones. Datos públicos de CBOE: índice PUT (vender cada mes puts at-the-money del S&P 500 cubiertos
con letras del Tesoro) y VIX. Reglas DECLARADAS antes de ver resultados:
  O1 PUT siempre.  O2 PUT si el mercado > su media de 200 días; si no, letras.  O3 PUT si VIX > su mediana de 252 días.
Fricción de implementación: −1% anual (los fondos que replican el índice, como PUTW, quedan por debajo de él).
CBOE solo publica datos diarios del PUT desde 2007 (antes hay puntos sueltos): no hay periodo de diseño;
las reglas, fijadas de antemano, se juzgan en 2008–2026. Intentos: 1.256 + 3 = 1.259. Benchmark: mercado EE. UU. (French)."""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
import requests

from .french import load

ROOT = os.path.dirname(os.path.dirname(__file__))
URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
DRAG = 0.01 / 252
N_TRIALS = 1259


def cboe(sym, refresh=False):
    path = os.path.join(ROOT, "data", f"cboe_{sym}.csv")
    if refresh or not os.path.exists(path):
        t = requests.get(URL.format(sym), timeout=60).text
        open(path, "w").write(t)
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.pop("DATE"), format="%m/%d/%Y")
    return df.iloc[:, -1].astype(float).rename(sym)


def main():
    put, vix = cboe("PUT"), cboe("VIX")
    _, fac = load()
    mkt = fac["Mkt-RF"] + fac["RF"]; rf = fac["RF"]
    put = put.loc["2007-01-01":]
    idx = put.index.intersection(mkt.index)
    pr = put.pct_change().reindex(idx).fillna(0) - DRAG
    m, f, v = mkt.reindex(idx).fillna(0), rf.reindex(idx).fillna(0), vix.reindex(idx).ffill()
    lvl = (1 + m).cumprod()
    on2 = (lvl > lvl.rolling(200).mean()).astype(float).shift(1).fillna(0)
    on3 = (v > v.rolling(252).median()).astype(float).shift(1).fillna(0)
    sw = lambda on: on * pr + (1 - on) * f - on.diff().abs().fillna(0) * 0.001
    R = {"Mercado EE. UU.": m, "O1 PUT siempre": pr, "O2 PUT con filtro de tendencia": sw(on2), "O3 PUT si VIX alto": sw(on3)}

    def st(r, rf_):
        ex = r - rf_; eq = (1 + r).cumprod(); y = len(r) / 252
        return eq.iloc[-1] ** (1 / y) - 1, ex.mean() / ex.std() * np.sqrt(252), r.std() * np.sqrt(252), (eq / eq.cummax() - 1).min()
    for name, (a, b) in {"2008–2026": ("2008", None: ), "2008": ("2008", "2008"),
                         "2020": ("2020", "2020"), "2022": ("2022", "2022"), "Últimos 10 años": ("2016-11", None)}.items():
        print(f"\n== {name} ==")
        for k, r in R.items():
            c, s, vo, d = st(r.loc[a:b], f.loc[a:b])
            print(f"  {k:<32} anual {c:6.1%}  Sharpe {s:5.2f}  vol {vo:4.0%}  caída {d:5.0%}")
    o = slice("2008", None)
    print("\n== OOS: alfa frente al mercado (regresión diaria) ==")
    for k in list(R)[1:]:
        y, x = (R[k] - f).loc[o], (m - f).loc[o]
        X = np.column_stack([np.ones(len(x)), x]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b; se = np.sqrt(e.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0])
        print(f"  {k:<32} alfa {b[0]*252:+.1%}/año  t={b[0]/se:4.1f}  beta {b[1]:.2f}")
    # prima de volatilidad: VIX frente a la volatilidad que luego hubo (21 días)
    rv = (m.rolling(21).std() * np.sqrt(252) * 100).shift(-21)
    d = pd.DataFrame({"vix": v, "rv": rv}).dropna()
    print(f"\nPrima de volatilidad 1990–2026: el VIX superó a la volatilidad posterior el {(d.vix > d.rv).mean():.0%} de los días;"
          f" diferencia media {(d.vix - d.rv).mean():.1f} puntos. Peores diferencias (el mercado se movió más de lo 'asegurado'):")
    print((d.vix - d.rv).nsmallest(3).round(1).to_string())
    return R


if __name__ == "__main__":
    main()
