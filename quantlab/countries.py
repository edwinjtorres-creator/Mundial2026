"""Ronda 7: momentum entre países (22 bolsas desarrolladas, rentabilidades mensuales en USD, Kenneth French).
TODO declarado antes de ver resultados:
- Universo: 21 países del archivo F-F_International_Countries + EE. UU. (mercado de French). Solo países con dato ese mes.
- Diseño (IS) 1975–1999; prueba (OOS) 2000 en adelante. Coste 0,10% por operación. Efectivo = letras del Tesoro.
- Filtro de régimen: mercado mundial (media simple de los países disponibles) por encima de su media de `trend` meses.
- Candidata (ensemble fijo, 16 reglas): n∈{6,12} meses, skip∈{0,1}, k∈{3,5}, trend∈{6,10}, pesos iguales, mensual.
- Rejilla de reglas sueltas (120): n∈{1,3,6,9,12}, skip∈{0,1}, k∈{1,3,5,7}, filtro∈{ninguno,6,10}.
- Intentos previos 1.135 → N = 1.135 + 120 + 1 = 1.256.
Benchmarks: mundo a pesos iguales (comprar y mantener, rebalanceo mensual) y EE. UU."""
from __future__ import annotations

import io
import itertools
import os
import zipfile

import numpy as np
import pandas as pd
import requests

from .engine import deflated_sharpe
from .french import load

ROOT = os.path.dirname(os.path.dirname(__file__))
CACHE = os.path.join(ROOT, "data", "countries_monthly.csv.gz")
URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_International_Countries.zip"
FEE = 0.001
IS_END, OOS_START = "1999-12-31", "2000-01-01"
PRIOR_TRIALS = 1135
GRID = [dict(n=n, skip=s, k=k, trend=t) for n, s, k, t in itertools.product([1, 3, 6, 9, 12], [0, 1], [1, 3, 5, 7], [0, 6, 10])]
MEMBERS = [dict(n=n, skip=s, k=k, trend=t) for n, s, k, t in itertools.product([6, 12], [0, 1], [3, 5], [6, 10])]
N_TRIALS = PRIOR_TRIALS + len(GRID) + 1


def _parse(text: str) -> pd.Series:
    lines = text.splitlines()
    i = next(j for j, l in enumerate(lines) if l.strip().startswith("Mkt")) + 1
    rows = []
    for l in lines[i:]:
        p = l.split()
        if not p or not p[0].isdigit():
            break
        rows.append((p[0], float(p[1])))
    s = pd.Series({pd.Timestamp(d[:4] + "-" + d[4:] + "-01") + pd.offsets.MonthEnd(0): v for d, v in rows})
    return s.where(s > -99).div(100)


def monthly(refresh=False) -> tuple[pd.DataFrame, pd.Series]:
    if refresh or not os.path.exists(CACHE):
        z = zipfile.ZipFile(io.BytesIO(requests.get(URL, timeout=60).content))
        cols = {n.rsplit(".", 1)[0]: _parse(z.read(n).decode("latin-1")) for n in z.namelist() if n.lower().endswith(".dat")}
        df = pd.DataFrame(cols).sort_index()
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        df.to_csv(CACHE)
    df = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    _, fac = load()
    us = (1 + fac["Mkt-RF"] + fac["RF"]).resample("ME").prod() - 1
    rf = (1 + fac["RF"]).resample("ME").prod() - 1
    df["USA"] = us.reindex(df.index)
    df = df.loc[: df.dropna(how="all").index[-1]]
    return df, rf.reindex(df.index).fillna(0.0)


def weights(R: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Pesos decididos al cierre del mes t (con datos hasta t), aplicados al mes t+1."""
    idx = (1 + R.fillna(0)).cumprod().where(R.notna())
    mom = idx.shift(p["skip"]) / idx.shift(p["skip"] + p["n"]) - 1
    w = (mom.rank(axis=1, ascending=False) <= p["k"]).astype(float)
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * np.minimum(w.sum(axis=1), p["k"]).div(p["k"]).values[:, None]
    if p["trend"]:
        world = (1 + R.mean(axis=1)).cumprod()
        w = w.mul((world > world.rolling(p["trend"]).mean()).astype(float), axis=0)
    return w


def returns(R, rf, w, fee=FEE):
    wl = w.shift(1).fillna(0)
    gross = (wl * R.fillna(0)).sum(axis=1) + (1 - wl.sum(axis=1)) * rf
    return gross - w.diff().abs().sum(axis=1).fillna(0) * fee


def sharpe(r, rf):
    ex = (r - rf).dropna()
    return float(ex.mean() / ex.std() * np.sqrt(12)) if ex.std() > 0 else 0.0


def stats(r, rf):
    eq = (1 + r).cumprod(); yrs = len(r) / 12
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, sharpe=sharpe(r, rf), vol=r.std() * np.sqrt(12), mdd=(eq / eq.cummax() - 1).min())


def alpha_t(r, b, rf):
    y, x = (r - rf).dropna(), (b - rf).reindex((r - rf).dropna().index)
    X = np.column_stack([np.ones(len(x)), x.values]); beta, *_ = np.linalg.lstsq(X, y.values, rcond=None)
    res = y.values - X @ beta; se = np.sqrt(res.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0])
    return beta[0] * 12, beta[0] / se, beta[1]


def main():
    R, rf = monthly()
    R = R.loc["1975-01-01":]; rf = rf.loc[R.index]
    world = R.mean(axis=1)
    ens = sum(weights(R, p) for p in MEMBERS) / len(MEMBERS)
    cand = returns(R, rf, ens)
    IS, OOS = slice(None, IS_END), slice(OOS_START, None)
    print(f"Datos: {R.index[0].date()} → {R.index[-1].date()}, países: {R.shape[1]} (con dato al final: {int(R.iloc[-1].notna().sum())})")
    # rejilla
    g = []
    for p in GRID:
        r = returns(R, rf, weights(R, p))
        g.append(dict(**p, is_sr=sharpe(r.loc[IS], rf.loc[IS]), oos_sr=sharpe(r.loc[OOS], rf.loc[OOS])))
    g = pd.DataFrame(g)
    print("\nRejilla (120 reglas): Sharpe OOS mediano por filtro:", g.groupby("trend").oos_sr.median().round(2).to_dict(),
          "| % reglas con OOS>0:", f"{(g.oos_sr > 0).mean():.0%}")
    print("Top 5 IS de la rejilla y su OOS:"); print(g.sort_values("is_sr", ascending=False).head(5).round(2).to_string(index=False))
    # tabla
    rows = {"Candidata (ensemble 16)": cand, "Mundo pesos iguales": world, "EE. UU.": R["USA"]}
    for name, (a, b) in {"IS 1975–1999": (None, IS_END), "OOS 2000–": (OOS_START, None), "2000–2009": ("2000", "2009"),
                         "2010–2019": ("2010", "2019"), "2020–": ("2020", None), "Últimos 10 años": (str(R.index[-1].year - 9), None)}.items():
        print(f"\n== {name} ==")
        for k, r in rows.items():
            s = stats(r.loc[a:b], rf.loc[a:b]); print(f"  {k:<26} anual {s['cagr']:6.1%}  Sharpe {s['sharpe']:5.2f}  vol {s['vol']:4.0%}  caída {s['mdd']:5.0%}")
    # 7 pruebas
    t = {}
    si, so = sharpe(cand.loc[IS], rf.loc[IS]), sharpe(cand.loc[OOS], rf.loc[OOS])
    t["1 fuera de muestra (OOS>0 y ≥50% IS)"] = so > 0 and so >= 0.5 * si
    sub = [sharpe(cand.loc[a:b], rf.loc[a:b]) for a, b in (("2000", "2009"), ("2010", "2019"), ("2020", None))]
    t["2 walk-forward (Sharpe>0 en cada década OOS)"] = all(x > 0 for x in sub)
    t["3 comisiones x2"] = sharpe(returns(R, rf, ens, FEE * 2).loc[OOS], rf.loc[OOS]) > 0
    var = float(np.var(g.oos_sr.values / np.sqrt(12)))  # varianza real de los Sharpe por periodo de los intentos
    dsr = deflated_sharpe((cand - rf).loc[OOS], N_TRIALS, var)
    t[f"4 Deflated Sharpe (N={N_TRIALS}) = {dsr:.3f} > 0,95"] = dsr > 0.95
    rng = np.random.default_rng(0); hs = []
    for _ in range(50):
        cols = list(rng.choice(R.columns, size=R.shape[1] // 2, replace=False))
        e = sum(weights(R[cols], p) for p in MEMBERS) / len(MEMBERS)
        hs.append(sharpe(returns(R[cols], rf, e).loc[OOS], rf.loc[OOS]) > sharpe(R[cols].mean(axis=1).loc[OOS], rf.loc[OOS]))
    t[f"5 subuniversos (mitad de países al azar; gana al mundo en {np.mean(hs):.0%} ≥ 70%)"] = np.mean(hs) >= 0.7
    neigh = g[(g.n.isin([6, 9, 12])) & (g.k.isin([3, 5])) & (g.trend > 0)]
    t[f"6 estabilidad (vecinos con OOS>0: {(neigh.oos_sr > 0).mean():.0%} ≥ 80%)"] = (neigh.oos_sr > 0).mean() >= 0.8
    a_all, tt, beta = alpha_t(cand, world, rf); a_oos, t_oos, _ = alpha_t(cand.loc[OOS], world.loc[OOS], rf.loc[OOS])
    t[f"7 alfa vs mundo (t={tt:.1f} total, alfa OOS {a_oos:+.1%}/año, beta {beta:.2f})"] = tt > 2 and a_oos > 0
    print("\n== 7 pruebas =="); [print(f"  {'PASA ' if v else 'FALLA'} {k}") for k, v in t.items()]
    print(f"  → pasa {sum(t.values())}/7")
    # correlación con las otras estrategias (mensual)
    return cand, R, rf, t


if __name__ == "__main__":
    main()
