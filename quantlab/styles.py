"""Ronda 9: momentum de estilos (factores long-only replicables con ETFs). TODO declarado antes de ver resultados.
Universo (8, carteras value-weighted de Kenneth French, diarias desde 1963-07): Pequeñas (ME Lo 30), Grandes (ME Hi 30),
Value (BE/ME Hi 30), Growth (BE/ME Lo 30), Rentables (OP Hi 30), Inversión conservadora (INV Lo 30),
Momentum (media de los deciles 8–10 de 12-2), Mercado.
Candidata (ensemble fijo, 16): n∈{21,63,126,252} días, k∈{2,3}, filtro mercado > media de {100,200} días; rebalanceo
semanal (viernes); coste 0,05%; efectivo = letras del Tesoro. Rejilla (60): n∈{5,21,63,126,252}, k∈{1,2,3,4}, filtro∈{0,100,200}.
IS 1963–1999, OOS 2000–. N = 1.259 + 60 + 1 = 1.320.
Prueba extra: alfa frente a "mercado con el mismo filtro" (¿aporta la rotación algo más que salir del mercado?)."""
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
CACHE = os.path.join(ROOT, "data", "styles_daily.csv.gz")
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {"ME": "Portfolios_Formed_on_ME_Daily_CSV.zip", "BM": "Portfolios_Formed_on_BE-ME_Daily_CSV.zip",
         "OP": "Portfolios_Formed_on_OP_Daily_CSV.zip", "INV": "Portfolios_Formed_on_INV_Daily_CSV.zip",
         "MOM": "10_Portfolios_Prior_12_2_Daily_CSV.zip"}
FEE, ANN = 0.0005, 252
IS_END, OOS_START = "1999-12-31", "2000-01-01"
GRID = [dict(n=n, k=k, trend=t) for n, k, t in itertools.product([5, 21, 63, 126, 252], [1, 2, 3, 4], [0, 100, 200])]
MEMBERS = [dict(n=n, k=k, trend=t) for n, k, t in itertools.product([21, 63, 126, 252], [2, 3], [100, 200])]
N_TRIALS = 1259 + len(GRID) + 1


def _first_block(text):
    lines = text.splitlines()
    h = next(i for i, l in enumerate(lines) if l.startswith(","))
    rows = []
    for l in lines[h + 1:]:
        p = [x.strip() for x in l.split(",")]
        if len(p) < 2 or not p[0].isdigit():
            break
        rows.append(p)
    df = pd.DataFrame([r[1:] for r in rows], index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d"),
                      columns=[c.strip() for c in lines[h].split(",")[1:]]).astype(float)
    return df.where(df > -99) / 100


def data(refresh=False):
    if refresh or not os.path.exists(CACHE):
        t = {}
        for k, f in FILES.items():
            z = zipfile.ZipFile(io.BytesIO(requests.get(BASE + f, timeout=120).content))
            t[k] = _first_block(z.read(z.namelist()[0]).decode("latin-1"))
        S = pd.DataFrame({"Pequeñas": t["ME"]["Lo 30"], "Grandes": t["ME"]["Hi 30"], "Value": t["BM"]["Hi 30"],
                          "Growth": t["BM"]["Lo 30"], "Rentables": t["OP"]["Hi 30"], "Inversión conservadora": t["INV"]["Lo 30"],
                          "Momentum": t["MOM"][["PRIOR 8", "PRIOR 9", "Hi PRIOR"]].mean(axis=1)})
        os.makedirs(os.path.dirname(CACHE), exist_ok=True); S.to_csv(CACHE)
    S = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    _, fac = load()
    S["Mercado"] = (fac["Mkt-RF"] + fac["RF"]).reindex(S.index)
    S = S.loc["1963-07-01":].dropna()
    return S, fac["RF"].reindex(S.index).fillna(0)


def week_ends(idx):
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("W-FRI")).last().values)


def weights(S, p):
    px = (1 + S).cumprod()
    mom = px / px.shift(p["n"]) - 1
    w = (mom.rank(axis=1, ascending=False) <= p["k"]).astype(float) / p["k"]
    if p["trend"]:
        m = px["Mercado"]; w = w.mul((m > m.rolling(p["trend"]).mean()).astype(float), axis=0)
    we = week_ends(S.index)
    return w.loc[we].reindex(S.index).ffill().fillna(0)


def returns(S, rf, w, fee=FEE):
    wl = w.shift(1).fillna(0)
    return (wl * S).sum(axis=1) + (1 - wl.sum(axis=1)) * rf - w.diff().abs().sum(axis=1).fillna(0) * fee


def sharpe(r, rf):
    ex = r - rf; return float(ex.mean() / ex.std() * np.sqrt(ANN))


def stats(r, rf):
    eq = (1 + r).cumprod(); y = len(r) / ANN
    return dict(cagr=eq.iloc[-1] ** (1 / y) - 1, sharpe=sharpe(r, rf), mdd=(eq / eq.cummax() - 1).min())


def alpha(r, b, rf):
    y, x = (r - rf).values, (b - rf).values
    X = np.column_stack([np.ones(len(x)), x]); be, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ be; se = np.sqrt(e.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0])
    return be[0] * ANN, be[0] / se, be[1]


def main():
    S, rf = data()
    print(f"Datos {S.index[0].date()} → {S.index[-1].date()}")
    IS, OOS = slice(None, IS_END), slice(OOS_START, None)
    ens = sum(weights(S, p) for p in MEMBERS) / len(MEMBERS)
    cand = returns(S, rf, ens)
    ew = S.mean(axis=1)
    timing = sum(returns(S[["Mercado"]], rf, weights(S[["Mercado"]], dict(n=1, k=1, trend=t))) for t in (100, 200)) / 2
    g = pd.DataFrame([dict(**p, is_sr=sharpe((r := returns(S, rf, weights(S, p))).loc[IS], rf.loc[IS]),
                           oos_sr=sharpe(r.loc[OOS], rf.loc[OOS])) for p in GRID])
    print("Rejilla: Sharpe OOS mediano por n:", g.groupby("n").oos_sr.median().round(2).to_dict())
    rows = {"Candidata (ensemble 16)": cand, "Mercado con filtro (solo timing)": timing, "Estilos a pesos iguales": ew, "Mercado": S["Mercado"]}
    for name, (a, b) in {"IS 1963–1999": (None, IS_END), "OOS 2000–2026": (OOS_START, None), "2000–2009": ("2000", "2009"),
                         "2010–2019": ("2010", "2019"), "2020–": ("2020", None), "Últimos 10 años": ("2016-11", None)}.items():
        print(f"\n== {name} ==")
        for k, r in rows.items():
            s = stats(r.loc[a:b], rf.loc[a:b]); print(f"  {k:<34} anual {s['cagr']:6.1%}  Sharpe {s['sharpe']:5.2f}  caída {s['mdd']:5.0%}")
    t = {}
    si, so = sharpe(cand.loc[IS], rf.loc[IS]), sharpe(cand.loc[OOS], rf.loc[OOS])
    t["1 fuera de muestra (OOS>0 y ≥50% IS)"] = so > 0 and so >= 0.5 * si
    t["2 walk-forward (Sharpe>0 en cada década OOS)"] = all(sharpe(cand.loc[a:b], rf.loc[a:b]) > 0 for a, b in (("2000", "2009"), ("2010", "2019"), ("2020", None)))
    t["3 comisiones x2"] = sharpe(returns(S, rf, ens, FEE * 2).loc[OOS], rf.loc[OOS]) > 0
    dsr = deflated_sharpe((cand - rf).loc[OOS], N_TRIALS, float(np.var(g.oos_sr / np.sqrt(ANN))))
    t[f"4 Deflated Sharpe (N={N_TRIALS}) = {dsr:.3f} > 0,95"] = dsr > 0.95
    rng = np.random.default_rng(0); wins = []
    for _ in range(40):
        cols = list(rng.choice([c for c in S.columns if c != "Mercado"], size=5, replace=False)) + ["Mercado"]
        e = sum(weights(S[cols], p) for p in MEMBERS) / len(MEMBERS)
        wins.append(sharpe(returns(S[cols], rf, e).loc[OOS], rf.loc[OOS]) > sharpe(S[cols].mean(axis=1).loc[OOS], rf.loc[OOS]))
    t[f"5 subuniversos (5 estilos al azar + mercado; gana en {np.mean(wins):.0%} ≥ 70%)"] = np.mean(wins) >= 0.7
    nb = g[g.n.isin([21, 63, 126, 252]) & g.k.isin([2, 3]) & (g.trend > 0)]
    t[f"6 estabilidad (vecinos OOS>0: {(nb.oos_sr > 0).mean():.0%} ≥ 80%)"] = (nb.oos_sr > 0).mean() >= 0.8
    a1, t1, b1 = alpha(cand, ew, rf); a2, t2, _ = alpha(cand.loc[OOS], ew.loc[OOS], rf.loc[OOS])
    t[f"7 alfa vs estilos iguales (t={t1:.1f}, OOS {a2:+.1%}/año, beta {b1:.2f})"] = t1 > 2 and a2 > 0
    print("\n== 7 pruebas =="); [print(f"  {'PASA ' if v else 'FALLA'} {k}") for k, v in t.items()]
    print(f"  → pasa {sum(t.values())}/7")
    for lab, sl in (("total", slice(None)), ("OOS", OOS)):
        a, tt, b = alpha(cand.loc[sl], timing.loc[sl], rf.loc[sl])
        print(f"  Extra ({lab}): alfa frente a 'mercado con filtro' {a:+.1%}/año, t={tt:.1f}, beta {b:.2f}")
    return cand


if __name__ == "__main__":
    main()
