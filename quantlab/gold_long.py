"""Ronda 10: oro con historia larga (mensual, 1975–2026). TODO declarado antes de ver resultados.
Datos: oro mensual (datasets/gold-prices, promedios mensuales, 1833–hoy); plata y platino (Banco Mundial, 1960–2024);
tipo a 10 años (FRED GS10) e inflación (CPIAUCNS); letras del Tesoro (French RF). Se usa desde 1975 (oro libre en EE. UU.).
IMPORTANTE: los promedios mensuales crean autocorrelación artificial (efecto Working). Por eso TODA señal se decide con
datos hasta el mes t−1 y se aplica al rendimiento del mes t+1 (un mes de salto), así no se solapan.
Reglas (efectivo = letras): TSMOM n∈{1,3,6,9,12,18,24} (oro si su rentabilidad de n meses > la de las letras);
SMA m∈{3,6,9,10,12,18,24} (oro si precio > media de m meses); REAL n∈{3,6,12} (oro si el tipo real GS10 − inflación
interanual bajó en n meses).
Candidata 1 (tendencia): media de TSMOM{3,6,9,12} y SMA{6,10,12} → exposición 0–100%.
Candidata 2 (tendencia + tipos reales): media de candidata 1 y REAL{3,6,12}.
Coste 0,10% por cambio. IS 1975–1999, OOS 2000–. N = 1.320 + 17 + 2 = 1.339. Benchmark: oro comprar y mantener."""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
import requests

from .engine import deflated_sharpe
from .french import load
from .macro import fetch

ROOT = os.path.dirname(os.path.dirname(__file__))
GOLD_URL = "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv"
WB_URL = ("https://thedocs.worldbank.org/en/doc/5d903e848db1d1b83e0ec8f744e55570-0350012021/related/"
          "CMO-Historical-Data-Monthly.xlsx")
FEE = 0.001
IS_END, OOS_START = "1999-12-31", "2000-01-01"
TS, SMA, REAL = [1, 3, 6, 9, 12, 18, 24], [3, 6, 9, 10, 12, 18, 24], [3, 6, 12]
N_TRIALS = 1320 + len(TS) + len(SMA) + len(REAL) + 2


def _cache(name, fn):
    p = os.path.join(ROOT, "data", name)
    if not os.path.exists(p):
        fn().to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


def data():
    def gold():
        g = pd.read_csv(io.StringIO(requests.get(GOLD_URL, timeout=60).text))
        g.index = pd.to_datetime(g.pop("Date")) + pd.offsets.MonthEnd(0)
        return g.rename(columns={"Price": "oro"})

    def wb():
        df = pd.read_excel(io.BytesIO(requests.get(WB_URL, timeout=120).content), sheet_name="Monthly Prices", header=None)
        hdr = df.iloc[4].tolist(); body = df.iloc[6:]
        idx = pd.to_datetime(body[0].str.replace("M", "-"), format="%Y-%m") + pd.offsets.MonthEnd(0)
        out = pd.DataFrame({"plata": body[hdr.index("Silver")].values, "platino": body[hdr.index("Platinum")].values}, index=idx)
        return out.apply(pd.to_numeric, errors="coerce")

    def macro():
        gs10 = fetch("GS10"); cpi = fetch("CPIAUCNS")
        m = pd.DataFrame({"gs10": gs10, "cpi": cpi}); m.index = m.index + pd.offsets.MonthEnd(0)
        return m

    G = _cache("gold_monthly.csv", gold)["oro"]
    W = _cache("wb_metals_monthly.csv", wb)
    M = _cache("gs10_cpi_monthly.csv", macro)
    _, fac = load()
    rf = ((1 + fac["RF"]).resample("ME").prod() - 1)
    df = pd.concat([G, W, M, rf.rename("rf")], axis=1).loc["1974-01-01":]
    df["real"] = df["gs10"] - 100 * (df["cpi"] / df["cpi"].shift(12) - 1)
    return df


def sig_ts(px, rfm, n):
    return ((px / px.shift(n) - 1) > ((1 + rfm).rolling(n).apply(np.prod, raw=True) - 1)).astype(float)


def sig_sma(px, m):
    return (px > px.rolling(m).mean()).astype(float)


def sig_real(real, n):
    return (real < real.shift(n)).astype(float)


def run(px, rfm, expo, fee=FEE):
    """expo decidida con datos hasta t (t−1 efectivo por el salto), aplicada al rendimiento de t+1."""
    e = expo.shift(1)                      # salto de un mes (promedios mensuales)
    r = px.pct_change()
    held = e.shift(1)
    return (held * r + (1 - held) * rfm - e.diff().abs().shift(1) * fee).dropna()


def sharpe(r, rfm):
    ex = (r - rfm.reindex(r.index)).dropna(); return float(ex.mean() / ex.std() * np.sqrt(12)) if ex.std() > 0 else 0.0


def stats(r, rfm):
    eq = (1 + r).cumprod(); y = len(r) / 12
    return dict(cagr=eq.iloc[-1] ** (1 / y) - 1, sharpe=sharpe(r, rfm), vol=r.std() * np.sqrt(12), mdd=(eq / eq.cummax() - 1).min(),
                expo=np.nan)


def alpha(r, b, rfm):
    d = pd.concat([r - rfm, b - rfm], axis=1).dropna(); y, x = d.iloc[:, 0].values, d.iloc[:, 1].values
    X = np.column_stack([np.ones(len(x)), x]); be, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ be; se = np.sqrt(e.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0]); return be[0] * 12, be[0] / se, be[1]


def candidates(px, rfm, real):
    trend = (sum(sig_ts(px, rfm, n) for n in (3, 6, 9, 12)) + sum(sig_sma(px, m) for m in (6, 10, 12))) / 7
    c2 = (trend + sum(sig_real(real, n) for n in REAL) / 3) / 2 if real is not None else None
    return trend, c2


def main():
    df = data()
    px, rfm, real = df["oro"].dropna(), df["rf"], df["real"]
    rfm = rfm.reindex(px.index).ffill()
    df = df.loc[:px.index[-1]]
    IS, OOS = slice("1975-01-01", IS_END), slice(OOS_START, None)
    bh = px.pct_change().dropna().loc["1975":]
    print(f"Oro: {px.index[0].date()} → {px.index[-1].date()} (último {px.iloc[-1]:.0f} $)")
    grid = {f"TSMOM {n}m": sig_ts(px, rfm, n) for n in TS} | {f"SMA {m}m": sig_sma(px, m) for m in SMA} | \
           {f"REAL {n}m": sig_real(real.reindex(px.index), n) for n in REAL}
    g = pd.DataFrame([dict(regla=k, is_sr=sharpe(run(px, rfm, s).loc[IS], rfm), oos_sr=sharpe(run(px, rfm, s).loc[OOS], rfm))
                      for k, s in grid.items()])
    print(g.round(2).to_string(index=False))
    t1, t2 = candidates(px, rfm, real.reindex(px.index))
    C = {"C1 tendencia (ensemble 7)": run(px, rfm, t1), "C2 tendencia + tipos reales": run(px, rfm, t2)}
    rows = {**C, "Oro comprar y mantener": bh}
    for name, (a, b) in {"IS 1975–1999": ("1975", IS_END), "OOS 2000–": (OOS_START, None), "2000–2011": ("2000", "2011"),
                         "2012–2019": ("2012", "2019"), "2020–": ("2020", None), "Últimos 10 años": ("2016-11", None)}.items():
        print(f"\n== {name} ==")
        for k, r in rows.items():
            s = stats(r.loc[a:b], rfm); print(f"  {k:<30} anual {s['cagr']:6.1%}  Sharpe {s['sharpe']:5.2f}  vol {s['vol']:4.0%}  caída {s['mdd']:5.0%}")
    var = float(np.var(g.oos_sr / np.sqrt(12)))
    for name, r in C.items():
        expo = (t1 if name.startswith("C1") else t2)
        t = {}
        si, so = sharpe(r.loc[IS], rfm), sharpe(r.loc[OOS], rfm)
        t["1 fuera de muestra (OOS>0 y ≥50% IS)"] = so > 0 and so >= 0.5 * si
        t["2 walk-forward (Sharpe>0 en 2000–11, 2012–19, 2020–)"] = all(sharpe(r.loc[a:b], rfm) > 0 for a, b in (("2000", "2011"), ("2012", "2019"), ("2020", None)))
        t["3 comisiones x2"] = sharpe(run(px, rfm, expo, FEE * 2).loc[OOS], rfm) > 0
        dsr = deflated_sharpe((r - rfm.reindex(r.index)).loc[OOS].dropna(), N_TRIALS, var)
        t[f"4 Deflated Sharpe (N={N_TRIALS}) = {dsr:.3f} > 0,95"] = dsr > 0.95
        br = []
        for metal in ("plata", "platino"):
            mp = df[metal].dropna(); mr = rfm.reindex(mp.index).ffill()
            e1, e2 = candidates(mp, mr, real.reindex(mp.index))
            rr = run(mp, mr, e1 if name.startswith("C1") else e2).loc["1975":]
            br.append(sharpe(rr, mr) > sharpe(mp.pct_change().dropna().loc["1975":], mr))
        t[f"5 amplitud (mejora el Sharpe de plata y platino: {br})"] = all(br)
        nb = g[g.regla.str.match(r"(TSMOM|SMA) (3|6|9|10|12)m")]
        t[f"6 estabilidad (reglas de tendencia vecinas con OOS>0: {(nb.oos_sr > 0).mean():.0%} ≥ 80%)"] = (nb.oos_sr > 0).mean() >= 0.8
        a_all, tt, be = alpha(r, bh, rfm); a_o, t_o, _ = alpha(r.loc[OOS], bh.loc[OOS], rfm)
        t[f"7 alfa vs oro (t={tt:.1f} total, OOS {a_o:+.1%}/año t={t_o:.1f}, beta {be:.2f})"] = tt > 2 and a_o > 0
        print(f"\n== 7 pruebas: {name} ==");  [print(f"  {'PASA ' if v else 'FALLA'} {k}") for k, v in t.items()]
        print(f"  → pasa {sum(t.values())}/7 | exposición media al oro {expo.loc['1975':].mean():.0%}")
    return C, bh


if __name__ == "__main__":
    main()
