"""Ronda 13: estrategias que NO son momentum. TODO declarado antes de ver resultados (13 reglas, N = 1.363 + 13 = 1.376).
Bolsa EE. UU. (Kenneth French): IS hasta 1999, OOS 2000–2026. Coste 0,05% por cambio; efectivo = letras.
 1 Halloween: acciones de noviembre a abril; letras de mayo a octubre.
 2 Cambio de mes: acciones el último día hábil del mes y los 3 primeros del siguiente; letras el resto.
 3 Volatilidad gestionada (tope 1x): peso mensual = min(1, 15% / volatilidad realizada del mes anterior).
 4 Volatilidad gestionada (tope 1,5x; lo prestado cuesta letras + 1%).
 5 Baja varianza (quintil inferior, value-weighted).   6 Baja beta (quintil inferior).
 7 Calidad: rentabilidad operativa alta (tercil superior).   8 Value: B/M alto (tercil superior).
 9 Dividendo alto: D/P tercil superior.
10 Curva de tipos: acciones si bono a 10 años − letra a 3 meses > 0 el mes anterior; si no, letras.
11 CAPE (Shiller): acciones si el CAPE del mes anterior < su mediana de 20 años; si no, letras.
Países (French, 22, mensual USD): 12 Value entre países: los 5 con mayor B/M del año Y, mantenidos de enero a diciembre
   de Y+1. IS 1976–1999, OOS 2000–2025. Benchmark: países a pesos iguales.
Cripto (Binance, diario): 13 Pares BTC/ETH: z-score de 30 días de log(ETH/BTC); z < −1 → 100% ETH, z > 1 → 100% BTC,
   si no 50/50. Coste 0,15%. IS 2018–2022, OOS 2023–. Benchmark: 50/50 BTC/ETH con rebalanceo diario."""
from __future__ import annotations

import io
import os
import zipfile

import numpy as np
import pandas as pd
import requests

from .engine import deflated_sharpe
from .french import load
from .macro import fetch

ROOT = os.path.dirname(os.path.dirname(__file__))
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
N_TRIALS = 1363 + 13
FEE = 0.0005


def _cache(name, fn):
    p = os.path.join(ROOT, "data", name)
    if not os.path.exists(p):
        fn().to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


def french_monthly(fname, col):
    def f():
        z = zipfile.ZipFile(io.BytesIO(requests.get(BASE + fname, timeout=120).content))
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
        h = next(i for i, l in enumerate(lines) if l.startswith(","))
        cols = [c.strip() for c in lines[h].split(",")[1:]]
        rows = []
        for l in lines[h + 1:]:
            p = [x.strip() for x in l.split(",")]
            if len(p) < 2 or not (p[0].isdigit() and len(p[0]) == 6):
                break
            rows.append(p)
        df = pd.DataFrame([r[1:] for r in rows], columns=cols,
                          index=pd.to_datetime([r[0] for r in rows], format="%Y%m") + pd.offsets.MonthEnd(0)).astype(float)
        return (df.where(df > -99) / 100)[[col]]
    return _cache(f"ff_{fname.split('.')[0]}_{col.replace(' ', '')}.csv", f).iloc[:, 0]


def shiller_cape():
    def f():
        x = pd.read_excel(io.BytesIO(requests.get("http://www.econ.yale.edu/~shiller/data/ie_data.xls", timeout=120).content),
                          sheet_name="Data", header=None)
        hr = next(i for i in range(20) if any(str(v).strip() == "CAPE" for v in x.iloc[i].values))
        ci = [j for j, v in enumerate(x.iloc[hr].values) if str(v).strip() == "CAPE"][0]
        body = x.iloc[hr + 1:, [0, ci]].dropna()
        body = body[pd.to_numeric(body[0], errors="coerce").notna()]
        d = body[0].astype(float)
        yr = d.astype(int); mo = ((d - yr) * 100).round().astype(int).clip(1, 12)
        idx = pd.to_datetime(dict(year=yr, month=mo, day=1)) + pd.offsets.MonthEnd(0)
        return pd.Series(pd.to_numeric(body[ci], errors="coerce").values, index=idx.values, name="cape").dropna().to_frame()
    return _cache("shiller_cape.csv", f)["cape"]


def country_bm():
    def f():
        z = zipfile.ZipFile(io.BytesIO(requests.get(BASE + "F-F_International_Countries.zip", timeout=120).content))
        out = {}
        for n in z.namelist():
            if not n.lower().endswith(".dat"):
                continue
            L = z.read(n).decode("latin-1").splitlines()
            i = next(j for j, l in enumerate(L) if l.startswith("Average of Annual"))
            h = next(j for j in range(i, i + 10) if L[j].strip().startswith("Firms"))
            s = {}
            for l in L[h + 1:]:
                p = l.split()
                if not p or not p[0].isdigit():
                    break
                s[int(p[0])] = float(p[2])
            out[n.rsplit(".", 1)[0]] = s
        return pd.DataFrame(out)
    p = os.path.join(ROOT, "data", "country_bm_annual.csv")
    if not os.path.exists(p):
        f().to_csv(p)
    return pd.read_csv(p, index_col=0)


def sh(r, rf, ann):
    ex = (r - rf).dropna(); return float(ex.mean() / ex.std() * np.sqrt(ann)) if ex.std() > 0 else 0.0


def st(r, rf, ann):
    r = r.dropna(); eq = (1 + r).cumprod(); y = len(r) / ann
    return eq.iloc[-1] ** (1 / y) - 1, sh(r, rf.reindex(r.index), ann), (eq / eq.cummax() - 1).min()


def alpha(r, b, rf, ann):
    d = pd.concat([r - rf, b - rf], axis=1).dropna(); y, x = d.iloc[:, 0].values, d.iloc[:, 1].values
    X = np.column_stack([np.ones(len(x)), x]); be, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ be; se = np.sqrt(e.var(ddof=2) * np.linalg.inv(X.T @ X)[0, 0]); return be[0] * ann, be[0] / se, be[1]


def us_rules():
    _, fac = load()
    md = fac["Mkt-RF"] + fac["RF"]; rfd = fac["RF"]
    R, rfm = {}, (1 + rfd).resample("ME").prod() - 1
    mkt_m = (1 + md).resample("ME").prod() - 1
    # 1 Halloween (mensual)
    on = pd.Series(mkt_m.index.month.isin([11, 12, 1, 2, 3, 4]).astype(float), index=mkt_m.index)
    R["1 Halloween"] = on * mkt_m + (1 - on) * rfm - on.diff().abs().fillna(0) * FEE
    # 2 Cambio de mes (diario)
    d = md.index; per = d.to_period("M")
    pos = pd.Series(range(len(d)), index=d).groupby(per).rank(method="first")
    cnt = pd.Series(1, index=d).groupby(per).transform("sum")
    tom = ((pos <= 3) | (pos == cnt)).astype(float)
    rd = tom * md + (1 - tom) * rfd - tom.diff().abs().fillna(0) * FEE
    R["2 Cambio de mes"] = (1 + rd).resample("ME").prod() - 1
    # 3-4 volatilidad gestionada
    rv = md.groupby(per).std().mul(np.sqrt(252)); rv.index = rv.index.to_timestamp("M")
    for cap, lab in ((1.0, "3 Vol. gestionada 1x"), (1.5, "4 Vol. gestionada 1,5x")):
        w = (0.15 / rv).clip(upper=cap).shift(1).reindex(mkt_m.index)
        fin = np.where(w <= 1, (1 - w) * rfm, (1 - w) * (rfm + 0.01 / 12))
        R[lab] = w * mkt_m + fin - w.diff().abs().fillna(0) * FEE
    # 5-9 carteras long-only
    for lab, fn, col in (("5 Baja varianza", "Portfolios_Formed_on_VAR_CSV.zip", "Lo 20"),
                         ("6 Baja beta", "Portfolios_Formed_on_BETA_CSV.zip", "Lo 20"),
                         ("7 Calidad (rentables)", "Portfolios_Formed_on_OP_CSV.zip", "Hi 30"),
                         ("8 Value (B/M alto)", "Portfolios_Formed_on_BE-ME_CSV.zip", "Hi 30"),
                         ("9 Dividendo alto", "Portfolios_Formed_on_D-P_CSV.zip", "Hi 30")):
        R[lab] = french_monthly(fn, col)
    # 10 curva de tipos
    gs10, tb = fetch("GS10"), fetch("TB3MS")
    spr = (gs10 - tb); spr.index = spr.index + pd.offsets.MonthEnd(0)
    on = (spr > 0).astype(float).shift(1).reindex(mkt_m.index)
    R["10 Curva de tipos"] = (on * mkt_m + (1 - on) * rfm - on.diff().abs().fillna(0) * FEE).where(on.notna())
    # 11 CAPE
    cape = shiller_cape()
    on = (cape < cape.rolling(240).median()).astype(float).where(cape.rolling(240).median().notna()).shift(1).reindex(mkt_m.index)
    R["11 CAPE"] = (on * mkt_m + (1 - on) * rfm - on.diff().abs().fillna(0) * FEE).where(on.notna())
    return R, mkt_m, rfm


def main():
    rows = []
    R, mkt, rfm = us_rules()
    allv = []
    def report(name, r, bench, rf, ann, is_, oos, subs):
        r = r.dropna()
        ci, si, di = st(r.loc[is_[0]:is_[1]], rf, ann); co, so, do = st(r.loc[oos:], rf, ann)
        cb, sb, db = st(bench.loc[oos:].reindex(r.loc[oos:].index), rf, ann)
        a, t, b = alpha(r.loc[oos:], bench.loc[oos:], rf.reindex(r.index), ann)
        subs_s = " / ".join(f"{sh(r.loc[x:y], rf.reindex(r.index), ann):5.2f}" for x, y in subs)
        allv.append(so / np.sqrt(ann))
        rows.append((name, r, rf, ann, oos))
        print(f"{name:<26}{str(r.index[0].year)+'–'+is_[1][:4]:>11}{ci:7.1%}{si:6.2f} |{co:7.1%}{so:6.2f}{do:6.0%} | bench {cb:6.1%}{sb:5.2f}{db:5.0%} | α {a:+6.1%} t={t:4.1f} β={b:.2f} | {subs_s}")
    print(f"{'':<26}{'IS':>11}{'anual':>7}{'Sh':>6} |{'OOS':>7}{'Sh':>6}{'caída':>6} | benchmark OOS        | alfa OOS frente al benchmark | Sharpe 2000–09 / 2010–19 / 2020–")
    subs = (("2000", "2009"), ("2010", "2019"), ("2020", None))
    for k, r in R.items():
        report(k, r, mkt, rfm, 12, ("1927", "1999-12-31"), "2000-01-01", subs)
    print(f"{'(mercado EE. UU.)':<26}", "OOS Sharpe", round(sh(mkt.loc["2000":], rfm, 12), 2))
    # 12 value entre países
    from .countries import monthly
    C, rfc = monthly(); C = C.loc["1976":]; rfc = rfc.loc[C.index]
    bm = country_bm()
    bm.columns = [c for c in bm.columns]
    W = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    for y in range(1975, C.index[-1].year):
        if y not in bm.index:
            continue
        row = bm.loc[y].dropna()
        row = row[[c for c in row.index if c in C.columns]]
        top = row.nlargest(5).index
        m = (C.index.year == y + 1)
        W.loc[m, top] = 1 / 5
    W = W.where(C.notna(), 0); W = W.div(W.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    rc = (W * C.fillna(0)).sum(axis=1) - W.diff().abs().sum(axis=1).fillna(0) * 0.001
    rc = rc.loc["1977":]
    report("12 Value entre países", rc, C.mean(axis=1), rfc, 12, ("1977", "1999-12-31"), "2000-01-01",
           (("2000", "2009"), ("2010", "2019"), ("2020", None)))
    # 13 pares BTC/ETH
    from .data import load as bload
    b = bload("BTCUSDT", "1d")["close"]; e = bload("ETHUSDT", "1d")["close"]
    px = pd.concat([b, e], axis=1, keys=["BTC", "ETH"]).dropna()
    lr = np.log(px.ETH / px.BTC); z = (lr - lr.rolling(30).mean()) / lr.rolling(30).std()
    we = pd.Series(np.where(z < -1, 1.0, np.where(z > 1, 0.0, 0.5)), index=px.index)
    W2 = pd.DataFrame({"ETH": we, "BTC": 1 - we}).shift(1)
    r2 = px.pct_change()
    rp = (W2 * r2).sum(axis=1) - W2.diff().abs().sum(axis=1).fillna(0) * 0.0015
    bench2 = r2.mean(axis=1)
    rp, bench2 = rp.iloc[31:], bench2.iloc[31:]
    rp.index = rp.index.tz_localize(None) if rp.index.tz is not None else rp.index
    bench2.index = rp.index
    report("13 Pares BTC/ETH", rp, bench2, pd.Series(0.0, index=rp.index), 365, ("2018", "2022-12-31"), "2023-01-01",
           (("2023", "2023"), ("2024", "2024"), ("2025", None)))
    v = float(np.var(allv))
    print(f"\nDeflated Sharpe OOS (N={N_TRIALS}): " + "  ".join(
        f"{n.split()[0]}: {deflated_sharpe((r - rf.reindex(r.index)).loc[o:].dropna(), N_TRIALS, v):.2f}" for n, r, rf, ann, o in rows))


if __name__ == "__main__":
    main()
