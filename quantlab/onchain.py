"""Ronda 16: datos on-chain de Bitcoin. TODO declarado antes de ver resultados (10 reglas, N = 1.390 + 10 = 1.400).
Fuentes gratuitas: Coin Metrics Community API (MVRV, direcciones activas, transacciones, hashrate, flujos y oferta en
exchanges, emisión en USD, precio) e índice de miedo y codicia (alternative.me, desde 2018).
Cada regla: BTC si se cumple la condición; si no, efectivo. Señal del día t aplicada desde el cierre de t+2 (2 días de
margen por la publicación). Coste 0,15% por cambio. IS 2012–2019, OOS 2020–2026. Benchmarks: BTC y filtro de tendencia
(media de BTC > SMA 50/100/200, como la estrategia congelada).
 O1 MVRV < 3.   O2 z-score de MVRV (365 d) < 1.   O3 flujo neto a exchanges (entradas − salidas, media 7 d) < 0.
 O4 oferta en exchanges a 30 días bajando.   O5 direcciones activas (30 d) > su media de 365 d.
 O6 transacciones (30 d) > su media de 365 d.   O7 hashrate 30 d > hashrate 60 d.
 O8 múltiplo de Puell (emisión USD / media 365 d) < 3.   O9 miedo y codicia (7 d) < 50.   O10 media de O1–O8."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import requests

from .engine import deflated_sharpe
from .nonmom import alpha, sh, st

ROOT = os.path.dirname(os.path.dirname(__file__))
CM = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
METRICS = ["PriceUSD", "CapMVRVCur", "AdrActCnt", "TxCnt", "HashRate", "FlowInExUSD", "FlowOutExUSD", "SplyExNtv", "IssTotUSD"]
N_TRIALS = 1400
FEE = 0.0015


def coinmetrics(refresh=False):
    p = os.path.join(ROOT, "data", "coinmetrics_btc.csv")
    if refresh or not os.path.exists(p):
        rows, tok = [], None
        while True:
            params = {"assets": "btc", "metrics": ",".join(METRICS), "frequency": "1d", "page_size": 10000,
                      "start_time": "2010-07-01"}
            if tok:
                params["next_page_token"] = tok
            j = requests.get(CM, params=params, timeout=120).json()
            rows += j["data"]; tok = j.get("next_page_token")
            if not tok:
                break
        df = pd.DataFrame(rows)
        df.index = pd.to_datetime(df.pop("time")).dt.tz_localize(None).dt.normalize()
        df = df[[c for c in METRICS if c in df.columns]].apply(pd.to_numeric, errors="coerce")
        df.to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


def fear_greed(refresh=False):
    p = os.path.join(ROOT, "data", "fear_greed.csv")
    if refresh or not os.path.exists(p):
        j = requests.get("https://api.alternative.me/fng/?limit=0&format=json", timeout=60).json()["data"]
        s = pd.Series({pd.Timestamp(int(d["timestamp"]), unit="s").normalize(): float(d["value"]) for d in j}).sort_index()
        s.rename("fng").to_frame().to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)["fng"]


def main():
    D = coinmetrics()
    px = D["PriceUSD"].dropna()
    D = D.reindex(px.index)
    r = px.pct_change()
    fng = fear_greed().reindex(px.index)
    mv = D["CapMVRVCur"]
    net = (D["FlowInExUSD"] - D["FlowOutExUSD"]).rolling(7).mean()
    puell = D["IssTotUSD"] / D["IssTotUSD"].rolling(365).mean()
    S = {
        "O1 MVRV < 3": mv < 3,
        "O2 MVRV z-score < 1": ((mv - mv.rolling(365).mean()) / mv.rolling(365).std()) < 1,
        "O3 Flujo neto a exchanges < 0": net < 0,
        "O4 Oferta en exchanges bajando": D["SplyExNtv"] < D["SplyExNtv"].shift(30),
        "O5 Direcciones activas crecen": D["AdrActCnt"].rolling(30).mean() > D["AdrActCnt"].rolling(365).mean(),
        "O6 Transacciones crecen": D["TxCnt"].rolling(30).mean() > D["TxCnt"].rolling(365).mean(),
        "O7 Hash ribbons": D["HashRate"].rolling(30).mean() > D["HashRate"].rolling(60).mean(),
        "O8 Puell < 3": puell < 3,
        "O9 Miedo (F&G < 50)": fng.rolling(7).mean() < 50,
    }
    valid = {"O3 Flujo neto a exchanges < 0": net.notna(), "O4 Oferta en exchanges bajando": D["SplyExNtv"].shift(30).notna(),
             "O9 Miedo (F&G < 50)": fng.rolling(7).mean().notna()}
    E = {k: v.astype(float).where(valid.get(k, pd.Series(True, index=px.index))) for k, v in S.items()}
    E["O10 Combinada (O1–O8)"] = pd.concat([E[k] for k in list(E)[:8]], axis=1).mean(axis=1)
    trend = sum((px > px.rolling(n).mean()).astype(float) for n in (50, 100, 200)) / 3
    E["(ref) Filtro de tendencia"] = trend
    run = lambda e: (e.shift(2) * r + 0 - e.diff().abs().shift(1).fillna(0) * FEE)
    R = {k: run(e).where(e.shift(2).notna()) for k, e in E.items()}
    R["(ref) BTC comprar y mantener"] = r
    z = pd.Series(0.0, index=px.index)
    print(f"Datos: {px.index[0].date()} → {px.index[-1].date()}")
    print(f"{'':<34}{'IS anual':>9}{'Sh':>6} |{'OOS anual':>10}{'Sh':>6}{'caída':>7}{'expo':>6} | α vs BTC OOS | 2020–21 / 2022–23 / 2024–26")
    allv, rows = [], []
    for k, x in R.items():
        x = x.dropna()
        i, o = x.loc["2012":"2019"], x.loc["2020":]
        ci, si, _ = st(i, z, 365) if len(i) > 200 else (np.nan, np.nan, np.nan)
        co, so, do = st(o, z, 365)
        a, t, _ = alpha(o, r.loc[o.index], z.loc[o.index], 365)
        ex = E[k].loc["2020":].mean() if k in E else 1.0
        subs = " / ".join(f"{sh(x.loc[a_:b_], z, 365):5.2f}" for a_, b_ in (("2020", "2021"), ("2022", "2023"), ("2024", None)))
        print(f"{k:<34}{ci:9.1%}{si:6.2f} |{co:10.1%}{so:6.2f}{do:7.0%}{ex:6.0%} | {a:+6.1%} t={t:4.1f} | {subs}")
        if k.startswith("O"):
            allv.append(so / np.sqrt(365)); rows.append((k, o))
    v = float(np.var(allv))
    print(f"\nDeflated Sharpe OOS (N={N_TRIALS}): " + "  ".join(f"{k.split()[0]}: {deflated_sharpe(o, N_TRIALS, v):.2f}" for k, o in rows))
    # ¿aportan algo sobre el filtro de tendencia?
    print("\nAlfa OOS frente al filtro de tendencia:")
    for k, o in rows:
        a, t, b = alpha(o, R["(ref) Filtro de tendencia"].reindex(o.index).fillna(0), z.loc[o.index], 365)
        print(f"  {k:<34} {a:+6.1%}/año t={t:4.1f} β={b:.2f}")
    return R, E


if __name__ == "__main__":
    main()
