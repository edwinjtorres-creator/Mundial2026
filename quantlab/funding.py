"""Historial de funding y velas de perpetuos USDT-M desde el archivo público data.binance.vision."""
from __future__ import annotations

import io
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .data import BROAD, DATA_DIR

ARCH = "https://data.binance.vision/data/futures/um/monthly"


def _get(url):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            return z.read(z.namelist()[0]).decode()
        except requests.RequestException:
            continue
    return None


def _months(start="2019-09", end=None):
    end = end or (pd.Timestamp.now(tz="UTC") - pd.offsets.MonthBegin(1)).strftime("%Y-%m")
    return [d.strftime("%Y-%m") for d in pd.period_range(start, end, freq="M")]


def fetch_symbol(sym):
    fr, kl = [], []
    for m in _months():
        t = _get(f"{ARCH}/fundingRate/{sym}/{sym}-fundingRate-{m}.zip")
        if t:
            d = pd.read_csv(io.StringIO(t))
            fr.append(d)
        t = _get(f"{ARCH}/klines/{sym}/1d/{sym}-1d-{m}.zip")
        if t:
            first = t.split("\n", 1)[0]
            d = pd.read_csv(io.StringIO(t), header=0 if first.startswith("open_time") else None)
            d = d.iloc[:, :5]; d.columns = ["open_time", "open", "high", "low", "close"]
            kl.append(d)
    if not fr or not kl:
        return sym, None, None
    f = pd.concat(fr)
    f["t"] = pd.to_datetime(f["calc_time"], unit="ms", utc=True)
    f = f.set_index("t")["last_funding_rate"].astype(float).sort_index()
    f = f[~f.index.duplicated()]
    k = pd.concat(kl)
    k["t"] = pd.to_datetime(k["open_time"].astype("int64"), unit="ms", utc=True)
    k = k.set_index("t")["close"].astype(float).sort_index()
    k = k[~k.index.duplicated()]
    return sym, f, k


def load(refresh=False):
    pf = os.path.join(DATA_DIR, "funding_daily.csv.gz")
    pk = os.path.join(DATA_DIR, "perp_close.csv.gz")
    if os.path.exists(pf) and not refresh:
        return (pd.read_csv(pf, index_col=0, parse_dates=True), pd.read_csv(pk, index_col=0, parse_dates=True))
    F, K = {}, {}
    with ThreadPoolExecutor(6) as ex:
        for sym, f, k in ex.map(fetch_symbol, BROAD):
            if f is None:
                print(sym, "sin perpetuo en el archivo")
                continue
            # funding pagado durante el día UTC d (se suma a la vela diaria d)
            F[sym] = f.groupby(f.index.floor("D")).sum()
            K[sym] = k
            print(sym, f.index[0].date(), "→", f.index[-1].date())
    F, K = pd.DataFrame(F).sort_index(), pd.DataFrame(K).sort_index()
    F.to_csv(pf, compression="gzip"); K.to_csv(pk, compression="gzip")
    return F, K


if __name__ == "__main__":
    load(refresh=True)
