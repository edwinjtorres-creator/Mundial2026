"""Velas diarias de TODAS las parejas USDT que han cotizado en Binance spot, incluidas las retiradas
(archivo público data.binance.vision), para estudiar monedas pequeñas sin sesgo de supervivencia."""
from __future__ import annotations

import io
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(__file__))
DIR = os.path.join(ROOT, "data", "allspot")
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DL = "https://data.binance.vision/"
EXCLUDE = {"USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "EUR", "GBP", "AUD", "TRY", "BRL", "RUB", "UST", "USDS",
           "USDSB", "SUSD", "PAXG", "WBTC", "WBETH", "BETH", "BKRW", "BIDR", "IDRT", "NGN", "UAH", "ZAR", "BVND", "AEUR",
           "EURI", "USD1", "XUSD", "USDE", "RLUSD", "BFUSD", "XAUT", "EURC", "PYUSD", "USTC"}
LEV = re.compile(r"(UP|DOWN|BULL|BEAR)USDT$")
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "tbb", "tbq", "ignore"]
sess = requests.Session()


def _list(prefix):
    out, marker = [], None
    while True:
        p = {"prefix": prefix, "delimiter": "/"}
        if marker:
            p["marker"] = marker
        t = sess.get(S3, params=p, timeout=60).text
        out += re.findall(r"<Prefix>([^<]*)</Prefix>", t)[1:] + re.findall(r"<Key>([^<]*)</Key>", t)
        if "<IsTruncated>true" not in t:
            break
        marker = re.findall(r"<NextMarker>([^<]*)</NextMarker>", t)[0]
    return out


def symbols():
    p = os.path.join(DIR, "_symbols.txt")
    if os.path.exists(p):
        return open(p).read().split()
    os.makedirs(DIR, exist_ok=True)
    syms = [x.rstrip("/").split("/")[-1] for x in _list("data/spot/monthly/klines/")]
    syms = sorted(s for s in syms if s.endswith("USDT") and s[:-4] not in EXCLUDE and not LEV.search(s))
    open(p, "w").write("\n".join(syms))
    return syms


def _one(sym):
    p = os.path.join(DIR, f"{sym}.csv.gz")
    if os.path.exists(p):
        return sym, "cache"
    try:
        keys = [k for k in _list(f"data/spot/monthly/klines/{sym}/1d/") if k.endswith(".zip")]
        parts = []
        for k in keys:
            r = sess.get(DL + k, timeout=60)
            if r.status_code != 200:
                continue
            z = zipfile.ZipFile(io.BytesIO(r.content))
            df = pd.read_csv(z.open(z.namelist()[0]), header=None, names=COLS)
            df = df[pd.to_numeric(df["open_time"], errors="coerce").notna()]
            parts.append(df)
        if not parts:
            return sym, "vacío"
        df = pd.concat(parts)
        t = pd.to_numeric(df["open_time"])
        t = t.where(t < 1e14, t // 1000)          # desde 2025 algunos archivos usan microsegundos
        df.index = pd.to_datetime(t, unit="ms")
        df = df[["open", "high", "low", "close", "volume", "quote_volume"]].astype(float).sort_index()
        df = df[~df.index.duplicated()]
        df.to_csv(p, compression="gzip")
        return sym, len(df)
    except Exception as e:
        return sym, f"error {e}"


def download(workers=16):
    syms = symbols()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(_one, syms))
    bad = [r for r in res if isinstance(r[1], str) and r[1].startswith("error")]
    print(f"símbolos: {len(syms)} | errores: {len(bad)} {bad[:5]}")
    return res


def panel(field):
    syms = symbols()
    d = {}
    for s in syms:
        p = os.path.join(DIR, f"{s}.csv.gz")
        if os.path.exists(p):
            d[s] = pd.read_csv(p, index_col=0, parse_dates=True)[field]
    return pd.DataFrame(d).sort_index()


if __name__ == "__main__":
    print(len(symbols()), "símbolos USDT (incluidos retirados)")
    download()
