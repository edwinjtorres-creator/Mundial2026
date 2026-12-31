"""Descarga de velas OHLCV desde el espejo público de datos de Binance, con caché en CSV."""
from __future__ import annotations

import os
import time

import pandas as pd
import requests

BASE = "https://data-api.binance.vision/api/v3/klines"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]
MS = {"1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def fetch(symbol: str, interval: str = "1d", start: str = "2017-01-01") -> pd.DataFrame:
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    rows = []
    while True:
        for attempt in range(5):
            try:
                r = requests.get(BASE, params={"symbol": symbol, "interval": interval,
                                               "startTime": start_ms, "limit": 1000}, timeout=30)
                r.raise_for_status()
                batch = r.json()
                break
            except Exception:
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"no se pudo descargar {symbol} {interval}")
        if not batch:
            break
        rows.extend(batch)
        start_ms = batch[-1][0] + MS[interval]
        if len(batch) < 1000:
            break
    df = pd.DataFrame(rows, columns=COLS)
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_base"]:
        df[c] = df[c].astype(float)
    df = df.set_index("time")[["open", "high", "low", "close", "volume", "quote_volume", "taker_base"]]
    # descartar la vela en curso (incompleta)
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index + pd.Timedelta(milliseconds=MS[interval]) <= now]
    return df


def load(symbol: str, interval: str = "1d", refresh: bool = False) -> pd.DataFrame:
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{symbol}_{interval}.csv.gz")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    df = fetch(symbol, interval)
    df.to_csv(path, compression="gzip")
    return df


UNIVERSE = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT", "DOGEUSDT",
            "LTCUSDT", "LINKUSDT", "TRXUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT", "XLMUSDT",
            "ETCUSDT", "ATOMUSDT", "NEARUSDT", "UNIUSDT", "FILUSDT", "MATICUSDT"]

# Universo amplio, incluidas monedas que colapsaron o fueron retiradas (contra el sesgo de supervivencia).
# Se excluyen stablecoins.
BROAD = UNIVERSE + ["LUNAUSDT", "FTTUSDT", "SRMUSDT", "WAVESUSDT", "EOSUSDT", "XMRUSDT", "ICPUSDT",
    "ALGOUSDT", "VETUSDT", "THETAUSDT", "EGLDUSDT", "SANDUSDT", "MANAUSDT", "AXSUSDT", "CRVUSDT",
    "AAVEUSDT", "FTMUSDT", "ANCUSDT", "LUNCUSDT", "MKRUSDT", "COMPUSDT", "XTZUSDT", "NEOUSDT",
    "IOTAUSDT", "DASHUSDT", "ZECUSDT", "ONTUSDT", "QTUMUSDT", "ICXUSDT", "OMGUSDT", "ZILUSDT",
    "BATUSDT", "HBARUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "SUIUSDT", "PEPEUSDT", "SHIBUSDT",
    "TONUSDT", "INJUSDT", "TIAUSDT", "SEIUSDT", "WLDUSDT", "RNDRUSDT", "GALAUSDT", "CHZUSDT",
    "KAVAUSDT", "RUNEUSDT", "SNXUSDT", "1INCHUSDT", "SUSHIUSDT", "YFIUSDT", "CELOUSDT", "KSMUSDT"]

if __name__ == "__main__":
    import sys
    interval = sys.argv[1] if len(sys.argv) > 1 else "1d"
    syms = sys.argv[2].split(",") if len(sys.argv) > 2 else BROAD
    for s in syms:
        try:
            d = load(s, interval, refresh=True)
            print(s, interval, len(d), d.index[0].date(), d.index[-1].date())
        except Exception as e:
            print(s, "ERROR", e)
