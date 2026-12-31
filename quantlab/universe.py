"""Paneles point-in-time: series partidas en huecos (relistados = activo nuevo) y máscara
de elegibilidad por volumen que solo usa información disponible al cierre de cada día."""
from __future__ import annotations

import pandas as pd

from .data import BROAD, load

FIELDS = ["open", "high", "low", "close", "volume", "quote_volume"]


def split_segments(sym, df, max_gap_days=3):
    gaps = df.index.to_series().diff() > pd.Timedelta(days=max_gap_days)
    seg = gaps.cumsum()
    out = {}
    for i, part in df.groupby(seg):
        out[sym if i == 0 else f"{sym}#{i+1}"] = part
    return out


def build(symbols=BROAD, interval="1d", top_n=20, min_age=90, vol_window=30):
    frames = {}
    for s in symbols:
        frames.update(split_segments(s, load(s, interval)))
    P = {f: pd.DataFrame({s: d[f] for s, d in frames.items()}).sort_index() for f in FIELDS}
    close = P["close"]
    age = close.notna().cumsum()
    qv = P["quote_volume"].rolling(vol_window, min_periods=vol_window).mean()
    qv = qv.where(age >= min_age)
    rank = qv.rank(axis=1, ascending=False)
    P["mask"] = (rank <= top_n) & close.notna()
    return P
