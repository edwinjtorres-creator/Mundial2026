"""Instrumentos tradicionales desde FRED (Reserva Federal de St. Louis), datos públicos diarios.

Limitaciones (se tienen en cuenta al interpretar):
- Índices bursátiles de precio, sin dividendos (subestima el largo plazo ~1-2%/año).
- Petróleo y gas son precios spot: no incluyen el roll de los futuros.
- Divisas spot sin el diferencial de tipos (carry).
- Bonos: retorno total sintético a partir del rendimiento a vencimiento constante:
  r_t ≈ y_{t-1}/252 − D·(y_t − y_{t-1}) + ½·C·(Δy)²."""
from __future__ import annotations

import io
import os

import numpy as np
import pandas as pd
import requests

from .data import DATA_DIR

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

# nombre: (serie FRED, clase, transformación)
SERIES = {
    "NASDAQ": ("NASDAQCOM", "renta_variable", "price"),
    "NIKKEI": ("NIKKEI225", "renta_variable", "price"),
    "UST2Y": ("DGS2", "bonos", ("bond", 1.9, 0.05)),
    "UST10Y": ("DGS10", "bonos", ("bond", 8.5, 0.9)),
    "UST30Y": ("DGS30", "bonos", ("bond", 17.0, 4.0)),
    "WTI": ("DCOILWTICO", "materias_primas", "price"),
    "EUR": ("DEXUSEU", "divisas", "price"),       # USD por EUR
    "GBP": ("DEXUSUK", "divisas", "price"),       # USD por GBP
    "AUD": ("DEXUSAL", "divisas", "price"),       # USD por AUD
    "JPY": ("DEXJPUS", "divisas", "inverse"),     # JPY por USD → invertir
    "CAD": ("DEXCAUS", "divisas", "inverse"),
    "CHF": ("DEXSZUS", "divisas", "inverse"),
}
CLASS = {k: v[1] for k, v in SERIES.items()}


def fetch(series_id: str) -> pd.Series:
    r = requests.get(FRED.format(series_id), timeout=60)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), na_values=".")
    s = df.set_index(df.columns[0])[df.columns[1]].astype(float)
    s.index = pd.to_datetime(s.index)
    return s.dropna()


def load(refresh=False) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "macro_prices.csv.gz")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    out = {}
    for name, (sid, _, how) in SERIES.items():
        s = fetch(sid)
        if how == "price":
            p = s
        elif how == "inverse":
            p = 1 / s
        else:
            _, D, C = how
            y = s / 100
            dy = y.diff()
            r = y.shift(1) / 252 - D * dy + 0.5 * C * dy ** 2
            p = (1 + r.fillna(0)).cumprod()
        out[name] = p
        print(f"{name:<7} {sid:<11} {p.index[0].date()} → {p.index[-1].date()} ({len(p)})")
    df = pd.DataFrame(out).sort_index()
    df = df[df.index.dayofweek < 5]
    df.to_csv(path, compression="gzip")
    return df


def panel(refresh=False):
    """Precios con huecos de festivos rellenados (retorno 0 ese día) solo dentro de la vida de cada serie."""
    px = load(refresh)
    px = px.drop(columns=[c for c in px if c not in SERIES])
    # WTI spot cotizó en negativo el 20-04-2020: un precio <= 1$ no es operable en spot; se ignora ese día
    px["WTI"] = px["WTI"].where(px["WTI"] > 1)
    first = px.apply(pd.Series.first_valid_index)
    last = px.apply(pd.Series.last_valid_index)
    filled = px.ffill()
    for c in px:
        filled.loc[: first[c] - pd.Timedelta(days=1), c] = np.nan
        filled.loc[last[c] + pd.Timedelta(days=1):, c] = np.nan
    return filled


if __name__ == "__main__":
    load(refresh=True)
