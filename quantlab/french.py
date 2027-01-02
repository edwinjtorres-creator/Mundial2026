"""Datos de la biblioteca de Kenneth French (Dartmouth): 48 sectores de EE. UU. (ponderados por
capitalización) y factores de mercado, diarios desde 1926. Rentabilidades en %, -99.99 = sin dato."""
from __future__ import annotations

import io
import os
import zipfile

import pandas as pd
import requests

from .data import DATA_DIR

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def _first_table(text: str) -> pd.DataFrame:
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip() and l.split(",")[0].strip() == "" and "," in l)
    header = [h.strip() for h in lines[i].split(",")]
    rows = []
    for l in lines[i + 1:]:
        parts = [p.strip() for p in l.split(",")]
        if not parts[0].isdigit() or len(parts[0]) != 8:
            break
        rows.append(parts)
    df = pd.DataFrame(rows, columns=header).set_index(header[0])
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.astype(float).replace([-99.99, -999], float("nan")) / 100
    return df


def _download(name):
    r = requests.get(BASE + name, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    return z.read(z.namelist()[0]).decode("latin-1")


def load12(refresh=False):
    p = os.path.join(DATA_DIR, "ff_12ind_daily.csv.gz")
    if os.path.exists(p) and not refresh:
        return pd.read_csv(p, index_col=0, parse_dates=True)
    d = _first_table(_download("12_Industry_Portfolios_daily_CSV.zip"))
    d.to_csv(p, compression="gzip")
    return d


def load(refresh=False):
    pi = os.path.join(DATA_DIR, "ff_48ind_daily.csv.gz")
    pf = os.path.join(DATA_DIR, "ff_factors_daily.csv.gz")
    if os.path.exists(pi) and not refresh:
        return pd.read_csv(pi, index_col=0, parse_dates=True), pd.read_csv(pf, index_col=0, parse_dates=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    ind = _first_table(_download("48_Industry_Portfolios_daily_CSV.zip"))
    fac = _first_table(_download("F-F_Research_Data_Factors_daily_CSV.zip"))
    ind.to_csv(pi, compression="gzip"); fac.to_csv(pf, compression="gzip")
    return ind, fac


if __name__ == "__main__":
    i, f = load(refresh=True)
    print(i.shape, i.index[0].date(), i.index[-1].date(), list(i.columns)[:8])
    print(f.shape, list(f.columns), f.index[-1].date())
    print("NaN por sector (días):", i.isna().sum()[lambda s: s > 0].to_dict())
    print("|ret| > 25% en un día:", int((i.abs() > 0.25).sum().sum()))
