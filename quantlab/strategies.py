"""Familias de estrategias como reglas legibles. Cada una recibe un dict de paneles
(close/high/low/volume, columnas = activos) y devuelve posiciones (0..1 largo, −1 corto)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def hold_state(enter, exit_):
    """Máquina de estados: 1 desde enter hasta exit_."""
    s = pd.DataFrame(np.nan, index=enter.index, columns=enter.columns)
    s[exit_] = 0.0
    s[enter] = 1.0
    return s.ffill().fillna(0.0)


# ---------------- series temporales (por activo) ----------------
def sma_trend(P, n):
    c = P["close"]
    return (c > c.rolling(n).mean()).astype(float)


def ma_cross(P, fast, slow):
    c = P["close"]
    return (c.rolling(fast).mean() > c.rolling(slow).mean()).astype(float)


def tsmom(P, n):
    c = P["close"]
    return (c.pct_change(n, fill_method=None) > 0).astype(float)


def donchian(P, n_in, n_out):
    c, h, l = P["close"], P["high"], P["low"]
    enter = c >= h.rolling(n_in).max().shift(1)
    exit_ = c <= l.rolling(n_out).min().shift(1)
    return hold_state(enter, exit_)


def rsi_revert(P, n, lo, hi):
    r = rsi(P["close"], n)
    return hold_state(r < lo, r > hi)


def rsi_revert_trend(P, n, lo, hi, trend):
    c = P["close"]
    base = rsi_revert(P, n, lo, hi)
    return base * (c > c.rolling(trend).mean()).astype(float)


def boll_revert(P, n, k):
    c = P["close"]
    m, s = c.rolling(n).mean(), c.rolling(n).std()
    return hold_state(c < m - k * s, c > m)


def short_reversal(P, n):
    """Comprar tras caídas de n días."""
    c = P["close"]
    return (c.pct_change(n, fill_method=None) < 0).astype(float)


def trend_volscaled(P, n, target):
    """Tendencia SMA con tamaño inverso a la volatilidad (máx 1, sin apalancar)."""
    c = P["close"]
    vol = c.pct_change(fill_method=None).rolling(30).std() * np.sqrt(365)
    size = (target / vol).clip(upper=1.0)
    return (c > c.rolling(n).mean()).astype(float) * size


def dow(P, day):
    """Estar largo solo el día de la semana `day` (0=lunes) — prueba de estacionalidad."""
    idx = P["close"].index
    # la posición tomada al cierre de t cubre t+1
    nxt = (idx + pd.Timedelta(days=1)).dayofweek
    m = pd.DataFrame(np.repeat((nxt == day)[:, None], P["close"].shape[1], axis=1),
                     index=idx, columns=P["close"].columns).astype(float)
    return m


# ---------------- sección cruzada (rotación entre activos) ----------------
def xs_momentum(P, n, k, rebal):
    """Largo en los k activos con mayor retorno a n días; rebalanceo cada `rebal` días."""
    c = P["close"]
    mom = c.pct_change(n, fill_method=None)
    if "mask" in P:
        mom = mom.where(P["mask"])
    rank = mom.rank(axis=1, ascending=False)
    pos = (rank <= k).astype(float).div(1.0)
    pos = pos.iloc[::rebal].reindex(c.index).ffill().fillna(0.0)
    # si un activo deja de cotizar, se vende (no se arrastra la posición)
    return pos.where(c.notna(), 0.0)


def xs_momentum_filtered(P, n, k, rebal, trend):
    """Igual, pero solo si BTC está sobre su SMA(trend) (filtro de régimen)."""
    c = P["close"]
    pos = xs_momentum(P, n, k, rebal)
    btc = c["BTCUSDT"]
    regime = (btc > btc.rolling(trend).mean()).astype(float)
    return pos.mul(regime, axis=0)


FAMILIES = {
    "sma_trend": (sma_trend, {"n": [10, 20, 30, 50, 75, 100, 150, 200]}),
    "ma_cross": (ma_cross, {"fast": [5, 10, 20, 50], "slow": [30, 50, 100, 200]}),
    "tsmom": (tsmom, {"n": [7, 14, 30, 60, 90, 120, 180, 365]}),
    "donchian": (donchian, {"n_in": [10, 20, 50, 100], "n_out": [5, 10, 20, 50]}),
    "rsi_revert": (rsi_revert, {"n": [2, 3, 5, 14], "lo": [10, 20, 30], "hi": [50, 70]}),
    "rsi_revert_trend": (rsi_revert_trend, {"n": [2, 3, 5], "lo": [10, 20, 30], "hi": [50, 70],
                                            "trend": [100, 200]}),
    "boll_revert": (boll_revert, {"n": [10, 20, 50], "k": [1.5, 2.0, 2.5]}),
    "short_reversal": (short_reversal, {"n": [1, 2, 3, 5, 10]}),
    "trend_volscaled": (trend_volscaled, {"n": [20, 50, 100, 200], "target": [0.4, 0.6, 0.8]}),
    "dow": (dow, {"day": [0, 1, 2, 3, 4, 5, 6]}),
    "xs_momentum": (xs_momentum, {"n": [7, 14, 30, 60, 90], "k": [3, 5], "rebal": [1, 7]}),
    "xs_momentum_filtered": (xs_momentum_filtered, {"n": [7, 14, 30, 60, 90], "k": [3, 5],
                                                    "rebal": [1, 7], "trend": [50, 100, 200]}),
}

CROSS_SECTIONAL = {"xs_momentum", "xs_momentum_filtered"}


def grid(params: dict):
    keys = list(params)
    for vals in itertools.product(*[params[k] for k in keys]):
        p = dict(zip(keys, vals))
        if "fast" in p and p["fast"] >= p["slow"]:
            continue
        yield p
