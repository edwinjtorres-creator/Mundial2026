"""Backtest vectorizado y métricas. Convención: la posición decidida al cierre de t
se aplica al retorno de t+1 (sin mirar el futuro)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

ANN = 365  # cripto cotiza todos los días

# Coste por lado (comisión taker 0.10% + deslizamiento 0.05%)
FEE = 0.0015


def panel(symbols, interval="1d", field="close"):
    from .data import load
    return pd.DataFrame({s: load(s, interval)[field] for s in symbols}).sort_index()


def strat_returns(pos: pd.DataFrame, close: pd.DataFrame, fee: float = FEE) -> pd.DataFrame:
    """Retornos por activo de una matriz de posiciones (−1..1)."""
    ret = close.pct_change(fill_method=None)
    pos = pos.where(close.notna()).fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    cost = pos.diff().abs().fillna(pos.abs()) * fee
    return (held * ret.fillna(0.0) - cost.shift(1).fillna(0.0)).where(close.notna())


def portfolio(asset_rets: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.Series:
    """Cartera equiponderada entre los activos elegibles (la elegibilidad se decide en t-1)."""
    if mask is not None:
        asset_rets = asset_rets.where(mask.shift(1, fill_value=False))
    return asset_rets.mean(axis=1, skipna=True).fillna(0.0)


def sharpe(r: pd.Series, ann: int = ANN) -> float:
    r = r.dropna()
    s = r.std()
    return float(r.mean() / s * math.sqrt(ann)) if s > 0 else 0.0


def metrics(r: pd.Series, ann: int = ANN) -> dict:
    r = r.dropna()
    eq = (1 + r).cumprod()
    years = len(r) / ann
    cagr = eq.iloc[-1] ** (1 / years) - 1 if years > 0 and eq.iloc[-1] > 0 else -1.0
    dd = (eq / eq.cummax() - 1).min()
    return {"sharpe": sharpe(r, ann), "cagr": float(cagr), "maxdd": float(dd),
            "vol": float(r.std() * math.sqrt(ann)), "n": len(r)}


# ---------- Deflated Sharpe Ratio (Bailey & López de Prado, 2014) ----------
def _ncdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def _ninv(p):
    # Acklam
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    pl = 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - pl:
        return -_ninv(1 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def deflated_sharpe(r: pd.Series, n_trials: int, trial_sr_var: float) -> float:
    """Probabilidad de que el Sharpe real (por periodo) sea > al máximo esperado por azar
    tras n_trials intentos. trial_sr_var: varianza de los Sharpe *por periodo* de los intentos."""
    r = r.dropna()
    T = len(r)
    sr = r.mean() / r.std()
    skew = float(((r - r.mean()) ** 3).mean() / r.std() ** 3)
    kurt = float(((r - r.mean()) ** 4).mean() / r.std() ** 4)
    g = 0.5772156649
    N = max(n_trials, 2)
    sr0 = math.sqrt(max(trial_sr_var, 1e-12)) * ((1 - g) * _ninv(1 - 1 / N) + g * _ninv(1 - 1 / (N * math.e)))
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr ** 2, 1e-12))
    return _ncdf((sr - sr0) * math.sqrt(T - 1) / den)
