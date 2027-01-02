"""Tope de liquidez, compartido por el backtest de capacidad y el módulo de ejecución.

- Tope de posición: el valor de cada moneda no supera `pos_frac` × su volumen diario medio (30 días, en USDT),
  para poder salir en ~1 día sin mover el precio. El peso sobrante se reparte entre las demás monedas elegidas
  que tengan hueco; si ninguna lo tiene, queda en efectivo.
- Tope de orden: cada día se opera como máximo `order_frac` × volumen diario de cada moneda; lo que falte se
  completa en los días siguientes.
Con capitales pequeños (p. ej. 1.000–100.000 $) los topes no se activan y la estrategia es idéntica."""
from __future__ import annotations

import numpy as np
import pandas as pd

POS_FRAC = 0.02
ORDER_FRAC = 0.02
IMPACT_Y = 1.0   # modelo de impacto de raíz cuadrada: coste extra = Y · σ_diaria · sqrt(orden / volumen diario)


def cap_weights(w: pd.Series, adv: pd.Series, equity: float, pos_frac: float = POS_FRAC) -> pd.Series:
    """Limita cada peso a pos_frac·ADV/equity y redistribuye el sobrante entre las monedas con hueco."""
    w = w.fillna(0.0).clip(lower=0.0)
    if equity <= 0 or w.sum() <= 0:
        return w
    cap = (pos_frac * adv.reindex(w.index).fillna(0.0) / equity).clip(lower=0.0)
    out = pd.Series(0.0, index=w.index)
    want = w.copy()
    for _ in range(20):
        free = want > 1e-12
        if not free.any():
            break
        take = np.minimum(want, cap - out).clip(lower=0.0)
        out += take
        excess = float((want - take).sum())
        room = (cap - out).where(w > 0, 0.0).clip(lower=0.0)
        room = room[room > 1e-12]
        if excess <= 1e-12 or room.empty:
            break
        want = pd.Series(0.0, index=w.index)
        want[room.index] = excess * w[room.index] / w[room.index].sum()
    return out


def impact_cost(notional, adv, sigma_d, y: float = IMPACT_Y):
    """Coste de impacto estimado (fracción del importe) por el modelo de raíz cuadrada."""
    adv = np.nan_to_num(np.asarray(adv, dtype=float), nan=0.0)
    part = np.where(adv > 0, np.abs(notional) / np.maximum(adv, 1e-9), 0.0)   # sin dato de volumen: sin estimación
    return y * np.nan_to_num(sigma_d, nan=0.05) * np.sqrt(part)
