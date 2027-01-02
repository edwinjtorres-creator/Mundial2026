"""Ronda 17: monedas pequeñas (fuera del top 20). TODO declarado antes de ver resultados (4 reglas, N = 1.400 + 4 = 1.404).
Universo: todas las parejas USDT que han cotizado en Binance spot, incluidas las retiradas (quantlab.smallcaps_data).
Cada día, rango por volumen medio de 30 días (USDT), con ≥ 90 días cotizando y volumen medio ≥ 2 M$.
Series partidas en huecos > 3 días (relistados). Rentabilidades diarias > +300% se tratan como error de datos (NaN).
Coste 0,30% por operación (comisión + mayor deslizamiento). IS 2018–2022, OOS 2023–.
 S1 Estrategia de momentum congelada (mismos 24 miembros) sobre los puestos 21–100.
 S2 Ídem sobre los puestos 21–50.
 S3 Reversión: cada 7 días, las 5 con peor rentabilidad de 7 días entre los puestos 21–100 (sin filtro).
 S4 50% estrategia congelada (top 20, coste 0,15%) + 50% S1.
Benchmarks: pesos iguales de los puestos 21–100, BTC y la estrategia congelada."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import deflated_sharpe
from .evolve import Lab
from .final import ensemble_weights, evaluate
from .nonmom import alpha, sh, st
from .smallcaps_data import DIR, symbols

N_TRIALS = 1404
FEE_SMALL = 0.003


def build():
    import os
    frames = {}
    for s in symbols():
        p = os.path.join(DIR, f"{s}.csv.gz")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        df = df[df["close"] > 0]
        seg = (df.index.to_series().diff() > pd.Timedelta(days=3)).cumsum()
        for i, part in df.groupby(seg):
            frames[s if i == 0 else f"{s}#{i+1}"] = part
    P = {f: pd.DataFrame({s: d[f] for s, d in frames.items()}).sort_index() for f in ("close", "high", "low", "quote_volume")}
    c = P["close"]
    r = c.pct_change(fill_method=None)
    bad = r > 3.0
    P["close"] = c.where(~bad.shift(-1, fill_value=False) | True)       # se conservan los precios…
    P["_bad"] = bad                                                       # …y se anulan esas rentabilidades en la evaluación
    age = c.notna().cumsum()
    adv = P["quote_volume"].rolling(30, min_periods=30).mean().where(age >= 90)
    P["rank"] = adv.where(adv >= 2e6).rank(axis=1, ascending=False)
    return P


def lab_for(P, lo, hi):
    Q = {k: P[k] for k in ("close", "high", "low", "quote_volume")}
    Q["mask"] = (P["rank"] >= lo) & (P["rank"] <= hi) & P["close"].notna()
    lab = Lab(Q)
    lab.ret = lab.ret.mask(P["_bad"])
    return lab


def ev(lab, w, fee):
    wl = w.shift(1).fillna(0)
    return (wl * lab.ret.fillna(0)).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * fee


def main():
    P = build()
    print(f"Columnas (series): {P['close'].shape[1]} | días: {P['close'].shape[0]} | "
          f"monedas elegibles hoy (vol ≥ 2 M$): {int(P['rank'].iloc[-2].notna().sum())}")
    L100, L50 = lab_for(P, 21, 100), lab_for(P, 21, 50)
    R = {}
    W1 = ensemble_weights(L100); R["S1 Momentum en puestos 21–100"] = ev(L100, W1, FEE_SMALL)
    W2 = ensemble_weights(L50); R["S2 Momentum en puestos 21–50"] = ev(L50, W2, FEE_SMALL)
    r7 = L100.c / L100.c.shift(7) - 1
    rk = r7.where(L100.mask).rank(axis=1, ascending=True)
    w3 = (rk <= 5).astype(float); w3 = w3.div(w3.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    keep = pd.Series(np.arange(len(w3)) % 7 == 0, index=w3.index)
    w3 = w3.where(keep, np.nan).ffill().fillna(0)
    R["S3 Reversión semanal 21–100"] = ev(L100, w3, FEE_SMALL)
    lab20 = Lab()
    fr = evaluate(lab20, ensemble_weights(lab20)); fr.index = fr.index.tz_localize(None)
    R["S4 50% congelada + 50% S1"] = 0.5 * fr.reindex(R["S1 Momentum en puestos 21–100"].index) + 0.5 * R["S1 Momentum en puestos 21–100"]
    R["(ref) Pesos iguales 21–100"] = L100.ret.where(L100.mask).mean(axis=1)
    R["(ref) Estrategia congelada (top 20)"] = fr
    R["(ref) BTC"] = L100.ret["BTCUSDT"]
    start = pd.Timestamp("2018-08-17")
    z = lambda x: pd.Series(0.0, index=x.index)
    print(f"{'':<36}{'IS anual':>9}{'Sh':>6} |{'OOS anual':>10}{'Sh':>6}{'caída':>7} | 2023 / 2024 / 2025 / 2026 (Sharpe)")
    allv, rows = [], []
    for k, x in R.items():
        x = x.loc[start:].dropna()
        i, o = x.loc[:"2022-12-31"], x.loc["2023-01-01":]
        ci, si, _ = st(i, z(i), 365); co, so, do = st(o, z(o), 365)
        subs = " / ".join(f"{sh(x.loc[y:y], z(x.loc[y:y]), 365):5.2f}" for y in ("2023", "2024", "2025", "2026"))
        print(f"{k:<36}{ci:9.1%}{si:6.2f} |{co:10.1%}{so:6.2f}{do:7.0%} | {subs}")
        if k.startswith("S"):
            allv.append(so / np.sqrt(365)); rows.append((k, o))
    v = float(np.var(allv))
    print(f"\nDeflated Sharpe OOS (N={N_TRIALS}): " + "  ".join(f"{k.split()[0]}: {deflated_sharpe(o, N_TRIALS, v):.2f}" for k, o in rows))
    for k in ("S1 Momentum en puestos 21–100", "S4 50% congelada + 50% S1"):
        o = R[k].loc["2023":].dropna(); b = fr.reindex(o.index).fillna(0)
        a, t, be = alpha(o, b, z(o), 365)
        print(f"{k}: alfa OOS frente a la congelada {a:+.1%}/año t={t:.1f} β={be:.2f}; correlación {o.corr(b):.2f}")
    # capacidad de S1: tamaño de orden frente al volumen diario
    adv = L100.P["quote_volume"].rolling(30).mean()
    tr = W1.diff().abs()
    for cap in (10_000, 100_000):
        part = (tr * cap / adv).where(tr > 1e-6).loc["2023":].stack()
        print(f"Capacidad S1 con {cap:,} $: orden / volumen diario mediana {part.median():.4%}, p99 {part.quantile(.99):.3%}")
    # dependencia de las mejores monedas
    contrib = (W1.shift(1) * L100.ret).loc["2023":].sum().sort_values(ascending=False)
    print("Mayores contribuciones S1 2023– (suma de rentabilidad ponderada):", contrib.head(6).round(3).to_dict())
    return R


if __name__ == "__main__":
    main()
