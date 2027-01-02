"""Ronda 15: machine learning sin reglas humanas (cripto). Protocolo fijado ANTES de ejecutar:
- Universo point-in-time top 20 (el de la estrategia congelada). ~30 variables por moneda-día, convertidas en rangos
  transversales (percentiles del día) + variables de mercado (BTC y amplitud).
- Objetivo: rango transversal de la rentabilidad de los 7 días siguientes.
- Modelo: HistGradientBoostingRegressor. Hiperparámetros: max_leaf_nodes ∈ {15, 31}; el resto fijo. Se elige el de mayor
  correlación de rangos (IC) en la validación 2022 entrenando con 2018–2021 (purga de 7 días en las fronteras).
- Prueba 2023– una sola vez, con reentrenamiento anual expansivo (cada 1 de enero con todo lo anterior, purga de 7 días).
- Cartera: cada 7 días, las 5 monedas con mayor predicción a pesos iguales; coste 0,15%.
  Variante pura (siempre invertida) y variante con el filtro de BTC de la estrategia congelada.
- Intentos: 2 hiperparámetros × 2 variantes = 4 → N = 1.386 + 4 = 1.390.
- Comparación: estrategia congelada (momentum) y top 20 a pesos iguales en 2023–."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

from .engine import deflated_sharpe
from .evolve import Lab
from .final import ensemble_weights, evaluate
from .nonmom import alpha, sh, st

N_TRIALS = 1390
H = 7


def features(lab):
    c, P, mask = lab.c, lab.P, lab.mask
    lr = np.log(c).diff()
    F = {}
    for n in (1, 3, 7, 14, 30, 60, 90, 180):
        F[f"ret_{n}d"] = np.log(c / c.shift(n))
    for n in (7, 30, 90):
        F[f"vol_{n}d"] = lr.rolling(n).std()
    qv = P["quote_volume"]
    F["volumen_7/90"] = qv.rolling(7).mean() / qv.rolling(90).mean()
    F["volumen_30d (tamaño)"] = np.log(qv.rolling(30).mean())
    F["dist_max_365"] = c / c.rolling(365, min_periods=120).max()
    F["dist_min_365"] = c / c.rolling(365, min_periods=120).min()
    d = c.diff(); up = d.clip(lower=0).rolling(14).mean(); dn = (-d.clip(upper=0)).rolling(14).mean()
    F["rsi_14"] = 100 - 100 / (1 + up / dn)
    F["asimetría_30d"] = lr.rolling(30).skew()
    F["rango_alto_bajo_14d"] = ((P["high"] - P["low"]) / c).rolling(14).mean()
    F["ret_7d_menos_30d"] = F["ret_7d"] - F["ret_30d"] / 30 * 7
    F["vol_7/90"] = F["vol_7d"] / F["vol_90d"]
    ranked = {k: v.where(mask).rank(axis=1, pct=True) for k, v in F.items()}
    btc = c["BTCUSDT"]
    M = pd.DataFrame({"btc_ret_7d": np.log(btc / btc.shift(7)), "btc_ret_30d": np.log(btc / btc.shift(30)),
                      "btc_sobre_sma50": (btc > btc.rolling(50).mean()).astype(float),
                      "btc_sobre_sma100": (btc > btc.rolling(100).mean()).astype(float),
                      "btc_sobre_sma200": (btc > btc.rolling(200).mean()).astype(float),
                      "amplitud_sobre_sma50": (c > c.rolling(50).mean()).where(mask).mean(axis=1),
                      "dispersión_ret_30d": F["ret_30d"].where(mask).std(axis=1)})
    fwd = np.log(c.shift(-H) / c)
    target = fwd.where(mask).rank(axis=1, pct=True)
    rows = []
    for k, v in ranked.items():
        rows.append(v.stack().rename(k))
    X = pd.concat(rows, axis=1)
    X = X.join(M, on=X.index.get_level_values(0)) if False else X
    Mi = M.reindex(X.index.get_level_values(0)); Mi.index = X.index
    X = pd.concat([X, Mi], axis=1)
    y = target.stack().reindex(X.index)
    ok = X.notna().sum(axis=1) >= X.shape[1] - 3
    return X[ok], y[ok], fwd


def fit(X, y, leaves):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=leaves, min_samples_leaf=300,
                                      l2_regularization=1.0, random_state=0)
    ok = y.notna()
    return m.fit(X[ok], y[ok])


def ic_by_date(pred, y):
    d = pd.DataFrame({"p": pred, "y": y}).dropna()
    return d.groupby(level=0).apply(lambda g: g.p.corr(g.y, method="spearman") if len(g) > 5 else np.nan)


def main():
    lab = Lab()
    X, y, fwd = features(lab)
    dates = X.index.get_level_values(0)
    tz = dates.tz
    T = lambda s: pd.Timestamp(s, tz=tz)
    # validación 2022
    tr = dates <= T("2021-12-31") - pd.Timedelta(days=H)
    va = (dates >= T("2022-01-01")) & (dates <= T("2022-12-31") - pd.Timedelta(days=H))
    res = {}
    for leaves in (15, 31):
        m = fit(X[tr], y[tr], leaves)
        ic = ic_by_date(pd.Series(m.predict(X[va]), index=X[va].index), y[va])
        res[leaves] = ic.mean()
        print(f"Validación 2022, max_leaf_nodes={leaves}: IC medio {ic.mean():.3f} (t={ic.mean()/ic.std()*np.sqrt(len(ic)/H):.1f})")
    best = max(res, key=res.get); print("Elegido:", best)
    # prueba 2023– con reentrenamiento anual expansivo
    preds = []
    for yr in range(2023, dates.max().year + 1):
        trm = dates <= T(f"{yr-1}-12-31") - pd.Timedelta(days=H)
        tem = (dates >= T(f"{yr}-01-01")) & (dates <= T(f"{yr}-12-31"))
        if tem.sum() == 0:
            continue
        m = fit(X[trm], y[trm], best)
        preds.append(pd.Series(m.predict(X[tem]), index=X[tem].index))
        if yr == 2023:
            sub = X[va].sample(min(20000, va.sum()), random_state=0)
            pi = permutation_importance(m, sub, y.reindex(sub.index).fillna(0.5), n_repeats=3, random_state=0)
            imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
    pred = pd.concat(preds)
    ic = ic_by_date(pred, y.reindex(pred.index))
    print("\nIC de prueba por año:", ic.groupby(ic.index.year).mean().round(3).to_dict(), f"| total {ic.mean():.3f}")
    print("\nVariables más importantes (permutación, modelo 2023):"); print(imp.head(10).round(4).to_string())
    # carteras
    P = pred.unstack().reindex(lab.c.index)
    rk = P.rank(axis=1, ascending=False)
    w = (rk <= 5).astype(float); w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    keep = pd.Series(np.arange(len(w)) % 7 == 0, index=w.index)
    w = w.where(keep, np.nan).ffill().fillna(0)
    btc = lab.c["BTCUSDT"]
    reg = sum((btc > btc.rolling(n).mean()).astype(float) for n in (50, 100, 200)) / 3
    ret = lab.ret
    run = lambda W: ((W.shift(1).fillna(0) * ret.fillna(0)).sum(axis=1) - W.diff().abs().sum(axis=1).fillna(0) * 0.0015).loc["2023-01-01":]
    R = {"ML pura (top 5, siempre)": run(w), "ML + filtro BTC": run(w.mul(reg, axis=0)),
         "Momentum congelada": evaluate(lab, ensemble_weights(lab)).loc["2023-01-01":],
         "Top 20 pesos iguales": ret.where(lab.mask).mean(axis=1).fillna(0).loc["2023-01-01":]}
    z = pd.Series(0.0, index=R["ML pura (top 5, siempre)"].index)
    print(f"\n{'2023–2026':<28}{'anual':>8}{'Sharpe':>8}{'caída':>7}   2023 / 2024 / 2025 / 2026 (Sharpe)")
    for k, r in R.items():
        c_, s_, d_ = st(r, z, 365)
        subs = " / ".join(f"{sh(r.loc[a:a], z.loc[a:a], 365):5.2f}" for a in ("2023", "2024", "2025", "2026"))
        print(f"{k:<28}{c_:8.1%}{s_:8.2f}{d_:7.0%}   {subs}")
    for k in ("ML pura (top 5, siempre)", "ML + filtro BTC"):
        a, t, b = alpha(R[k], R["Momentum congelada"], z, 365)
        print(f"{k}: alfa frente a la momentum congelada {a:+.1%}/año t={t:.1f} β={b:.2f}; correlación {R[k].corr(R['Momentum congelada']):.2f};"
              f" DSR(N={N_TRIALS}) {deflated_sharpe(R[k], N_TRIALS, 0.5/365):.2f}")
    return R, imp


if __name__ == "__main__":
    main()
