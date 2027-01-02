"""Ronda 18: 100 reglas poco convencionales + 10 placebos, con protocolo de dos etapas fijado ANTES de ver resultados.
Datos: Binance diario (universo point-in-time top 20), bolsa EE. UU. (French), VIX (CBOE), dólar y tipo a 10 años (FRED).
Timing de BTC (25 variables × 2 direcciones = 50): BTC si la variable está por encima (o por debajo) de su mediana móvil
  de 365 días; si no, efectivo. Benchmark: BTC. Coste 0,15% por cambio. Datos de FRED con 1 día extra de retraso.
Selección transversal en el top 20 (20 variables × 2 direcciones = 40): cada 7 días, las 5 con valor más alto (o más
  bajo); coste 0,15%. Benchmark: top 20 a pesos iguales.
Placebos (10, no cuentan como hipótesis): 5 de timing con regímenes aleatorios (bloques de 7–60 días) y 5 transversales
  con 5 monedas al azar cada 7 días.
Etapa 1 (diseño, 2018–2022): pasa si Sharpe > benchmark y t del alfa frente al benchmark > 2.
Etapa 2 (prueba, 2023–2026, solo las que pasan la etapa 1): sobrevive si Sharpe OOS > benchmark y alfa OOS > 0;
  Deflated Sharpe con N = 1.400 + 100 = 1.500. Para el timing se añade el alfa frente al filtro de tendencia."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import deflated_sharpe
from .evolve import Lab
from .macro import fetch
from .nonmom import alpha, sh, st

N_TRIALS = 1500
FEE = 0.0015
IS = slice("2018-01-01", "2022-12-31")
OOS = slice("2023-01-01", None)


def perm_entropy(r, w=30):
    a, b, c = r.shift(2), r.shift(1), r
    codes = (a > b).astype(int) * 4 + (b > c).astype(int) * 2 + (a > c).astype(int)
    codes = codes.where(r.notna() & a.notna())
    H = 0
    for k in range(8):
        p = (codes == k).astype(float).rolling(w).mean()
        H = H - (p * np.log(p.replace(0, np.nan))).fillna(0)
    return H / np.log(6)


def coin_features(c, h, l, qv, lr, btc_lr):
    F = {}
    F["ratio de varianzas (5d/1d, 100d)"] = (lr.rolling(5).sum().rolling(100).var() / (5 * lr.rolling(100).var()))
    F["autocorrelación lag-1 (60d)"] = lr.rolling(60).corr(lr.shift(1))
    F["entropía de permutación (30d)"] = perm_entropy(lr)
    F["asimetría (30d)"] = lr.rolling(30).skew()
    F["curtosis (60d)"] = lr.rolling(60).kurt()
    F["% días al alza (30d)"] = (lr > 0).astype(float).where(lr.notna()).rolling(30).mean()
    F["distancia al máximo de 365d"] = c / c.rolling(365, min_periods=120).max()
    F["volatilidad de la volatilidad (60d)"] = lr.rolling(10).std().rolling(60).std()
    F["vol 10d / vol 90d"] = lr.rolling(10).std() / lr.rolling(90).std()
    F["compresión de rango (7d/90d)"] = ((h - l) / c).rolling(7).mean() / ((h - l) / c).rolling(90).mean()
    F["posición del cierre en la vela (14d)"] = ((c - l) / (h - l)).rolling(14).mean()
    F["corr. precio-volumen (30d)"] = lr.rolling(30).corr(np.log(qv).diff())
    F["tendencia de volumen (7d/90d)"] = qv.rolling(7).mean() / qv.rolling(90).mean()
    F["máximo retorno diario (30d)"] = lr.rolling(30).max()
    wk = pd.Series(lr.index.dayofweek >= 5, index=lr.index)
    if isinstance(lr, pd.Series):
        we, wd = lr.where(wk), lr.where(~wk)
    else:
        we, wd = lr.mul(wk.map({True: 1.0, False: np.nan}), axis=0), lr.mul(wk.map({True: np.nan, False: 1.0}), axis=0)
    F["fin de semana − entre semana (90d)"] = we.rolling(90, min_periods=20).mean() - wd.rolling(90, min_periods=50).mean()
    if not isinstance(lr, pd.Series):
        b = btc_lr
        cov = lr.rolling(60).cov(b); var = b.rolling(60).var()
        beta = cov.div(var, axis=0)
        F["beta frente a BTC (60d)"] = beta
        F["volatilidad idiosincrática (60d)"] = (lr - beta.mul(b, axis=0)).rolling(60).std()
        F["iliquidez de Amihud (30d)"] = (lr.abs() / qv).rolling(30).mean()
        F["fuerza relativa vs BTC (7d)"] = lr.rolling(7).sum().sub(b.rolling(7).sum(), axis=0)
        F["correlación con BTC (60d)"] = lr.rolling(60).corr(b)
    return F


def main():
    lab = Lab()
    c, P, mask = lab.c, lab.P, lab.mask
    idx = c.index.tz_localize(None); c = c.copy(); c.index = idx
    h, l, qv = (P[k].copy() for k in ("high", "low", "quote_volume"))
    for x in (h, l, qv):
        x.index = idx
    mask = mask.copy(); mask.index = idx
    lr = np.log(c).diff()
    btc, blr = c["BTCUSDT"], lr["BTCUSDT"]
    r_btc = c["BTCUSDT"].pct_change()
    # ---------------- variables de timing
    Fb = coin_features(btc, h["BTCUSDT"], l["BTCUSDT"], qv["BTCUSDT"], blr, None)
    Fb["días desde el máximo histórico"] = (btc.index.to_series().sub(btc.index.to_series().where(btc >= btc.cummax()).ffill())).dt.days.astype(float)
    Fb["tendencia ETH/BTC (30d)"] = np.log(c["ETHUSDT"] / btc).diff(30)
    Fb["amplitud: % top 20 sobre SMA50"] = (c > c.rolling(50).mean()).where(mask).mean(axis=1)
    Fb["dispersión de retornos 30d (top 20)"] = lr.rolling(30).sum().where(mask).std(axis=1)
    Fb["correlación media con BTC (30d)"] = lr.rolling(30).corr(blr).where(mask).mean(axis=1)
    from .french import load
    _, fac = load()
    us = (1 + fac["Mkt-RF"] + fac["RF"]).cumprod(); us = us.reindex(idx, method="ffill")
    Fb["bolsa EE. UU. (50d)"] = np.log(us).diff(50)
    from .options import cboe
    Fb["VIX"] = cboe("VIX").reindex(idx, method="ffill")
    usd = fetch("DTWEXBGS").reindex(idx, method="ffill").shift(1); Fb["dólar (30d)"] = np.log(usd).diff(30)
    dgs = fetch("DGS10").reindex(idx, method="ffill").shift(1); Fb["tipo a 10 años (cambio 30d)"] = dgs.diff(30)
    halv = pd.to_datetime(["2016-07-09", "2020-05-11", "2024-04-20"])
    Fb["días desde el halving"] = pd.Series([(d - halv[halv <= d].max()).days if (halv <= d).any() else np.nan for d in idx], index=idx, dtype=float)
    assert len(Fb) == 25, len(Fb)
    trend = sum((btc > btc.rolling(n).mean()).astype(float) for n in (50, 100, 200)) / 3
    r_trend = trend.shift(1) * r_btc - trend.diff().abs().fillna(0) * FEE
    runT = lambda e: (e.shift(1) * r_btc - e.diff().abs().fillna(0) * FEE).where(e.shift(1).notna())
    T = {}
    for k, f in Fb.items():
        med = f.rolling(365, min_periods=180).median()
        ok = f.notna() & med.notna()
        T[f"T↑ {k}"] = runT((f > med).astype(float).where(ok))
        T[f"T↓ {k}"] = runT((f < med).astype(float).where(ok))
    rng = np.random.default_rng(42)
    for i in range(5):
        e, pos, on = pd.Series(np.nan, index=idx), 0, rng.random() < 0.5
        while pos < len(idx):
            n = int(rng.integers(7, 61)); e.iloc[pos:pos + n] = float(on); pos += n; on = rng.random() < 0.5
        T[f"PLACEBO timing {i+1}"] = runT(e)
    # ---------------- transversales
    Fx = coin_features(c, h, l, qv, lr, blr)
    assert len(Fx) == 20, len(Fx)
    ret = c.pct_change(fill_method=None)
    keep = pd.Series(np.arange(len(idx)) % 7 == 0, index=idx)
    def top5(s, largest):
        rk = s.where(mask).rank(axis=1, ascending=not largest)
        w = (rk <= 5).astype(float); w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        return w.where(keep, np.nan).ffill().fillna(0)
    runX = lambda w: (w.shift(1).fillna(0) * ret.fillna(0)).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * FEE
    X = {}
    for k, f in Fx.items():
        X[f"X↑ {k}"] = runX(top5(f, True)); X[f"X↓ {k}"] = runX(top5(f, False))
    for i in range(5):
        noise = pd.DataFrame(rng.random(c.shape), index=idx, columns=c.columns)
        X[f"PLACEBO selección {i+1}"] = runX(top5(noise, True))
    ew = ret.where(mask).mean(axis=1).fillna(0)
    # ---------------- etapas
    z = lambda s: pd.Series(0.0, index=s.index)
    rows = []
    for fam, D, bench in (("timing", T, r_btc), ("selección", X, ew)):
        for k, r in D.items():
            r = r.loc["2018-01-01":].dropna(); b = bench.reindex(r.index).fillna(0)
            i, o = r.loc[IS], r.loc[OOS]; bi, bo = b.loc[IS], b.loc[OOS]
            si, so = sh(i, z(i), 365), sh(o, z(o), 365)
            ai, ti, _ = alpha(i, bi, z(i), 365); ao, to, _ = alpha(o, bo, z(o), 365)
            rows.append(dict(familia=fam, regla=k, is_sh=si, is_bench=sh(bi, z(bi), 365), is_t=ti,
                             oos_sh=so, oos_bench=sh(bo, z(bo), 365), oos_alpha=ao, oos_t=to,
                             oos_cagr=st(o, z(o), 365)[0], oos_dd=st(o, z(o), 365)[2], placebo=k.startswith("PLACEBO"), r=r))
    df = pd.DataFrame(rows)
    df["pasa_diseño"] = (df.is_sh > df.is_bench) & (df.is_t > 2)
    df["sobrevive_prueba"] = df.pasa_diseño & (df.oos_sh > df.oos_bench) & (df.oos_alpha > 0)
    hyp = df[~df.placebo]; pl = df[df.placebo]
    print(f"Etapa 1 (diseño 2018–2022): pasan {hyp.pasa_diseño.sum()} de {len(hyp)} hipótesis ({hyp.pasa_diseño.mean():.0%}) "
          f"| placebos: {pl.pasa_diseño.sum()} de {len(pl)} ({pl.pasa_diseño.mean():.0%})")
    print(f"Etapa 2 (prueba 2023–2026): sobreviven {hyp.sobrevive_prueba.sum()} de {hyp.pasa_diseño.sum()} "
          f"| placebos: {pl.sobrevive_prueba.sum()}")
    var_t = float(np.var(hyp[hyp.familia == "timing"].oos_sh / np.sqrt(365)))
    var_x = float(np.var(hyp[hyp.familia == "selección"].oos_sh / np.sqrt(365)))
    pd.set_option("display.width", 250)
    show = df[df.pasa_diseño].copy()
    show["DSR"] = [deflated_sharpe(r.loc[OOS], N_TRIALS, var_t if f == "timing" else var_x) for r, f in zip(show.r, show.familia)]
    show["α vs tendencia t"] = [alpha(r.loc[OOS], r_trend.reindex(r.loc[OOS].index).fillna(0), z(r.loc[OOS]), 365)[1]
                                if f == "timing" else np.nan for r, f in zip(show.r, show.familia)]
    cols = ["regla", "is_sh", "is_bench", "is_t", "oos_sh", "oos_bench", "oos_cagr", "oos_dd", "oos_t", "DSR", "α vs tendencia t", "sobrevive_prueba"]
    print("\nReglas que pasaron el diseño y su resultado en la prueba:")
    print(show.sort_values(["sobrevive_prueba", "oos_sh"], ascending=False)[cols].round(2).to_string(index=False))
    df.drop(columns="r").to_csv("results/novel100.csv", index=False)
    return df


if __name__ == "__main__":
    main()
