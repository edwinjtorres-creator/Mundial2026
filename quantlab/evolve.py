"""Evolución de la familia superviviente. Regla: un hijo solo sustituye al padre si mejora
la aptitud IN-SAMPLE. El periodo fuera de muestra no participa en la selección."""
from __future__ import annotations

import json
import random

import numpy as np
import pandas as pd

from . import engine as E
from .search import IS_END, OOS_START, alpha_t
from .universe import build

SPACE = {
    "n": [5, 7, 10, 14, 21, 30, 45, 60, 90],
    "skip": [0, 1, 3],
    "k": [2, 3, 4, 5, 7],
    "rebal": [1, 2, 3, 7],
    "regime": ["btc_sma", "ew_sma", "btc_and_ew", "none"],
    "trend": [30, 50, 75, 100, 150, 200],
    "weight": ["equal", "invvol"],
    "voltarget": [0, 0.4, 0.6, 0.8, 1.0],
    "min_mom": [-1.0, 0.0, 0.1],
}


def rule_text(p):
    """Reglas en texto plano, exportables a un bot."""
    reg = {"btc_sma": f"close(BTC) > sma(close(BTC),{p['trend']})",
           "ew_sma": f"index_top20 > sma(index_top20,{p['trend']})",
           "btc_and_ew": f"close(BTC) > sma(close(BTC),{p['trend']}) and index_top20 > sma(index_top20,{p['trend']})",
           "none": "siempre"}[p["regime"]]
    w = "1/k cada uno" if p["weight"] == "equal" else "inverso a la volatilidad 30d"
    vt = f"; escalar exposición a vol objetivo {p['voltarget']:.0%}" if p["voltarget"] else ""
    mm = f" y momentum > {p['min_mom']:.0%}" if p["min_mom"] > -1 else ""
    return (f"universo = top20 por volumen 30d (>=90 días cotizando); régimen: {reg}; "
            f"señal = ret(close,{p['n']}) medido hasta hace {p['skip']} días; "
            f"comprar los {p['k']} mejores{mm}; peso {w}; rebalancear cada {p['rebal']} días{vt}")


class Lab:
    def __init__(self, P=None):
        self.P = P or build()
        c = self.P["close"]
        self.c = c
        self.ret = c.pct_change(fill_method=None)
        self.mask = self.P["mask"]
        ew = E.portfolio(self.ret, self.mask)
        self.ew_idx = (1 + ew).cumprod()
        self.vol = self.ret.rolling(30).std() * np.sqrt(365)
        self.start = c.index[0] + pd.Timedelta(days=365)
        self.bench = ew.loc[self.start:]
        self.cache = {}

    def positions(self, p):
        c = self.c
        mom = (c.shift(p["skip"]) / c.shift(p["skip"] + p["n"]) - 1).where(self.mask)
        rank = mom.rank(axis=1, ascending=False)
        sel = (rank <= p["k"]) & (mom > p["min_mom"])
        if p["weight"] == "equal":
            w = sel.astype(float) / p["k"]
        else:
            iv = (1 / self.vol).where(sel)
            w = iv.div(iv.sum(axis=1), axis=0).fillna(0) * sel.sum(axis=1).div(p["k"], axis=0).values[:, None]
        btc = c["BTCUSDT"]
        r_btc = btc > btc.rolling(p["trend"]).mean()
        r_ew = self.ew_idx > self.ew_idx.rolling(p["trend"]).mean()
        reg = {"btc_sma": r_btc, "ew_sma": r_ew, "btc_and_ew": r_btc & r_ew,
               "none": pd.Series(True, index=c.index)}[p["regime"]].astype(float)
        w = w.mul(reg, axis=0)
        w = w.iloc[::p["rebal"]].reindex(c.index).ffill().fillna(0.0)
        if p["voltarget"]:
            # vol de la cartera estimada con las posiciones actuales y la covarianza de 30d (aprox: vol ponderada)
            pr = (w.shift(1) * self.ret.fillna(0)).sum(axis=1)
            realized = pr.rolling(30).std() * np.sqrt(365)
            scale = (p["voltarget"] / realized).clip(upper=1.0).fillna(1.0)
            w = w.mul(scale, axis=0)
        return w.where(c.notna(), 0.0)

    def returns(self, p, fee=E.FEE, lag=0):
        k = (json.dumps(p, sort_keys=True), fee, lag)
        if k not in self.cache:
            w = self.positions(p).shift(lag).fillna(0)
            self.cache[k] = E.strat_returns(w, self.c, fee).sum(axis=1).loc[self.start:]
        return self.cache[k]

    def fitness(self, p):
        """Solo in-sample: Sharpe IS menos penalización por caída máxima IS."""
        r = self.returns(p).loc[:IS_END]
        m = E.metrics(r)
        return m["sharpe"] + 0.5 * m["maxdd"]  # maxdd es negativo


def mutate(p, rng, rate=0.35):
    q = dict(p)
    keys = list(SPACE)
    changed = False
    for key in keys:
        if rng.random() < rate:
            vals = SPACE[key]
            i = vals.index(q[key])
            j = min(max(i + rng.choice([-2, -1, 1, 2]), 0), len(vals) - 1) if not isinstance(vals[0], str) else rng.randrange(len(vals))
            if vals[j] != q[key]:
                q[key] = vals[j]; changed = True
    if not changed:
        key = rng.choice(keys); q[key] = rng.choice(SPACE[key])
    return q


def evolve(lab, generations=25, pop_size=24, seed=7):
    rng = random.Random(seed)
    seeds = [dict(n=14, skip=0, k=3, rebal=1, regime="btc_sma", trend=100, weight="equal", voltarget=0, min_mom=-1.0),
             dict(n=30, skip=0, k=3, rebal=1, regime="btc_sma", trend=50, weight="equal", voltarget=0, min_mom=-1.0),
             dict(n=30, skip=0, k=5, rebal=1, regime="btc_sma", trend=100, weight="equal", voltarget=0, min_mom=-1.0)]
    pop = [mutate(rng.choice(seeds), rng) for _ in range(pop_size - len(seeds))] + seeds
    seen = {}
    def fit(p):
        k = json.dumps(p, sort_keys=True)
        if k not in seen:
            seen[k] = lab.fitness(p)
        return seen[k]
    for g in range(generations):
        new = []
        for parent in pop:
            child = mutate(parent, rng)
            new.append(child if fit(child) > fit(parent) else parent)
        pop = new
        best = max(pop, key=fit)
        print(f"gen {g+1:>2}: mejor aptitud IS={fit(best):.3f} | evaluados={len(seen)}", flush=True)
    return pop, seen


def report(lab, p, n_trials, srv):
    r = lab.returns(p)
    out = {"params": p, "reglas": rule_text(p)}
    for name, rr in [("IS", r.loc[:IS_END]), ("OOS", r.loc[OOS_START:]), ("total", r)]:
        m = E.metrics(rr)
        out[name] = {k: round(v, 3) for k, v in m.items() if k != "n"}
    r2 = lab.returns(p, fee=2 * E.FEE)
    out["oos_fee2x_sr"] = round(E.sharpe(r2.loc[OOS_START:]), 2)
    out["oos_lag1_sr"] = round(E.sharpe(lab.returns(p, lag=1).loc[OOS_START:]), 2)
    out["dsr"] = round(E.deflated_sharpe(r, n_trials, srv), 3)
    a, t, b = alpha_t(r, lab.bench)
    out["alpha_t"] = round(t, 2); out["beta"] = round(b, 2)
    out["sr_sin_top20_dias"] = round(E.sharpe(r.drop(r.nlargest(20).index)), 2)
    return out


def main():
    lab = Lab()
    pop, seen = evolve(lab)
    # DSR: intentos = 219 de la ronda 1 + todos los evaluados en la evolución
    n_trials = 219 + len(seen)
    srs = [lab.returns(json.loads(k)).pipe(lambda r: r.mean() / r.std()) for k in seen]
    srv = float(np.var(srs))
    uniq = {json.dumps(p, sort_keys=True): p for p in pop}
    ranked = sorted(uniq.values(), key=lab.fitness, reverse=True)[:5]
    print(f"\nIntentos totales acumulados: {n_trials}")
    reps = [report(lab, p, n_trials, srv) for p in ranked]
    for rep in reps:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
    return reps


if __name__ == "__main__":
    main()
