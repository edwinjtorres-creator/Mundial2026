"""Ronda multi-activo: trend following, momentum entre activos y reversión a la media en 12
instrumentos (acciones, bonos, petróleo, divisas). Mismas 7 pruebas de eliminación.
Cada activo se dimensiona a 10% de volatilidad (como hacen los fondos de futuros gestionados)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from . import engine as E
from .macro import CLASS, panel
from .search import alpha_t
from .strategies import hold_state, rsi

ANN = 252
FEE = 0.0005           # por lado (futuros/ETF líquidos; conservador)
TARGET = 0.10          # vol objetivo por activo
LEV_CAP = 3.0
START = "1976-01-01"
IS_END = "2005-12-31"
OOS_START = "2006-01-01"


class Macro:
    def __init__(self, px=None):
        self.px = panel() if px is None else px
        self.ret = self.px.pct_change(fill_method=None)
        self.vol = self.ret.ewm(span=60, min_periods=40).std() * math.sqrt(ANN)
        self.size = (TARGET / self.vol).clip(upper=LEV_CAP)

    def run(self, signal: pd.DataFrame, fee=FEE, lag=0):
        """signal en [-1,1]; se escala por volatilidad; cartera = media entre activos vivos."""
        pos = (signal * self.size).shift(lag)
        ar = E.strat_returns(pos.where(self.px.notna()), self.px, fee)
        live = self.px.notna() & self.size.notna()
        return ar.where(live.shift(1, fill_value=False)).mean(axis=1).fillna(0).loc[START:], ar.loc[START:]

    # ------- familias -------
    def sig(self, fam, p):
        c = self.px
        sgn = (lambda b: b.astype(float) * 2 - 1) if p.get("ls", 1) else (lambda b: b.astype(float))
        if fam == "sma_trend":
            return sgn(c > c.rolling(p["n"]).mean())
        if fam == "tsmom":
            return sgn(c.pct_change(p["n"], fill_method=None) > 0)
        if fam == "ma_cross":
            return sgn(c.rolling(p["fast"]).mean() > c.rolling(p["slow"]).mean())
        if fam == "donchian":
            up = c >= c.rolling(p["n"]).max().shift(1)
            dn = c <= c.rolling(p["n"]).min().shift(1)
            s = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
            s[dn] = -1.0 if p.get("ls", 1) else 0.0
            s[up] = 1.0
            return s.ffill().fillna(0)
        if fam == "trend_ensemble":
            return sum(sgn(c.pct_change(n, fill_method=None) > 0) for n in p["ns"]) / len(p["ns"])
        if fam == "xs_mom":
            m = (c.pct_change(p["n"], fill_method=None) / self.vol).where(c.notna())
            rk = m.rank(axis=1, ascending=False)
            cnt = m.notna().sum(axis=1)
            s = (rk <= p["k"]).astype(float) - (rk > cnt.values[:, None] - p["k"]).astype(float) * p.get("ls", 1)
            return s.mul((cnt >= 2 * p["k"]).astype(float), axis=0)
        if fam == "rsi_revert":
            r = rsi(c, p["n"])
            s = hold_state(r < p["lo"], r > p["hi"])
            return s.mul([1.0 if CLASS[x] == "renta_variable" else 0.0 for x in c.columns], axis=1)
        if fam == "long_only":  # referencia: paridad de riesgo solo largo
            return pd.DataFrame(1.0, index=c.index, columns=c.columns).where(c.notna(), 0.0)
        raise KeyError(fam)


FAMILIES = {
    "sma_trend": {"n": [20, 50, 100, 200, 250], "ls": [1, 0]},
    "tsmom": {"n": [21, 63, 126, 252], "ls": [1, 0]},
    "ma_cross": {"fast": [10, 20, 50], "slow": [50, 100, 200], "ls": [1, 0]},
    "donchian": {"n": [20, 50, 100, 200], "ls": [1, 0]},
    "trend_ensemble": {"ns": [(21, 63, 126, 252), (63, 126, 252), (21, 63, 126)], "ls": [1, 0]},
    "xs_mom": {"n": [21, 63, 126, 252], "k": [2, 3], "ls": [1, 0]},
    "rsi_revert": {"n": [2, 3, 5], "lo": [10, 20, 30], "hi": [50, 70]},
}


def grid(space):
    ks = list(space)
    for v in itertools.product(*[space[k] for k in ks]):
        p = dict(zip(ks, v))
        if "fast" in p and p["fast"] >= p["slow"]:
            continue
        yield p


def key(f, p):
    return f + "(" + ",".join(f"{k}={v}" for k, v in p.items()) + ")"


def main():
    M = Macro()
    bench, _ = M.run(M.sig("long_only", {}))
    rows, cache = [], {}
    for fam, space in FAMILIES.items():
        for p in grid(space):
            r, ar = M.run(M.sig(fam, p))
            k = key(fam, p)
            cache[k] = (fam, p, r, ar)
            rows.append({"key": k, "fam": fam, "is_sr": E.sharpe(r.loc[:IS_END], ANN),
                         "oos_sr": E.sharpe(r.loc[OOS_START:], ANN), "srd": r.mean() / r.std()})
    T = pd.DataFrame(rows).set_index("key")
    n_trials = len(T)
    srv = T["srd"].var()
    print(f"Intentos en esta ronda: {n_trials}")
    print(f"Referencia paridad de riesgo solo largo: IS SR={E.sharpe(bench.loc[:IS_END], ANN):.2f} "
          f"OOS SR={E.sharpe(bench.loc[OOS_START:], ANN):.2f}")
    picks = {T[T.fam == f]["is_sr"].idxmax() for f in FAMILIES}
    picks |= set(T.sort_values("is_sr", ascending=False).head(6).index)
    res = []
    for k in picks:
        fam, p, r, ar = cache[k]
        is_sr, oos_sr = T.loc[k, "is_sr"], T.loc[k, "oos_sr"]
        t = {}
        t["1_oos"] = oos_sr > 0 and oos_sr >= 0.5 * is_sr
        fk = [x for x in T.index if T.loc[x, "fam"] == fam]
        wf = []
        for yr in range(1990, 2027):
            best = max(fk, key=lambda x: E.sharpe(cache[x][2].loc[f"{yr-10}":f"{yr-1}"], ANN))
            wf.append(cache[best][2].loc[f"{yr}"])
        wf_sr = E.sharpe(pd.concat(wf), ANN)
        t["2_walkforward"] = wf_sr > 0.3
        r2, _ = M.run(M.sig(fam, p), fee=2 * FEE)
        t["3_fees_x2"] = E.sharpe(r2, ANN) > 0 and E.sharpe(r2.loc[OOS_START:], ANN) > 0
        dsr = E.deflated_sharpe(r, n_trials, srv)
        t["4_dsr"] = dsr > 0.95
        per = ar.loc[OOS_START:].apply(lambda s: E.sharpe(s.dropna(), ANN))
        per = per[ar.loc[OOS_START:].abs().sum() > 0]
        breadth = float((per > 0).mean())
        t["5_breadth"] = breadth >= 0.6
        nbs = []
        for kk, v in p.items():
            vals = FAMILIES[fam][kk]
            i = vals.index(v)
            for j in (i - 1, i + 1):
                if 0 <= j < len(vals):
                    q = dict(p); q[kk] = vals[j]
                    if key(fam, q) in T.index:
                        nbs.append(T.loc[key(fam, q), "is_sr"])
        nb = float(np.median(nbs)) if nbs else 0
        t["6_param_stability"] = is_sr > 0 and nb >= 0.5 * is_sr
        a, at, beta = alpha_t(r, bench)
        a_o, _, _ = alpha_t(r.loc[OOS_START:], bench.loc[OOS_START:])
        t["7_alpha"] = at > 2 and a_o > 0
        m = E.metrics(r, ANN)
        res.append({"estrategia": k, "is_sr": round(is_sr, 2), "oos_sr": round(oos_sr, 2), "wf_sr": round(wf_sr, 2),
                    "oos_fee2x": round(E.sharpe(r2.loc[OOS_START:], ANN), 2), "dsr": round(dsr, 3),
                    "breadth": round(breadth, 2), "alpha_t": round(at, 2), "beta": round(beta, 2),
                    "maxdd": round(m["maxdd"], 3), "pasa": sum(t.values()),
                    "falla": [x for x, v in t.items() if not v]})
    out = pd.DataFrame(res).sort_values(["pasa", "oos_sr"], ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(out.to_string(index=False))
    return out, T, cache, M, bench


if __name__ == "__main__":
    main()
