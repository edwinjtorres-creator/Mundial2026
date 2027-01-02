"""Momentum entre 48 sectores de EE. UU. (Ken French), 1926–2026.
Diseño fijado antes de mirar: in-sample 1946–1999, fuera de muestra 2000–2026 (operable con ETFs sectoriales).
El efectivo cobra el tipo sin riesgo (RF) y el Sharpe se mide en exceso sobre RF."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from . import engine as E
from .french import load
from .search import alpha_t

ANN = 252
FEE = 0.0005
IS_START, IS_END, OOS_START = "1946-01-01", "1999-12-31", "2000-01-01"
PRIOR_TRIALS = 972


class Sectors:
    def __init__(self, ind=None, fac=None):
        ind_, fac_ = load()
        self.R = (ind if ind is not None else ind_)
        fac = fac if fac is not None else fac_
        self.R = self.R.loc[fac.index.intersection(self.R.index)]
        self.rf = fac["RF"].reindex(self.R.index).fillna(0)
        self.mkt = (fac["Mkt-RF"] + fac["RF"]).reindex(self.R.index).fillna(0)
        self.px = (1 + self.R.fillna(0)).cumprod().where(self.R.notna())
        self.mkt_px = (1 + self.mkt).cumprod()

    def run(self, w, fee=FEE):
        w = w.where(self.R.notna(), 0.0).fillna(0.0)
        held = w.shift(1).fillna(0.0)
        cash = (1 - held.sum(axis=1)).clip(lower=0)
        cost = (w.diff().abs().sum(axis=1) * fee).shift(1).fillna(0)
        r = (held * self.R.fillna(0)).sum(axis=1) + cash * self.rf - cost
        return r

    def weights(self, fam, p):
        px = self.px
        if fam == "equal_weight":
            s = self.R.notna().astype(float)
            return s.div(s.sum(axis=1), axis=0)
        mom = px.shift(p.get("skip", 0)) / px.shift(p.get("skip", 0) + p["n"]) - 1
        asc = fam == "reversal"
        rk = mom.rank(axis=1, ascending=asc)
        w = (rk <= p["k"]).astype(float) / p["k"]
        if p.get("trend"):
            reg = (self.mkt_px > self.mkt_px.rolling(p["trend"]).mean()).astype(float)
            w = w.mul(reg, axis=0)
        reb = p.get("rebal", 1)
        if reb > 1:
            w = w.iloc[::reb].reindex(w.index).ffill()
        return w.fillna(0.0)


FAMILIES = {
    "xs_mom": {"n": [21, 63, 126, 252], "skip": [0, 21], "k": [3, 5, 10], "rebal": [5, 21]},
    "xs_mom_regime": {"n": [21, 63, 126, 252], "skip": [0, 21], "k": [3, 5, 10], "rebal": [5, 21], "trend": [100, 200]},
    "reversal": {"n": [5, 21], "k": [3, 5, 10], "rebal": [5, 21]},
}


def grid(space):
    ks = list(space)
    for v in itertools.product(*[space[k] for k in ks]):
        yield dict(zip(ks, v))


def key(f, p):
    return f + "(" + ",".join(f"{k}={v}" for k, v in p.items()) + ")"


def ex_sharpe(r, rf):
    return E.sharpe((r - rf).dropna(), ANN)


def crypto_rule_transplant(S):
    """La regla EXACTA de la estrategia cripto trasladada a sectores (1 intento, declarado antes)."""
    ws = []
    for n, k, t in itertools.product([7, 14, 30, 60], [3, 5], [50, 100, 200]):
        ws.append(S.weights("xs_mom_regime", {"n": n, "skip": 0, "k": k, "rebal": 1, "trend": t}))
    return sum(ws) / len(ws)


def main():
    S = Sectors()
    rf = S.rf
    ew = S.run(S.weights("equal_weight", {}))
    mk = S.mkt
    seg = lambda r, a, b=None: r.loc[a:b]
    print(f"Datos: {S.R.index[0].date()} → {S.R.index[-1].date()} | 48 sectores")
    for name, r in [("Mercado EE. UU.", mk), ("48 sectores equiponderados", ew)]:
        print(f"  {name:<28} Sharpe exceso IS={ex_sharpe(seg(r, IS_START, IS_END), rf):.2f} "
              f"OOS={ex_sharpe(seg(r, OOS_START), rf):.2f}")
    rows, cache = [], {}
    for fam, space in FAMILIES.items():
        for p in grid(space):
            r = S.run(S.weights(fam, p))
            k = key(fam, p)
            cache[k] = (fam, p, r)
            x = (r - rf).loc[IS_START:]
            rows.append({"k": k, "fam": fam, "is": ex_sharpe(seg(r, IS_START, IS_END), rf),
                         "oos": ex_sharpe(seg(r, OOS_START), rf), "srd": x.mean() / x.std()})
    T = pd.DataFrame(rows).set_index("k")
    n_new = len(T) + 1
    n_total = PRIOR_TRIALS + n_new
    srv = T["srd"].var()
    print(f"Intentos nuevos: {n_new} (total acumulado {n_total})")
    picks = {T[T.fam == f]["is"].idxmax() for f in FAMILIES} | set(T.sort_values("is", ascending=False).head(5).index)
    tw = crypto_rule_transplant(S)
    cache["TRASPLANTE_regla_cripto"] = ("transplant", {}, S.run(tw))
    res = []
    for k in list(picks) + ["TRASPLANTE_regla_cripto"]:
        fam, p, r = cache[k]
        x = (r - rf).loc[IS_START:]
        is_sr, oos_sr = ex_sharpe(seg(r, IS_START, IS_END), rf), ex_sharpe(seg(r, OOS_START), rf)
        t = {"1_oos": oos_sr > 0 and oos_sr >= 0.5 * is_sr}
        if fam in FAMILIES:
            fk = [z for z in T.index if T.loc[z, "fam"] == fam]
            wf = []
            for yr in range(1960, 2027):
                best = max(fk, key=lambda z: ex_sharpe(cache[z][2].loc[f"{yr-10}":f"{yr-1}"], rf))
                wf.append((cache[best][2] - rf).loc[f"{yr}"])
            wf_sr = E.sharpe(pd.concat(wf), ANN)
        else:
            wf_sr = float("nan")
        t["2_walkforward"] = (wf_sr > 0.3) if fam in FAMILIES else True  # sin parámetros que elegir
        w = S.weights(fam, p) if fam in FAMILIES else tw
        r2 = S.run(w, fee=2 * FEE)
        t["3_fees_x2"] = ex_sharpe(r2.loc[IS_START:], rf) > 0 and ex_sharpe(r2.loc[OOS_START:], rf) > 0
        dsr = E.deflated_sharpe(x, n_total, srv)
        t["4_dsr"] = dsr > 0.95
        rng = np.random.default_rng(3)
        wins = 0
        for _ in range(20):
            cols = list(rng.choice(S.R.columns, 24, replace=False))
            S2 = Sectors(S.R[cols])
            if fam in FAMILIES:
                q = dict(p); q["k"] = min(q["k"], 5)
                w2 = S2.weights(fam, q)
            else:
                w2 = crypto_rule_transplant(S2)
            r_sub, ew_sub = S2.run(w2), S2.run(S2.weights("equal_weight", {}))
            wins += ex_sharpe(r_sub.loc[OOS_START:], rf) > ex_sharpe(ew_sub.loc[OOS_START:], rf)
        t["5_subuniversos"] = wins / 20 >= 0.7
        if fam in FAMILIES:
            nbs = []
            for kk, v in p.items():
                vals = FAMILIES[fam][kk]; i = vals.index(v)
                for j in (i - 1, i + 1):
                    if 0 <= j < len(vals):
                        q = dict(p); q[kk] = vals[j]
                        nbs.append(T.loc[key(fam, q), "is"])
            t["6_param_stability"] = is_sr > 0 and np.median(nbs) >= 0.5 * is_sr
        else:
            t["6_param_stability"] = True  # ensemble sin optimizar
        a, at, beta = alpha_t((r - rf).loc[IS_START:], (mk - rf).loc[IS_START:])
        a_o, at_o, _ = alpha_t((r - rf).loc[OOS_START:], (mk - rf).loc[OOS_START:])
        t["7_alpha_vs_mercado"] = at > 2 and a_o > 0
        m, mo = E.metrics(r.loc[IS_START:], ANN), E.metrics(r.loc[OOS_START:], ANN)
        res.append({"estrategia": k, "is": round(is_sr, 2), "oos": round(oos_sr, 2), "wf": round(wf_sr, 2),
                    "oos_fee2x": round(ex_sharpe(r2.loc[OOS_START:], rf), 2), "dsr": round(dsr, 3),
                    "subuniv": wins / 20, "alpha_anual": round(a, 3), "alpha_t": round(at, 2),
                    "alpha_oos": round(a_o, 3), "alpha_t_oos": round(at_o, 2), "beta": round(beta, 2),
                    "cagr": round(m["cagr"], 3), "cagr_oos": round(mo["cagr"], 3), "maxdd": round(m["maxdd"], 3),
                    "pre1946_sr": round(ex_sharpe(r.loc[:"1945"], rf), 2),
                    "pasa": sum(t.values()), "falla": [z for z, v in t.items() if not v]})
    out = pd.DataFrame(res).sort_values(["pasa", "oos"], ascending=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_columns", 30)
    print(out.to_string(index=False))
    mm = E.metrics(mk.loc[IS_START:], ANN); mo = E.metrics(mk.loc[OOS_START:], ANN)
    print(f"Mercado: CAGR total {mm['cagr']:.1%} OOS {mo['cagr']:.1%} maxDD {mm['maxdd']:.0%}")
    return out, cache, S


if __name__ == "__main__":
    main()
