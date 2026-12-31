"""Carry de funding neutral al precio: largo spot + corto perpetuo en la misma moneda.

Retorno diario por unidad de nocional = funding cobrado + (ret_spot − ret_perp)
Capital por unidad de nocional = 1,5 (spot + margen del corto a 2x)
Costes = 0,22% por lado (spot 0,15% + perp 0,07%), al entrar y al salir.
Riesgos NO modelados: quiebra o congelación del exchange (FTX 2022), liquidación del corto
si se usa más apalancamiento, cambios de reglas de funding."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import engine as E
from .funding import load as load_funding
from .search import alpha_t
from .universe import build

CAPITAL = 1.5
FEE = 0.0022
IS_END = "2022-12-31"
OOS_START = "2023-01-01"


class Carry:
    def __init__(self, top_n=20):
        F, K = load_funding()
        P = build(top_n=top_n)
        spot = P["close"]
        cols = [c for c in F.columns if c in spot.columns]
        idx = spot.index.intersection(F.index).intersection(K.index)
        self.F = F.loc[idx, cols]
        self.spot = spot.loc[idx, cols]
        self.perp = K.loc[idx, cols]
        self.mask = P["mask"].loc[idx, cols] & self.F.notna() & self.perp.notna()
        rs = self.spot.pct_change(fill_method=None)
        rp = self.perp.pct_change(fill_method=None)
        self.unit = (self.F.fillna(0) + (rs - rp)).where(self.mask.shift(1, fill_value=False)) / CAPITAL
        self.start = idx[0] + pd.Timedelta(days=30)

    def run(self, w: pd.DataFrame, fee=FEE):
        w = w.where(self.mask, 0.0).fillna(0.0)
        held = w.shift(1).fillna(0.0)
        cost = (w.diff().abs().fillna(w.abs()) * fee / CAPITAL).shift(1).fillna(0.0)
        ar = held * self.unit.fillna(0.0) - cost
        return ar.sum(axis=1).loc[self.start:], ar.loc[self.start:]

    def weights(self, fam, p):
        fz = self.F.where(self.mask)
        avg = fz.rolling(p.get("k", 1), min_periods=1).mean() * 365   # funding anualizado
        if fam == "always_on":
            sel = self.mask & self.F.columns.isin(p["coins"])[None, :] if p["coins"] else self.mask
        elif fam == "threshold":
            sel = avg > p["th"]
        elif fam == "topk":
            rk = avg.rank(axis=1, ascending=False)
            sel = (rk <= p["n"]) & (avg > 0)
        else:
            raise KeyError(fam)
        sel = pd.DataFrame(sel, index=self.F.index, columns=self.F.columns).astype(float)
        n = sel.sum(axis=1).replace(0, np.nan)
        return sel.div(n, axis=0).fillna(0.0)


FAMILIES = {
    "always_on": {"coins": [("BTCUSDT", "ETHUSDT"), ()]},
    "threshold": {"k": [1, 3, 7, 14, 30], "th": [0.0, 0.05, 0.10, 0.20, 0.30]},
    "topk": {"k": [1, 3, 7, 14, 30], "n": [1, 3, 5, 10]},
}


def grid(space):
    ks = list(space)
    for v in itertools.product(*[space[k] for k in ks]):
        yield dict(zip(ks, v))


def key(f, p):
    return f + "(" + ",".join(f"{k}={v}" for k, v in p.items()) + ")"


def main():
    C = Carry()
    bench, _ = C.run(C.weights("always_on", {"coins": ("BTCUSDT", "ETHUSDT")}))
    rows, cache = [], {}
    for fam, space in FAMILIES.items():
        for p in grid(space):
            r, ar = C.run(C.weights(fam, p))
            k = key(fam, p)
            cache[k] = (fam, p, r, ar)
            rows.append({"key": k, "fam": fam, "is_sr": E.sharpe(r.loc[:IS_END]), "oos_sr": E.sharpe(r.loc[OOS_START:]),
                         "srd": r.mean() / r.std() if r.std() > 0 else 0})
    T = pd.DataFrame(rows).set_index("key")
    n_trials, srv = len(T), T["srd"].var()
    print(f"Intentos en esta ronda: {n_trials} | datos {C.F.index[0].date()} → {C.F.index[-1].date()}")
    mb = E.metrics(bench)
    print(f"Referencia carry BTC+ETH siempre: IS SR={E.sharpe(bench.loc[:IS_END]):.2f} OOS SR={E.sharpe(bench.loc[OOS_START:]):.2f} "
          f"CAGR={mb['cagr']:.1%} maxDD={mb['maxdd']:.1%}")
    picks = {T[T.fam == f]["is_sr"].idxmax() for f in FAMILIES} | set(T.sort_values("is_sr", ascending=False).head(6).index)
    res = []
    for k in picks:
        fam, p, r, ar = cache[k]
        is_sr, oos_sr = T.loc[k, "is_sr"], T.loc[k, "oos_sr"]
        t = {"1_oos": oos_sr > 0 and oos_sr >= 0.5 * is_sr}
        fk = [x for x in T.index if T.loc[x, "fam"] == fam]
        wf = []
        for yr in range(2021, 2027):
            best = max(fk, key=lambda x: E.sharpe(cache[x][2].loc[f"{yr-2}":f"{yr-1}"]))
            wf.append(cache[best][2].loc[f"{yr}"])
        wf_sr = E.sharpe(pd.concat(wf))
        t["2_walkforward"] = wf_sr > 0.3
        r2, _ = C.run(C.weights(fam, p), fee=2 * FEE)
        t["3_fees_x2"] = E.sharpe(r2) > 0 and E.sharpe(r2.loc[OOS_START:]) > 0
        dsr = E.deflated_sharpe(r, n_trials, srv)
        t["4_dsr"] = dsr > 0.95
        per = ar.loc[OOS_START:]
        per = per.loc[:, per.abs().sum() > 0].sum()
        breadth = float((per > 0).mean()) if len(per) else 0.0
        t["5_breadth"] = breadth >= 0.6
        nbs = []
        for kk, v in p.items():
            vals = FAMILIES[fam][kk]
            i = vals.index(v)
            for j in (i - 1, i + 1):
                if 0 <= j < len(vals):
                    q = dict(p); q[kk] = vals[j]
                    nbs.append(T.loc[key(fam, q), "is_sr"])
        nb = float(np.median(nbs)) if nbs else 0
        t["6_param_stability"] = is_sr > 0 and nb >= 0.5 * is_sr
        a, at, beta = alpha_t(r, bench)
        a_o, _, _ = alpha_t(r.loc[OOS_START:], bench.loc[OOS_START:])
        t["7_alpha_vs_ingenuo"] = at > 2 and a_o > 0
        m = E.metrics(r); mo = E.metrics(r.loc[OOS_START:])
        res.append({"estrategia": k, "is_sr": round(is_sr, 2), "oos_sr": round(oos_sr, 2), "wf": round(wf_sr, 2),
                    "oos_fee2x": round(E.sharpe(r2.loc[OOS_START:]), 2), "dsr": round(dsr, 3), "breadth": round(breadth, 2),
                    "alpha_t": round(at, 2), "cagr": round(m["cagr"], 3), "cagr_oos": round(mo["cagr"], 3),
                    "maxdd": round(m["maxdd"], 3), "peor_dia": round(float(r.min()), 4),
                    "pasa": sum(t.values()), "falla": [x for x, v in t.items() if not v]})
    out = pd.DataFrame(res).sort_values(["pasa", "oos_sr"], ascending=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 50)
    print(out.to_string(index=False))
    return out, T, cache, C, bench


if __name__ == "__main__":
    main()
