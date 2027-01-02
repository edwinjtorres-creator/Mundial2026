"""Ronda oro (PAXG/USDT en Binance spot, 2020-08 → hoy).
1) Reglas de tendencia y reversión sobre el oro (solo largo), con las pruebas de eliminación.
2) Combinación declarada de antemano: usar oro en lugar del efectivo de la estrategia cripto."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from . import engine as E
from .data import load
from .search import alpha_t
from .strategies import hold_state, rsi

FEE = 0.0020
IS_END = "2022-12-31"
OOS_START = "2023-01-01"
PRIOR_TRIALS = 934


def sig(c, fam, p):
    if fam == "sma_trend":
        return (c > c.rolling(p["n"]).mean()).astype(float)
    if fam == "tsmom":
        return (c.pct_change(p["n"], fill_method=None) > 0).astype(float)
    if fam == "ma_cross":
        return (c.rolling(p["fast"]).mean() > c.rolling(p["slow"]).mean()).astype(float)
    if fam == "donchian":
        f = c.to_frame()
        up = f >= f.rolling(p["n"]).max().shift(1)
        dn = f <= f.rolling(p["n"] // 2).min().shift(1)
        return hold_state(up, dn).iloc[:, 0]
    if fam == "rsi_revert":
        f = c.to_frame()
        r = rsi(f, p["n"])
        return hold_state(r < p["lo"], r > p["hi"]).iloc[:, 0]
    if fam == "boll_revert":
        f = c.to_frame()
        m, s = f.rolling(p["n"]).mean(), f.rolling(p["n"]).std()
        return hold_state(f < m - p["k"] * s, f > m).iloc[:, 0]
    raise KeyError(fam)


FAMILIES = {
    "sma_trend": {"n": [20, 50, 100, 150, 200]},
    "tsmom": {"n": [21, 63, 126, 252]},
    "ma_cross": {"fast": [10, 20, 50], "slow": [50, 100, 200]},
    "donchian": {"n": [20, 50, 100]},
    "rsi_revert": {"n": [2, 5, 14], "lo": [20, 30], "hi": [50, 70]},
    "boll_revert": {"n": [20, 50], "k": [1.5, 2.0]},
}


def grid(space):
    ks = list(space)
    for v in itertools.product(*[space[k] for k in ks]):
        p = dict(zip(ks, v))
        if "fast" in p and p["fast"] >= p["slow"]:
            continue
        yield p


def bt(c, pos, fee=FEE):
    ret = c.pct_change(fill_method=None).fillna(0)
    held = pos.shift(1).fillna(0)
    cost = pos.diff().abs().fillna(pos.abs()) * fee
    return held * ret - cost.shift(1).fillna(0)


def rules():
    c = load("PAXGUSDT", "1d")["close"]
    start = c.index[0] + pd.Timedelta(days=200)
    bh = c.pct_change(fill_method=None).fillna(0).loc[start:]
    rows, cache = [], {}
    for fam, space in FAMILIES.items():
        for p in grid(space):
            r = bt(c, sig(c, fam, p)).loc[start:]
            k = fam + str(p)
            cache[k] = (fam, p, r)
            rows.append({"k": k, "fam": fam, "is": E.sharpe(r.loc[:IS_END]), "oos": E.sharpe(r.loc[OOS_START:]),
                         "srd": r.mean() / r.std() if r.std() > 0 else 0})
    T = pd.DataFrame(rows).set_index("k")
    n_new = len(T)
    n_total = PRIOR_TRIALS + n_new
    srv = T["srd"].var()
    print(f"Intentos nuevos: {n_new} (total acumulado {n_total}) | datos {c.index[0].date()} → {c.index[-1].date()}")
    print(f"Comprar y mantener PAXG: IS SR={E.sharpe(bh.loc[:IS_END]):.2f} OOS SR={E.sharpe(bh.loc[OOS_START:]):.2f} "
          f"CAGR={E.metrics(bh)['cagr']:.1%} maxDD={E.metrics(bh)['maxdd']:.0%}")
    picks = {T[T.fam == f]["is"].idxmax() for f in FAMILIES} | set(T.sort_values("is", ascending=False).head(4).index)
    out = []
    for k in picks:
        fam, p, r = cache[k]
        t = {"1_oos": T.loc[k, "oos"] > 0 and T.loc[k, "oos"] >= 0.5 * T.loc[k, "is"]}
        fk = [x for x in T.index if T.loc[x, "fam"] == fam]
        wf = []
        for yr in range(2022, 2027):
            best = max(fk, key=lambda x: E.sharpe(cache[x][2].loc[f"{yr-2}":f"{yr-1}"]))
            wf.append(cache[best][2].loc[f"{yr}"])
        wf_sr = E.sharpe(pd.concat(wf))
        t["2_walkforward"] = wf_sr > 0.3
        r2 = bt(c, sig(c, fam, p), 2 * FEE).loc[start:]
        t["3_fees_x2"] = E.sharpe(r2) > 0 and E.sharpe(r2.loc[OOS_START:]) > 0
        dsr = E.deflated_sharpe(r, n_total, srv)
        t["4_dsr"] = dsr > 0.95
        # con un solo activo, "amplitud" = consistencia por año (>= 60% de años positivos)
        yrs = r.groupby(r.index.year).sum()
        t["5_consistencia_anual"] = (yrs > 0).mean() >= 0.6
        nbs = []
        for kk, v in p.items():
            vals = FAMILIES[fam][kk]; i = vals.index(v)
            for j in (i - 1, i + 1):
                if 0 <= j < len(vals):
                    q = dict(p); q[kk] = vals[j]
                    if fam + str(q) in T.index:
                        nbs.append(T.loc[fam + str(q), "is"])
        t["6_param_stability"] = T.loc[k, "is"] > 0 and (np.median(nbs) if nbs else 0) >= 0.5 * T.loc[k, "is"]
        a, at, beta = alpha_t(r, bh)
        a_o, _, _ = alpha_t(r.loc[OOS_START:], bh.loc[OOS_START:])
        t["7_alpha_vs_mantener"] = at > 2 and a_o > 0
        m = E.metrics(r)
        out.append({"estrategia": k, "is": round(T.loc[k, "is"], 2), "oos": round(T.loc[k, "oos"], 2), "wf": round(wf_sr, 2),
                    "dsr": round(dsr, 3), "alpha_t": round(at, 2), "beta": round(beta, 2), "cagr": round(m["cagr"], 3),
                    "maxdd": round(m["maxdd"], 3), "pasa": sum(t.values()), "falla": [x for x, v in t.items() if not v]})
    df = pd.DataFrame(out).sort_values(["pasa", "oos"], ascending=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(df.to_string(index=False))
    return n_total


def combo():
    """Declarado antes de mirar: la estrategia cripto tal cual; la fracción en efectivo se mantiene en PAXG
    (variante A: siempre; variante B: solo si PAXG > su SMA200). 2 intentos más."""
    from .evolve import Lab
    from .final import ensemble_weights, evaluate
    lab = Lab()
    w = ensemble_weights(lab)
    crypto = evaluate(lab, w)
    c = load("PAXGUSDT", "1d")["close"].reindex(lab.c.index)
    g = c.pct_change(fill_method=None).fillna(0)
    cash = (1 - w.sum(axis=1)).clip(lower=0)
    res = {}
    for name, gpos in [("A_oro_siempre_en_el_efectivo", cash.where(c.notna(), 0.0)),
                       ("B_oro_en_efectivo_si_tendencia", (cash * (c > c.rolling(200).mean())).where(c.notna(), 0.0))]:
        cost = gpos.diff().abs().fillna(0) * FEE
        res[name] = (crypto + (gpos.shift(1).fillna(0) * g - cost.shift(1).fillna(0)).loc[crypto.index])
    start = c.first_valid_index() + pd.Timedelta(days=200)
    print("\n== Combinación con la estrategia cripto (desde", start.date(), ") ==")
    rows = [("Cripto sola (efectivo a 0%)", crypto)] + list(res.items())
    for name, r in rows:
        r = r.loc[start:]
        m, mo = E.metrics(r), E.metrics(r.loc[OOS_START:])
        print(f"  {name:<34} SR={m['sharpe']:.2f} OOS SR={mo['sharpe']:.2f} CAGR={m['cagr']:.0%} "
              f"OOS CAGR={mo['cagr']:.0%} maxDD={m['maxdd']:.0%}")
    yr = pd.DataFrame({n: r.loc[start:] for n, r in rows}).groupby(lambda d: d.year).apply(lambda d: (1 + d).prod() - 1)
    print((yr * 100).round(0).to_string())
    corr = crypto.loc[start:].corr(g.loc[start:])
    print(f"  correlación diaria cripto-estrategia vs oro: {corr:.2f}")


if __name__ == "__main__":
    rules()
    combo()
