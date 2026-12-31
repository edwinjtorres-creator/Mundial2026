"""Busca estrategias y aplica 7 pruebas de eliminación. Cuenta TODOS los intentos para el DSR."""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from . import engine as E
from .data import BROAD
from .strategies import CROSS_SECTIONAL, FAMILIES, grid
from .universe import build

IS_END = "2022-12-31"
OOS_START = "2023-01-01"




def run(fam, params, P, fee=E.FEE):
    func, _ = FAMILIES[fam]
    pos = func(P, **params)
    close = P["close"]
    if fam in CROSS_SECTIONAL:
        k = params["k"]
        pos = pos / k
        ar = E.strat_returns(pos, close, fee)
        return ar.sum(axis=1, min_count=1).fillna(0.0), ar
    mask = P["mask"]
    pos = pos.where(mask, 0.0)
    ar = E.strat_returns(pos, close, fee)
    return E.portfolio(ar, mask), ar


def alpha_t(r, b):
    df = pd.concat([r, b], axis=1).dropna()
    y, x = df.iloc[:, 0].values, df.iloc[:, 1].values
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    s2 = res @ res / (len(y) - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[0] * E.ANN), float(coef[0] / math.sqrt(cov[0, 0])), float(coef[1])


def neighbors(params, space):
    out = []
    for k, v in params.items():
        vals = space[k]
        i = vals.index(v)
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                q = dict(params)
                q[k] = vals[j]
                if "fast" in q and q["fast"] >= q["slow"]:
                    continue
                out.append(q)
    return out


def key(fam, p):
    return fam + "(" + ",".join(f"{k}={v}" for k, v in p.items()) + ")"


def main(symbols=BROAD, top_n=20):
    P = build(symbols, top_n=top_n)
    symbols = list(P["close"].columns)
    close = P["close"]
    start = close.index[0] + pd.Timedelta(days=365)  # calentamiento de indicadores
    bench = E.portfolio(close.pct_change(fill_method=None), P["mask"]).loc[start:]
    btc = close["BTCUSDT"].pct_change(fill_method=None).loc[start:].fillna(0)

    # ---- 1) evaluar todo el espacio ----
    rows, cache = [], {}
    for fam, (_, space) in FAMILIES.items():
        for p in grid(space):
            r, ar = run(fam, p, P)
            r = r.loc[start:]
            cache[key(fam, p)] = (fam, p, r, ar.loc[start:])
            rows.append({"key": key(fam, p), "fam": fam,
                         "is_sr": E.sharpe(r.loc[:IS_END]), "oos_sr": E.sharpe(r.loc[OOS_START:]),
                         "sr_daily": r.mean() / r.std() if r.std() > 0 else 0})
    T = pd.DataFrame(rows).set_index("key")
    n_trials = len(T)
    sr_var = T["sr_daily"].var()
    print(f"Intentos totales: {n_trials}")
    print(f"Referencia cartera equiponderada comprar-y-mantener: IS SR={E.sharpe(bench.loc[:IS_END]):.2f} "
          f"OOS SR={E.sharpe(bench.loc[OOS_START:]):.2f} | BTC: IS {E.sharpe(btc.loc[:IS_END]):.2f} "
          f"OOS {E.sharpe(btc.loc[OOS_START:]):.2f}")

    # ---- 2) selección SOLO con datos in-sample: mejor de cada familia + top global ----
    picks = set(T.sort_values("is_sr", ascending=False).head(15).index)
    for fam in FAMILIES:
        picks.add(T[T.fam == fam]["is_sr"].idxmax())

    results = []
    for k in picks:
        fam, p, r, ar = cache[k]
        space = FAMILIES[fam][1]
        is_sr, oos_sr = T.loc[k, "is_sr"], T.loc[k, "oos_sr"]
        tests = {}
        # T1 fuera de muestra
        tests["1_oos"] = oos_sr > 0 and oos_sr >= 0.5 * is_sr
        # T2 walk-forward: cada año elegir el mejor parámetro de la familia con 3 años previos
        wf = []
        fam_keys = [x for x in T.index if T.loc[x, "fam"] == fam]
        for yr in range(2020, close.index[-1].year + 1):
            tr0, tr1 = f"{yr-3}-01-01", f"{yr-1}-12-31"
            best = max(fam_keys, key=lambda x: E.sharpe(cache[x][2].loc[tr0:tr1]))
            wf.append(cache[best][2].loc[f"{yr}-01-01":f"{yr}-12-31"])
        wf = pd.concat(wf)
        wf_sr = E.sharpe(wf)
        tests["2_walkforward"] = wf_sr > 0.3
        # T3 comisiones dobles
        r2, _ = run(fam, p, P, fee=2 * E.FEE)
        r2 = r2.loc[start:]
        sr2_oos = E.sharpe(r2.loc[OOS_START:])
        tests["3_fees_x2"] = E.sharpe(r2) > 0 and sr2_oos > 0
        # T4 Deflated Sharpe
        dsr = E.deflated_sharpe(r, n_trials, sr_var)
        tests["4_dsr"] = dsr > 0.95
        # T5 amplitud entre activos (OOS)
        if fam in CROSS_SECTIONAL:
            rng = np.random.default_rng(0)
            pos_cnt = 0
            for _ in range(20):
                sub = list(rng.choice(symbols, size=len(symbols) // 2, replace=False))
                if "BTCUSDT" not in sub:
                    sub[0] = "BTCUSDT"
                Ps = {f: P[f][sub] for f in P}
                q = dict(p); q["k"] = min(q["k"], 3)
                rs, _ = run(fam, q, Ps)
                bs = E.portfolio(Ps["close"].pct_change(fill_method=None), Ps["mask"])
                pos_cnt += E.sharpe(rs.loc[OOS_START:]) > E.sharpe(bs.loc[OOS_START:])
            breadth = pos_cnt / 20
            tests["5_breadth"] = breadth >= 0.7
        else:
            elig = P["mask"].loc[OOS_START:].any()
            per = ar.loc[OOS_START:, elig[elig].index].apply(lambda s: E.sharpe(s.dropna()))
            breadth = float((per > 0).mean())
            tests["5_breadth"] = breadth >= 0.65
        # T6 estabilidad de parámetros
        nb = [T.loc[key(fam, q), "is_sr"] for q in neighbors(p, space) if key(fam, q) in T.index]
        nb_med = float(np.median(nb)) if nb else 0.0
        tests["6_param_stability"] = nb_med >= 0.5 * is_sr if is_sr > 0 else False
        # T7 alfa frente a comprar-y-mantener (no solo beta disfrazada)
        a, t, beta = alpha_t(r, bench)
        a_o, t_o, _ = alpha_t(r.loc[OOS_START:], bench.loc[OOS_START:])
        tests["7_alpha"] = t > 2 and a_o > 0
        m = E.metrics(r)
        results.append({"strategy": k, "is_sr": round(is_sr, 2), "oos_sr": round(oos_sr, 2),
                        "wf_sr": round(wf_sr, 2), "oos_sr_fee2x": round(sr2_oos, 2),
                        "dsr": round(dsr, 3), "breadth": round(breadth, 2), "nb_med_sr": round(nb_med, 2),
                        "alpha_ann": round(a, 3), "alpha_t": round(t, 2), "alpha_oos": round(a_o, 3),
                        "beta": round(beta, 2), "cagr": round(m["cagr"], 3), "maxdd": round(m["maxdd"], 3),
                        "passed": sum(tests.values()), "tests": {k2: bool(v) for k2, v in tests.items()}})
    results.sort(key=lambda x: (-x["passed"], -x["oos_sr"]))
    out = pd.DataFrame([{k: v for k, v in r.items() if k != "tests"} for r in results])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(out.to_string(index=False))
    for r in results[:6]:
        print(r["strategy"], {k: ("OK" if v else "X") for k, v in r["tests"].items()})
    return results, T, n_trials


if __name__ == "__main__":
    main()
