"""Candidato final declarado ANTES de mirar su resultado: ensemble sin optimizar de la familia
superviviente. Ejecuta las 7 pruebas + tortura, exporta reglas, señales y datos del informe."""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

from . import engine as E
from .evolve import Lab, rule_text
from .search import IS_END, OOS_START, alpha_t

N_TRIALS = 804 + 1  # todo lo probado antes en esta investigación + este
BASE = dict(skip=0, rebal=1, regime="btc_sma", weight="equal", voltarget=0, min_mom=-1.0)
MEMBERS = [dict(BASE, n=n, k=k, trend=t) for n, k, t in itertools.product([7, 14, 30, 60], [3, 5], [50, 100, 200])]
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def trial_sr_variance(lab):
    """Varianza real de los Sharpe diarios de TODOS los intentos de la investigación
    (ronda 1: 219 reglas; ronda 2: configuraciones evaluadas por la evolución)."""
    from .search import run
    from .strategies import FAMILIES, grid
    from .evolve import evolve
    import contextlib, io
    srs = []
    for fam, (_, space) in FAMILIES.items():
        for p in grid(space):
            x = run(fam, p, lab.P)[0].loc[lab.start:]
            srs.append(x.mean() / x.std() if x.std() > 0 else 0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        _, seen = evolve(lab)
    for k in seen:
        x = lab.returns(json.loads(k))
        srs.append(x.mean() / x.std() if x.std() > 0 else 0.0)
    print(f"  intentos usados para la varianza de Sharpe: {len(srs)}")
    return float(np.var(srs))


def ensemble_weights(lab):
    return sum(lab.positions(p) for p in MEMBERS) / len(MEMBERS)


def evaluate(lab, w, fee=E.FEE, lag=0):
    w = w.shift(lag).fillna(0)
    return E.strat_returns(w, lab.c, fee).sum(axis=1).loc[lab.start:]


def main():
    lab = Lab()
    w = ensemble_weights(lab)
    r = evaluate(lab, w)
    bench = lab.bench
    btc = lab.ret["BTCUSDT"].loc[lab.start:].fillna(0)
    srv = trial_sr_variance(lab)
    res = {}
    is_sr, oos_sr = E.sharpe(r.loc[:IS_END]), E.sharpe(r.loc[OOS_START:])
    r2 = evaluate(lab, w, fee=2 * E.FEE)
    a, t, beta = alpha_t(r, bench)
    a_o, t_o, _ = alpha_t(r.loc[OOS_START:], bench.loc[OOS_START:])
    dsr = E.deflated_sharpe(r, N_TRIALS, srv)
    # walk-forward: elegir cada año el mejor miembro con 3 años previos
    wf = []
    for yr in range(2020, lab.c.index[-1].year + 1):
        best = max(MEMBERS, key=lambda p: E.sharpe(lab.returns(p).loc[f"{yr-3}":f"{yr-1}"]))
        wf.append(lab.returns(best).loc[f"{yr}"])
    wf_sr = E.sharpe(pd.concat(wf))
    # amplitud: subuniversos aleatorios (la mitad de los activos, BTC siempre incluido)
    rng = np.random.default_rng(1)
    cols = list(lab.c.columns)
    wins = 0
    for i in range(20):
        sub = set(rng.choice(cols, size=len(cols) // 2, replace=False)) | {"BTCUSDT"}
        P2 = {f: lab.P[f][sorted(sub)] for f in lab.P}
        l2 = Lab(P2)
        r_sub = evaluate(l2, ensemble_weights(l2))
        wins += E.sharpe(r_sub.loc[OOS_START:]) > E.sharpe(l2.bench.loc[OOS_START:])
    breadth = wins / 20
    # estabilidad: dispersión de los miembros
    member_oos = [E.sharpe(lab.returns(p).loc[OOS_START:]) for p in MEMBERS]
    tests = {
        "1. Fuera de muestra (2023-2026) Sharpe > 0 y >= 50% del IS": oos_sr > 0 and oos_sr >= 0.5 * is_sr,
        "2. Walk-forward anual Sharpe > 0.3": wf_sr > 0.3,
        "3. Comisiones x2: Sharpe total y OOS > 0": E.sharpe(r2) > 0 and E.sharpe(r2.loc[OOS_START:]) > 0,
        f"4. Deflated Sharpe > 0.95 (N={N_TRIALS} intentos)": dsr > 0.95,
        "5. Gana a comprar-y-mantener en >= 70% de subuniversos aleatorios (OOS)": breadth >= 0.7,
        "6. Estabilidad: >= 80% de los 24 miembros con Sharpe OOS > 0": np.mean(np.array(member_oos) > 0) >= 0.8,
        "7. Alfa vs cartera top20 (t > 2) y alfa OOS > 0": t > 2 and a_o > 0,
    }
    torture = {
        "sharpe_retraso_1_dia_OOS": E.sharpe(evaluate(lab, w, lag=1).loc[OOS_START:]),
        "sharpe_sin_top20_dias": E.sharpe(r.drop(r.nlargest(20).index)),
        "sharpe_sin_top50_dias": E.sharpe(r.drop(r.nlargest(50).index)),
        "bench_sin_top20_dias": E.sharpe(bench.drop(bench.nlargest(20).index)),
        "rotacion_diaria": float(w.diff().abs().sum(axis=1).loc[lab.start:].mean()),
        "exposicion_media": float(w.sum(axis=1).loc[lab.start:].mean()),
    }
    per = {}
    for name, rr in [("estrategia", r), ("top20_comprar_mantener", bench), ("BTC_comprar_mantener", btc)]:
        per[name] = {seg: {k: round(v, 3) for k, v in E.metrics(x).items() if k != "n"}
                     for seg, x in [("IS", rr.loc[:IS_END]), ("OOS", rr.loc[OOS_START:]), ("total", rr)]}
    yearly = pd.DataFrame({"estrategia": r, "top20": bench, "BTC": btc}).groupby(r.index.year).apply(lambda d: (1 + d).prod() - 1)

    print("=== CANDIDATO FINAL: ensemble de 24 reglas de momentum entre criptos con filtro BTC ===")
    for k, v in tests.items():
        print(("  PASA  " if v else "  FALLA ") + k)
    print(f"  IS SR={is_sr:.2f}  OOS SR={oos_sr:.2f}  WF SR={wf_sr:.2f}  OOS fee2x={E.sharpe(r2.loc[OOS_START:]):.2f}")
    print(f"  DSR={dsr:.3f}  alfa anual={a:.2f} (t={t:.2f}) beta={beta:.2f}  amplitud={breadth:.2f}")
    print(f"  miembros OOS SR: min={min(member_oos):.2f} mediana={np.median(member_oos):.2f} max={max(member_oos):.2f}")
    print("  tortura:", {k: round(v, 2) for k, v in torture.items()})
    print(json.dumps(per, indent=1))
    print((yearly * 100).round(0).to_string())

    os.makedirs(OUT, exist_ok=True)
    eq = pd.DataFrame({"estrategia": (1 + r).cumprod(), "top20": (1 + bench).cumprod(), "BTC": (1 + btc).cumprod()})
    dd = eq / eq.cummax() - 1
    last = w.iloc[-1]
    signals = {s: round(float(v), 4) for s, v in last[last > 1e-6].sort_values(ascending=False).items()}
    report = {
        "fecha_datos": str(lab.c.index[-1].date()),
        "tests": {k: bool(v) for k, v in tests.items()},
        "metricas": per, "tortura": {k: round(v, 3) for k, v in torture.items()},
        "is_sr": round(is_sr, 3), "oos_sr": round(oos_sr, 3), "wf_sr": round(wf_sr, 3),
        "dsr": round(dsr, 3), "alpha_t": round(t, 2), "beta": round(beta, 2), "amplitud": breadth,
        "miembros_oos_sr": [round(x, 2) for x in member_oos],
        "anual": {int(y): {k: round(float(v), 4) for k, v in row.items()} for y, row in yearly.iterrows()},
        "curva": {"fechas": [str(d.date()) for d in eq.index[::3]],
                  **{c: [round(float(x), 4) for x in eq[c].iloc[::3]] for c in eq},
                  **{f"dd_{c}": [round(float(x), 4) for x in dd[c].iloc[::3]] for c in eq}},
        "senal_actual": signals,
    }
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), ensure_ascii=False)
    bot = {"nombre": "xs_momentum_btc_regime_ensemble", "datos": "velas diarias Binance spot, cierre 00:00 UTC",
           "ejecucion": "una vez al día tras el cierre; solo largo, sin apalancamiento",
           "peso_final": "promedio de los pesos de los 24 miembros",
           "miembros": [rule_text(p) for p in MEMBERS]}
    json.dump(bot, open(os.path.join(OUT, "bot.json"), "w"), ensure_ascii=False, indent=1)
    print("\nSeñal para la próxima vela (pesos de cartera):", signals or "TODO EN EFECTIVO (régimen bajista)")
    return report


if __name__ == "__main__":
    main()
