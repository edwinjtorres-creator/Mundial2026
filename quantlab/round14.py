"""Ronda 14: más estrategias no-momentum. TODO declarado antes de ver resultados (10 reglas, N = 1.376 + 10 = 1.386).
Cripto (universo point-in-time top 20 de Binance; IS hasta 2022, OOS 2023–; coste 0,15%; rebalanceo cada 7 días;
benchmark = top 20 a pesos iguales; sin filtro de BTC, para medir la señal sola):
 C1 Baja volatilidad: las 5 con menor volatilidad de 30 días.
 C2 Máximo de 52 semanas: las 5 más cerca de su máximo de 365 días.
 C3 Atención: las 5 con mayor volumen de 7 días / volumen de 90 días.
 C4 Funding BTC: BTC si el funding medio de 7 días < su mediana de 90 días; si no, efectivo (benchmark: BTC). IS 2020–22.
 C5 Funding transversal: las 5 del top 20 con menor funding medio de 7 días. IS 2020–22.
 C6 Hora del día: BTC solo en las horas UTC con rentabilidad media > 0 en 2018–2022; coste 0,05% por cambio (maker).
Reversión a largo plazo (De Bondt y Thaler), mensual, IS hasta 1999, OOS 2000–; coste 0,10%:
 L1/L2 Países: los 5 con peor rentabilidad de 36 / 60 meses (saltando los últimos 12). Benchmark: países a pesos iguales.
 L3/L4 48 industrias de EE. UU.: las 10 peores de 36 / 60 meses (saltando 12). Benchmark: mercado."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import deflated_sharpe
from .evolve import Lab
from .nonmom import alpha, sh, st

N_TRIALS = 1386


def xs_top(signal, mask, k=5, every=7, largest=True):
    s = signal.where(mask)
    rk = s.rank(axis=1, ascending=not largest)
    w = (rk <= k).astype(float)
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    keep = np.arange(len(w)) % every == 0
    return w.where(pd.Series(keep, index=w.index), np.nan).ffill().fillna(0)


def run_w(w, ret, fee):
    wl = w.shift(1).fillna(0)
    return (wl * ret.fillna(0)).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * fee


def crypto():
    lab = Lab(); c, ret, mask = lab.c, lab.ret, lab.mask
    qv = lab.P["quote_volume"]
    R, B = {}, {}
    ew = (ret.where(mask)).mean(axis=1).fillna(0)
    R["C1 Cripto baja volatilidad"] = run_w(xs_top(ret.rolling(30).std(), mask, largest=False), ret, 0.0015)
    R["C2 Cripto cerca del máximo anual"] = run_w(xs_top(c / c.rolling(365, min_periods=180).max(), mask), ret, 0.0015)
    R["C3 Cripto atención (volumen)"] = run_w(xs_top(qv.rolling(7).mean() / qv.rolling(90).mean(), mask), ret, 0.0015)
    for k in R:
        B[k] = ew
    f = pd.read_csv(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "data", "funding_daily.csv.gz"),
                    index_col=0, parse_dates=True)
    f.index = f.index.tz_localize(None) if f.index.tz is not None else f.index
    cidx = c.index.tz_localize(None) if c.index.tz is not None else c.index
    f = f.reindex(cidx)
    f7 = f.rolling(7, min_periods=5).mean()
    on = (f7["BTCUSDT"] < f7["BTCUSDT"].rolling(90, min_periods=60).median()).astype(float).where(f7["BTCUSDT"].notna())
    on.index = c.index
    btc = ret["BTCUSDT"].fillna(0)
    r4 = on.shift(1) * btc - on.diff().abs().fillna(0) * 0.0015
    R["C4 Funding BTC (contrarian)"] = r4.where(on.shift(1).notna()); B["C4 Funding BTC (contrarian)"] = btc
    sig = pd.DataFrame({col: f7[col.split("#")[0]].values if col.split("#")[0] in f7 else np.nan for col in c.columns}, index=c.index)
    m5 = mask & sig.notna()
    r5 = run_w(xs_top(sig, m5, largest=False), ret, 0.0015)
    R["C5 Funding transversal (bajo)"] = r5.where(sig.notna().sum(axis=1) >= 10); B["C5 Funding transversal (bajo)"] = ew
    # C6 hora del día
    from .data import load
    h = load("BTCUSDT", "1h")["close"]; hr = h.pct_change().dropna()
    good = hr.loc[:"2022-12-31"].groupby(hr.loc[:"2022-12-31"].index.hour).mean() > 0
    on6 = pd.Series(hr.index.hour.map(good).astype(float), index=hr.index)
    r6h = on6 * hr - on6.diff().abs().fillna(0) * 0.0005
    r6 = (1 + r6h).resample("1D").prod() - 1
    b6 = (1 + hr).resample("1D").prod() - 1
    r6.index = r6.index.tz_localize(None) if r6.index.tz is not None else r6.index; b6.index = r6.index
    R["C6 BTC hora del día"] = r6; B["C6 BTC hora del día"] = b6
    print("  Horas 'buenas' (UTC) según 2018–2022:", [int(x) for x, v in good.items() if v])
    for k in R:
        if R[k].index.tz is not None:
            R[k].index = R[k].index.tz_localize(None)
        if B[k].index.tz is not None:
            B[k] = B[k].copy(); B[k].index = B[k].index.tz_localize(None)
    return R, B


def lt_reversal():
    from .countries import monthly
    from .french import load
    C, rfc = monthly(); C = C.loc["1975":]
    ind, fac = load()
    I = ((1 + ind).resample("ME").prod() - 1).where(ind.resample("ME").count() > 0)
    mkt = (1 + fac["Mkt-RF"] + fac["RF"]).resample("ME").prod() - 1
    rfm = (1 + fac["RF"]).resample("ME").prod() - 1
    R, B, RF = {}, {}, {}
    for X, k, lab_, bench, rf in ((C, 5, "Países", C.mean(axis=1), rfc), (I.loc["1927":], 10, "Industrias", mkt, rfm)):
        idx = (1 + X.fillna(0)).cumprod().where(X.notna())
        for n in (36, 60):
            past = idx.shift(12) / idx.shift(12 + n) - 1
            rk = past.rank(axis=1, ascending=True)
            w = (rk <= k).astype(float); w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0)
            r = run_w(w.fillna(0), X, 0.001).where(w.notna().any(axis=1) & (w.sum(axis=1) > 0))
            name = f"L {lab_} perdedores {n}m"
            R[name], B[name], RF[name] = r.dropna(), bench, rf
    return R, B, RF


def main():
    rows, allv = [], []
    print(f"{'':<34}{'IS anual':>9}{'Sh':>6} |{'OOS anual':>10}{'Sh':>6}{'caída':>7} | bench OOS {'anual':>6}{'Sh':>6} | alfa OOS     | subperiodos OOS")
    Rc, Bc = crypto()
    z = lambda s: pd.Series(0.0, index=s.index)
    for k, r in Rc.items():
        r = r.dropna(); b = Bc[k].reindex(r.index); rf = z(r)
        isr, oos = r.loc[:"2022-12-31"], r.loc["2023-01-01":]
        ci, si, _ = st(isr, rf, 365); co, so, do = st(oos, rf, 365); cb, sb, _ = st(b.loc["2023":], rf, 365)
        a, t, _ = alpha(oos, b.loc["2023":], rf.loc["2023":], 365)
        subs = " / ".join(f"{sh(r.loc[y:y], rf.loc[y:y], 365):5.2f}" for y in ("2023", "2024", "2025", "2026"))
        print(f"{k:<34}{ci:9.1%}{si:6.2f} |{co:10.1%}{so:6.2f}{do:7.0%} | {cb:15.1%}{sb:6.2f} | {a:+6.1%} t={t:4.1f} | {subs}  (2023/24/25/26)")
        allv.append(so / np.sqrt(365)); rows.append((k, oos, rf.loc["2023":]))
    Rl, Bl, RFl = lt_reversal()
    for k, r in Rl.items():
        rf = RFl[k].reindex(r.index).fillna(0); b = Bl[k].reindex(r.index)
        ci, si, _ = st(r.loc[:"1999"], rf, 12); co, so, do = st(r.loc["2000":], rf, 12); cb, sb, _ = st(b.loc["2000":], rf, 12)
        a, t, _ = alpha(r.loc["2000":], b.loc["2000":], rf.loc["2000":], 12)
        subs = " / ".join(f"{sh(r.loc[x:y], rf.loc[x:y], 12):5.2f}" for x, y in (("2000", "2009"), ("2010", "2019"), ("2020", None)))
        print(f"{k:<34}{ci:9.1%}{si:6.2f} |{co:10.1%}{so:6.2f}{do:7.0%} | {cb:15.1%}{sb:6.2f} | {a:+6.1%} t={t:4.1f} | {subs}  (2000s/2010s/2020s)")
        allv.append(so / np.sqrt(12)); rows.append((k, r.loc["2000":], rf.loc["2000":]))
    # la regla C6 (−4,45 de Sharpe por costes) distorsiona la varianza de los intentos: se excluye solo de ese cálculo
    # varianza por grupo (Sharpe diarios en cripto, mensuales en reversión), sin la regla C6 (−4,45 por costes)
    vc = float(np.var([x for x, (k, _, _) in zip(allv, rows) if k.startswith("C") and not k.startswith("C6")]))
    vl = float(np.var([x for x, (k, _, _) in zip(allv, rows) if k.startswith("L")]))
    print(f"\nDeflated Sharpe OOS (N={N_TRIALS}): " + "  ".join(
        f"{k.split()[0]}{k.split()[1][:4]}: {deflated_sharpe((o - rf).dropna(), N_TRIALS, vc if k.startswith('C') else vl):.2f}" for k, o, rf in rows))


if __name__ == "__main__":
    main()
