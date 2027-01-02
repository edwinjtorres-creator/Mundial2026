"""Backtest en dólares, operación por operación, del momentum sectorial de EE. UU. (12 sectores de Ken French,
equivalentes a los ETFs Select Sector SPDR), con la misma regla y el mismo rebalanceo semanal (viernes) que quantlab.etf.
El efectivo rinde como las letras del Tesoro. Coste 0,05% por operación. Periodo por defecto: los últimos 10 años."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import etf
from .french import load, load12
from .report_trades import simulate, write

CAPITAL0 = 10_000.0
FEE = etf.FEE
MIN_ORDER = 15.0
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "backtest_sectores_operaciones.xlsx")
SECTOR_NAMES = {"NoDur": "Consumo básico (XLP)", "Durbl": "Bienes duraderos (XLY)", "Manuf": "Industria (XLI)",
                "Enrgy": "Energía (XLE)", "Chems": "Química (XLB)", "BusEq": "Tecnología (XLK)",
                "Telcm": "Telecom (XLC)", "Utils": "Servicios públicos (XLU)", "Shops": "Comercio (XLY)",
                "Hlth": "Salud (XLV)", "Money": "Financiero (XLF)", "Other": "Otros (XLI/XLB)"}


def prices():
    ind, (_, fac) = load12(), load()
    idx = fac.index.intersection(ind.index)
    px = (1 + ind.loc[idx].fillna(0)).cumprod()
    px[etf.MARKET] = (1 + fac.loc[idx, "Mkt-RF"] + fac.loc[idx, "RF"]).cumprod()
    return px, fac.loc[idx, "RF"]


def build(years=10):
    px, rf = prices()
    W = etf.weights(px)
    sectors = [c for c in px.columns if c != etf.MARKET]
    end = px.index[-1]
    start = px.index[px.index >= end - pd.DateOffset(years=years)][0]
    lab = SimpleNamespace(c=px[sectors], start=start)
    trades, daily, closed, held = simulate(lab, W[sectors], fee=FEE, min_order=MIN_ORDER, capital=CAPITAL0, cash_ret=rf)
    ren = lambda x: SECTOR_NAMES.get(x, x)
    trades["moneda"] = trades["moneda"].map(ren); closed["moneda"] = closed["moneda"].map(ren)
    for k, v in SECTOR_NAMES.items():
        held["cartera"] = held["cartera"].str.replace(rf"\b{k}\b", v.split(" (")[0], regex=True)
    held["cartera"] = held["cartera"].str.replace("100% USDT", "100% letras del Tesoro")
    daily = daily.drop(columns=["btc_precio"]).set_index("fecha")
    eq = daily["capital_usd"]
    mkt = px[etf.MARKET].loc[start:]
    mkt_eq = CAPITAL0 * mkt / mkt.iloc[0]
    daily["btc_mantener_usd"] = mkt_eq.values
    daily["caida_desde_max"] = eq / eq.cummax() - 1
    daily = daily.rename(columns={"efectivo_usd": "efectivo_usd"}).join(held.set_index("fecha"))
    closed["resultado_usd"] = closed["vendido"] - closed["comprado"]
    closed["resultado_pct"] = closed["resultado_usd"] / closed["comprado"]
    closed["dias"] = [(pd.Timestamp(s if s != "abierta" else daily.index[-1]) - pd.Timestamp(e)).days
                      for e, s in zip(closed["entrada"], closed["salida"])]
    closed = closed.sort_values("entrada")[["moneda", "entrada", "salida", "dias", "n_ordenes", "comprado", "vendido",
                                            "comisiones", "resultado_usd", "resultado_pct"]]
    done = closed[closed["salida"] != "abierta"]
    r = eq.pct_change().dropna(); rfa = rf.reindex(pd.to_datetime(r.index)).fillna(0).values
    mr = mkt.pct_change().dropna()
    yrs = (pd.Timestamp(daily.index[-1]) - pd.Timestamp(daily.index[0])).days / 365.25
    sh = lambda x, f: float(np.mean(x - f) / np.std(x) * np.sqrt(252))
    mdd = lambda e: float((e / e.cummax() - 1).min())
    summary = [
        ("Estrategia", "Momentum sectorial EE. UU. con filtro de mercado (ensemble de 16 reglas, rebalanceo semanal los viernes)"),
        ("Periodo", f"{daily.index[0]} → {daily.index[-1]} (últimos {years} años; todo fuera de muestra)"),
        ("Capital inicial (USD)", CAPITAL0),
        ("Capital final (USD)", round(eq.iloc[-1], 2)),
        ("Multiplicador", round(eq.iloc[-1] / CAPITAL0, 2)),
        ("Rentabilidad anual compuesta (CAGR)", f"{(eq.iloc[-1]/CAPITAL0)**(1/yrs)-1:.1%}"),
        ("Sharpe anualizado (sobre letras del Tesoro)", round(sh(r.values, rfa), 2)),
        ("Volatilidad anual", f"{r.std()*np.sqrt(252):.0%}"),
        ("Caída máxima", f"{mdd(eq):.1%}"),
        ("Mercado EE. UU. comprar y mantener: capital final (USD)", round(mkt_eq.iloc[-1], 2)),
        ("Mercado: rentabilidad anual", f"{(mkt_eq.iloc[-1]/CAPITAL0)**(1/yrs)-1:.1%}"),
        ("Mercado: Sharpe", round(sh(mr.values, rf.reindex(mr.index).fillna(0).values), 2)),
        ("Mercado: caída máxima", f"{mdd(mkt_eq):.1%}"),
        ("Órdenes ejecutadas", len(trades)),
        ("Comisiones + deslizamiento totales (USD)", round(trades["comision_usd"].sum(), 2)),
        ("Operaciones cerradas (entrada→salida por sector)", len(done)),
        ("Operaciones ganadoras", f"{(done['resultado_usd'] > 0).mean():.0%}"),
        ("Ganancia media de las ganadoras", f"{done.loc[done.resultado_usd > 0, 'resultado_pct'].mean():.1%}"),
        ("Pérdida media de las perdedoras", f"{done.loc[done.resultado_usd <= 0, 'resultado_pct'].mean():.1%}"),
        ("Mejor operación", f"{done.loc[done.resultado_usd.idxmax(), 'moneda']} {done.resultado_pct.max():.0%} (+{done.resultado_usd.max():,.0f} $)"),
        ("Peor operación", f"{done.loc[done.resultado_usd.idxmin(), 'moneda']} {done.resultado_pct.min():.0%} ({done.resultado_usd.min():,.0f} $)"),
        ("Días invertido (exposición > 1%)", f"{(daily['exposicion'] > 0.01).mean():.0%}"),
        ("Costes supuestos", "0,05% por orden; órdenes < 15 $ no se ejecutan; el efectivo rinde como las letras del Tesoro"),
        ("Datos", "Carteras diarias de 12 sectores de Kenneth French (Dartmouth). Los ETFs reales (XLK, XLE…) se validan con "
                  "`python -m quantlab.etf validate` desde tu equipo; pueden diferir algo de estos sectores."),
        ("Aviso", "Backtest hipotético. La estrategia se diseñó con datos 1946–1999, así que estos 10 años son fuera de muestra. "
                  "Sin impuestos. No es asesoramiento financiero."),
    ]
    yearly = pd.DataFrame({"capital_fin_usd": eq.groupby(pd.to_datetime(eq.index).year).last()})
    yearly["capital_inicio_usd"] = [CAPITAL0] + list(yearly["capital_fin_usd"].iloc[:-1])
    yearly["rentabilidad"] = yearly["capital_fin_usd"] / yearly["capital_inicio_usd"] - 1
    mt = pd.Series(mkt_eq.values, index=pd.to_datetime(daily.index)); mty = mt.groupby(mt.index.year).last()
    yearly["btc_rentabilidad"] = mty.values / np.array([CAPITAL0] + list(mty.iloc[:-1])) - 1
    ty = pd.to_datetime(trades["fecha"]).dt.year
    yearly["ordenes"] = trades.groupby(ty).size().reindex(yearly.index).fillna(0).astype(int)
    yearly["comisiones_usd"] = trades.groupby(ty)["comision_usd"].sum().reindex(yearly.index).fillna(0)
    yearly.index.name = "año"
    yearly = yearly[["capital_inicio_usd", "capital_fin_usd", "rentabilidad", "btc_rentabilidad", "ordenes", "comisiones_usd"]]
    rules = [f"Cada viernes: si el mercado (SPY) > su media de {p['trend']} días, comprar a partes iguales los {p['k']} sectores "
             f"con mayor subida en {p['n']} días{' (saltando el último mes)' if p['skip'] else ''}; si no, letras del Tesoro"
             for p in etf.MEMBERS]
    return summary, trades, closed, daily, yearly, rules


NAMES = {"moneda": "Sector", "n_monedas": "Nº sectores", "efectivo_usd": "Efectivo (letras del Tesoro)",
         "btc_mantener_usd": "Mercado EE. UU. (USD)", "btc_rentabilidad": "Mercado rentabilidad"}

if __name__ == "__main__":
    years = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    data = build(years)
    p = write(OUT, data=data, names=NAMES, chart_title="Capital (USD, escala log): estrategia vs mercado EE. UU.")[0]
    for k, v in data[0][:22]:
        print(f"{k}: {v}")
    print(data[4].to_string())
    print(p)
