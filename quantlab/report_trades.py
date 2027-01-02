"""Backtest en dólares, operación por operación, de la estrategia cripto (la que está en paper trading).
Misma lógica que quantlab.live: al cierre diario, llevar la cartera a los pesos objetivo; diferencias < 15 $ no se operan;
coste 0,15% por operación (comisión 0,10% + deslizamiento 0,05%). Si una moneda deja de cotizar, se vende al último precio."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

from . import engine as E
from .evolve import Lab
from .final import MEMBERS, ensemble_weights
from .evolve import rule_text

CAPITAL0 = 10_000.0
FEE = E.FEE
MIN_ORDER = 15.0
OUT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "backtest_cripto_operaciones.xlsx")


def simulate(lab, W: pd.DataFrame, close=None, start=None, fee=None, min_order=None, capital=None, cash_ret=None):
    """Simulación en dólares. Por defecto, la estrategia cripto; los parámetros permiten reutilizarla (p. ej. sectores).
    cash_ret: rentabilidad diaria del efectivo (letras del Tesoro); None = el efectivo no rinde (USDT)."""
    close = lab.c if close is None else close
    FEE = globals()["FEE"] if fee is None else fee
    MIN_ORDER = globals()["MIN_ORDER"] if min_order is None else min_order
    dates = W.loc[(lab.start if start is None else start):].index
    qty = pd.Series(0.0, index=close.columns)
    last_px = pd.Series(np.nan, index=close.columns)
    cash = CAPITAL0 if capital is None else capital
    trades, daily, held_rows = [], [], []
    open_pos = {}   # moneda -> dict de la operación abierta
    closed = []
    for d in dates:
        px = close.loc[d]
        if cash_ret is not None:
            cash *= 1 + float(cash_ret.get(d, 0.0) or 0.0)
        # monedas retiradas: vender al último precio conocido
        for s in qty.index[(qty > 0) & px.isna()]:
            p = last_px[s]; val = qty[s] * p; fee = val * FEE
            cash += val - fee
            trades.append({"fecha": d.date(), "moneda": s.split("#")[0], "lado": "VENTA (retirada del mercado)",
                           "cantidad": qty[s], "precio": p, "importe_usd": val, "comision_usd": fee})
            op = open_pos.pop(s, None)
            if op:
                op["salida"] = d.date(); op["vendido"] += val - fee; op["comisiones"] += fee
                closed.append(op)
            qty[s] = 0.0
        last_px = px.combine_first(last_px)
        value = (qty * px.fillna(0)).sum()
        equity = cash + value
        target = W.loc[d].fillna(0.0)
        tgt_val = target * equity
        cur_val = qty * px.fillna(0)
        diff = (tgt_val - cur_val).where(px.notna(), 0.0)
        # ventas primero
        for side in ("VENTA", "COMPRA"):
            sel = diff[diff < -MIN_ORDER] if side == "VENTA" else diff[diff > MIN_ORDER]
            for s, dv in sel.items():
                p = px[s]
                if side == "VENTA":
                    # objetivo 0 → vender todo (sin restos)
                    q = qty[s] if target[s] <= 0 else min(-dv / p, qty[s])
                    val = q * p; fee = val * FEE
                    cash += val - fee; qty[s] -= q
                    if qty[s] * p < 1e-6:
                        qty[s] = 0.0
                else:
                    val = min(dv, cash / (1 + FEE))
                    if val < MIN_ORDER:
                        continue
                    q = val / p; fee = val * FEE
                    cash -= val + fee; qty[s] += q
                trades.append({"fecha": d.date(), "moneda": s.split("#")[0], "lado": side, "cantidad": q, "precio": p,
                               "importe_usd": val, "comision_usd": fee})
                op = open_pos.get(s)
                if side == "COMPRA":
                    if op is None:
                        op = open_pos[s] = {"moneda": s.split("#")[0], "entrada": d.date(), "salida": None,
                                            "comprado": 0.0, "vendido": 0.0, "comisiones": 0.0, "n_ordenes": 0}
                    op["comprado"] += val + fee
                else:
                    op["vendido"] += val - fee
                op["comisiones"] += fee; op["n_ordenes"] += 1
                if qty[s] == 0.0 and s in open_pos:
                    op["salida"] = d.date(); closed.append(open_pos.pop(s))
        value = (qty * px.fillna(0)).sum()
        equity = cash + value
        daily.append({"fecha": d.date(), "capital_usd": equity, "efectivo_usd": cash, "invertido_usd": value,
                      "exposicion": value / equity if equity > 0 else 0, "n_monedas": int((qty > 0).sum()),
                      "btc_precio": px.get("BTCUSDT", np.nan)})
        held = (qty * px.fillna(0))
        held = held[held > 1]
        held_rows.append({"fecha": d.date(), "cartera": ", ".join(f"{k.split('#')[0].replace('USDT','')} {v/equity:.0%}"
                                                                 for k, v in held.sort_values(ascending=False).items()) or "100% USDT"})
    # operaciones abiertas al final: valorar a mercado
    px = close.loc[dates[-1]]
    for s, op in open_pos.items():
        op["salida"] = "abierta"; op["vendido"] += qty[s] * px[s]
        closed.append(op)
    return pd.DataFrame(trades), pd.DataFrame(daily), pd.DataFrame(closed), pd.DataFrame(held_rows)


def build():
    lab = Lab()
    W = ensemble_weights(lab)
    trades, daily, closed, held = simulate(lab, W)
    daily = daily.set_index("fecha")
    eq = daily["capital_usd"]
    r = eq.pct_change().fillna(eq.iloc[0] / CAPITAL0 - 1)
    btc = lab.c["BTCUSDT"].loc[lab.start:]
    btc_eq = CAPITAL0 * btc / btc.iloc[0]
    daily["btc_mantener_usd"] = btc_eq.values
    daily["caida_desde_max"] = eq / eq.cummax() - 1
    closed["resultado_usd"] = closed["vendido"] - closed["comprado"]
    closed["resultado_pct"] = closed["resultado_usd"] / closed["comprado"]
    closed["dias"] = [(pd.Timestamp(s if s != "abierta" else daily.index[-1]) - pd.Timestamp(e)).days
                      for e, s in zip(closed["entrada"], closed["salida"])]
    closed = closed.sort_values("entrada")[["moneda", "entrada", "salida", "dias", "n_ordenes", "comprado", "vendido",
                                            "comisiones", "resultado_usd", "resultado_pct"]]
    yrs = len(eq) / 365
    done = closed[closed["salida"] != "abierta"]
    m = E.metrics(pd.Series(r.values, index=pd.to_datetime(daily.index)))
    summary = [
        ("Estrategia", "Momentum entre criptos con filtro de régimen BTC (ensemble de 24 reglas)"),
        ("Periodo", f"{daily.index[0]} → {daily.index[-1]}"),
        ("Capital inicial (USD)", CAPITAL0),
        ("Capital final (USD)", round(eq.iloc[-1], 2)),
        ("Multiplicador", round(eq.iloc[-1] / CAPITAL0, 1)),
        ("Rentabilidad anual compuesta (CAGR)", f"{(eq.iloc[-1]/CAPITAL0)**(1/yrs)-1:.1%}"),
        ("Sharpe anualizado", round(m["sharpe"], 2)),
        ("Volatilidad anual", f"{m['vol']:.0%}"),
        ("Caída máxima", f"{daily['caida_desde_max'].min():.1%}"),
        ("BTC comprar y mantener: capital final (USD)", round(btc_eq.iloc[-1], 2)),
        ("Órdenes ejecutadas", len(trades)),
        ("Comisiones + deslizamiento totales (USD)", round(trades["comision_usd"].sum(), 2)),
        ("Operaciones cerradas (entrada→salida por moneda)", len(done)),
        ("Operaciones ganadoras", f"{(done['resultado_usd'] > 0).mean():.0%}"),
        ("Ganancia media de las ganadoras", f"{done.loc[done.resultado_usd > 0, 'resultado_pct'].mean():.1%}"),
        ("Pérdida media de las perdedoras", f"{done.loc[done.resultado_usd <= 0, 'resultado_pct'].mean():.1%}"),
        ("Mejor operación", f"{done.loc[done.resultado_usd.idxmax(), 'moneda']} {done.resultado_pct.max():.0%} (+{done.resultado_usd.max():,.0f} $)"),
        ("Peor operación", f"{done.loc[done.resultado_usd.idxmin(), 'moneda']} {done.resultado_pct.min():.0%} ({done.resultado_usd.min():,.0f} $)"),
        ("Días invertido", f"{(daily['exposicion'] > 0.01).mean():.0%}"),
        ("Costes supuestos", "0,15% por orden (comisión 0,10% + deslizamiento 0,05%); órdenes < 15 $ no se ejecutan"),
        ("Datos", "Velas diarias Binance spot; universo point-in-time (top 20 por volumen, incluye monedas retiradas)"),
        ("Aviso", "Backtest hipotético: 2018–2022 es el periodo de diseño; fuera de muestra = 2023 en adelante. "
                  "Sin impuestos. Con capitales > 1 M$ la liquidez limitaría estos resultados. No es asesoramiento financiero."),
    ]
    yearly = pd.DataFrame({"capital_fin_usd": eq.groupby(pd.to_datetime(eq.index).year).last()})
    start_caps = [CAPITAL0] + list(yearly["capital_fin_usd"].iloc[:-1])
    yearly["capital_inicio_usd"] = start_caps
    yearly["rentabilidad"] = yearly["capital_fin_usd"] / yearly["capital_inicio_usd"] - 1
    bt = pd.Series(btc_eq.values, index=pd.to_datetime(daily.index))
    bty = bt.groupby(bt.index.year).last(); bs = [CAPITAL0] + list(bty.iloc[:-1])
    yearly["btc_rentabilidad"] = bty.values / np.array(bs) - 1
    yearly["ordenes"] = trades.groupby(pd.to_datetime(trades["fecha"]).dt.year).size().reindex(yearly.index).fillna(0).astype(int)
    yearly["comisiones_usd"] = trades.groupby(pd.to_datetime(trades["fecha"]).dt.year)["comision_usd"].sum().reindex(yearly.index).fillna(0)
    yearly.index.name = "año"
    yearly = yearly[["capital_inicio_usd", "capital_fin_usd", "rentabilidad", "btc_rentabilidad", "ordenes", "comisiones_usd"]]
    daily = daily.join(held.set_index("fecha"))
    return summary, trades, closed, daily, yearly, [rule_text(p) for p in MEMBERS]


NAMES = {"fecha": "Fecha", "moneda": "Moneda", "lado": "Operación", "cantidad": "Cantidad", "precio": "Precio (USD)",
         "importe_usd": "Importe (USD)", "comision_usd": "Comisión + desliz. (USD)", "entrada": "Entrada", "salida": "Salida",
         "dias": "Días", "n_ordenes": "Nº órdenes", "comprado": "Total comprado (USD)", "vendido": "Total vendido (USD)",
         "comisiones": "Comisiones (USD)", "resultado_usd": "Resultado (USD)", "resultado_pct": "Resultado (%)",
         "capital_usd": "Capital (USD)", "efectivo_usd": "Efectivo USDT", "invertido_usd": "Invertido (USD)",
         "exposicion": "Exposición", "n_monedas": "Nº monedas", "btc_precio": "Precio BTC", "btc_mantener_usd": "BTC comprar y mantener (USD)",
         "caida_desde_max": "Caída desde máximo", "cartera": "Cartera", "año": "Año", "capital_inicio_usd": "Capital inicio (USD)",
         "capital_fin_usd": "Capital fin (USD)", "rentabilidad": "Rentabilidad", "btc_rentabilidad": "BTC rentabilidad",
         "ordenes": "Órdenes", "comisiones_usd": "Comisiones (USD)"}


def write(path=OUT, data=None, names=None, chart_title="Capital (USD, escala log): estrategia vs BTC"):
    """data: (summary, trades, closed, daily, yearly, rules); por defecto, la estrategia cripto.
    names: renombrados de columnas que sustituyen a los de NAMES (p. ej. 'Sector' en lugar de 'Moneda')."""
    NAMES = {**globals()["NAMES"], **(names or {})}
    summary, trades, closed, daily, yearly, rules = build() if data is None else data
    trades["moneda"] = trades["moneda"].str.replace("USDT", "", regex=False)
    closed["moneda"] = closed["moneda"].str.replace("USDT", "", regex=False)
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame(summary, columns=["Concepto", "Valor"]).to_excel(xw, sheet_name="Resumen", index=False)
        yearly.reset_index().to_excel(xw, sheet_name="Por año", index=False)
        closed.to_excel(xw, sheet_name="Operaciones cerradas", index=False)
        trades.to_excel(xw, sheet_name="Órdenes", index=False)
        daily.reset_index().to_excel(xw, sheet_name="Capital diario", index=False)
        pd.DataFrame({"Regla": rules}).to_excel(xw, sheet_name="Reglas", index=False)
        fmts0 = None
        fmts = {"usd": '#,##0.00', "pct": '0.0%', "qty": '0.########', "px": '#,##0.########'}
        colfmt = {"importe_usd": "usd", "comision_usd": "usd", "comprado": "usd", "vendido": "usd", "comisiones": "usd",
                  "resultado_usd": "usd", "capital_usd": "usd", "efectivo_usd": "usd", "invertido_usd": "usd",
                  "btc_mantener_usd": "usd", "capital_inicio_usd": "usd", "capital_fin_usd": "usd", "comisiones_usd": "usd",
                  "resultado_pct": "pct", "exposicion": "pct", "caida_desde_max": "pct", "rentabilidad": "pct",
                  "btc_rentabilidad": "pct", "cantidad": "qty", "precio": "px", "btc_precio": "usd"}
        colfmt = {NAMES.get(k, k): v for k, v in colfmt.items()}
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F1D1A")
                c.alignment = Alignment(wrap_text=True, vertical="center")
            for c in ws[1]:
                c.value = NAMES.get(c.value, c.value)
            # fechas como texto AAAA-MM-DD (sin hora): se ven bien en cualquier visor, también en el móvil
            for j, c in enumerate(ws[1], 1):
                if c.value in ("Fecha", "Entrada", "Salida", "Año"):
                    for cell in ws[get_column_letter(j)][1:]:
                        v = cell.value
                        if hasattr(v, "strftime"):
                            cell.value = v.strftime("%Y-%m-%d")
                        cell.alignment = Alignment(horizontal="center")
            heads = [c.value for c in ws[1]]
            for j, h in enumerate(heads, 1):
                col = get_column_letter(j)
                width = 60 if ws.title in ("Reglas",) or h in ("Valor", "Cartera") else 16
                if ws.title == "Resumen" and h == "Concepto":
                    width = 44
                ws.column_dimensions[col].width = width
                f = colfmt.get(h)
                if f:
                    for cell in ws[col][1:]:
                        cell.number_format = fmts[f]
            if ws.title in ("Resumen", "Reglas"):
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
            if ws.title == "Operaciones cerradas":
                from openpyxl.formatting.rule import CellIsRule
                rng = f"I2:I{ws.max_row}"
                ws.conditional_formatting.add(rng, CellIsRule(operator="greaterThan", formula=["0"], font=Font(color="1D6B3A")))
                ws.conditional_formatting.add(rng, CellIsRule(operator="lessThan", formula=["0"], font=Font(color="C8371E")))
            ws.auto_filter.ref = ws.dimensions
        # gráfico de capital
        from openpyxl.chart import LineChart, Reference
        ws = xw.book["Capital diario"]
        ch = LineChart(); ch.title = chart_title; ch.height = 10; ch.width = 24
        ch.y_axis.scaling.logBase = 10; ch.y_axis.title = "USD"
        heads = [c.value for c in ws[1]]
        for name in (NAMES["capital_usd"], NAMES["btc_mantener_usd"]):
            j = heads.index(name) + 1
            ch.add_data(Reference(ws, min_col=j, min_row=1, max_row=ws.max_row), titles_from_data=True)
        ch.set_categories(Reference(ws, min_col=1, min_row=2, max_row=ws.max_row))
        xw.book["Resumen"].add_chart(ch, "D2")
    return path, summary


if __name__ == "__main__":
    p, s = write()
    for k, v in s[:19]:
        print(f"{k}: {v}")
    print(p)
