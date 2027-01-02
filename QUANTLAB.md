# quantlab — búsqueda honesta de una ventaja (edge) en cripto

Investigación reproducible con datos públicos diarios de Binance spot (2017-08 → 2026-12).
Universo amplio, **con monedas que colapsaron o fueron retiradas** (LUNA, FTT, SRM, WAVES, ANC, XMR, MATIC...)
y elegido día a día (top 20 por volumen de 30 días, ≥ 90 días cotizando). Costes: 0,15% por lado.
In-sample (IS) = 2018–2022 (selección). Fuera de muestra (OOS) = 2023–2026.

```bash
pip install numpy pandas requests pytest
python -m quantlab download   # sin clave
python -m quantlab search     # ronda 1
python -m quantlab evolve     # ronda 2
python -m quantlab final      # candidato final + results/report.json + results/bot.json
python -m quantlab signals    # cartera objetivo para la próxima vela
python -m pytest tests        # comprueba que no se mira el futuro
```

## Resultado

**Edge más prometedor:** rotación por *momentum* entre criptos, solo cuando BTC está sobre su media
(ensemble sin optimizar de 24 reglas; ver `results/bot.json`).

> Cada día, entre las 20 criptos con más volumen: si `close(BTC) > sma(close(BTC), N)`, comprar las
> k con mayor retorno a n días (n ∈ {7,14,30,60}, k ∈ {3,5}, N ∈ {50,100,200}); si no, efectivo.
> Se promedian los pesos de las 24 combinaciones.

| | Sharpe IS | Sharpe OOS | CAGR total | Caída máx. |
|---|---|---|---|---|
| Estrategia | 1,59 | 0,93 | ~90% | −69% |
| Top 20 comprar-y-mantener | 0,63 | 0,35 | ~8% | −90% |
| BTC comprar-y-mantener | 0,67 | 0,82 | ~28% | −77% |

Pruebas: pasa 6 de 7 (OOS, walk-forward, comisiones x2, subuniversos, estabilidad de parámetros, alfa t=3,5).
**Falla el Deflated Sharpe** con los 805 intentos contados (0,66; pasaría con ≤ ~25 intentos independientes).

## Lo que aprendimos (y desmiente el hype)

1. **La evolución “el hijo vive si supera al padre” sobreajusta.** Subió el Sharpe IS de 1,66 a 2,02
   y *bajó* el OOS de 1,18 a ~0,7. El ensemble sin optimizar generaliza mejor.
2. **La ventaja es de colas gordas**: sin los 50 mejores días el Sharpe es ~0. Viene de montar manías
   (DOGE, SHIB, CHZ, SOL...) y salir en los mercados bajistas (2018, 2022, 2025).
3. Reversión a la media, Bollinger, RSI, día de la semana: **no sobreviven** en diario con costes.
4. 2021 domina (+2.550%). Sin esa manía el resultado sería mucho más modesto.

## Advertencias

- Esto **no es asesoramiento financiero**. El OOS 2023–2026 ya se ha mirado; la única prueba limpia es
  el futuro: operar en papel varios meses antes de arriesgar dinero.
- Caídas de −50% a −70% son normales en esta estrategia. Dimensiona en consecuencia.
- El deslizamiento real en días de pump puede superar el supuesto. Retrasar 1 día baja el Sharpe OOS a ~0,7.
- La lista de monedas candidatas se elaboró hoy: puede faltar alguna moneda muerta relevante.

## Paper trading (la única prueba limpia)

```bash
python -m quantlab paper   # ejecutar cada día después de las 00:00 UTC
```

- Empieza el **2026-12-31**, después de cerrar la investigación. Nada de lo que pase a partir de ahí
  influyó en el diseño.
- `results/paper_log.csv` solo se amplía: fecha, P&L del día, comisión, capital, exposición, BTC frente a su SMA100
  y pesos objetivo. Las filas existentes nunca se reescriben.
- `results/paper_status.json` es el monitor de degradación. Marca la estrategia como **DEGRADADA** si la caída en papel
  supera la peor del backtest (−69%) o si, tras 120 días invertida, su Sharpe queda más de 2 errores estándar
  por debajo de lo esperado (0,93).
- Criterio antes de usar dinero real: al menos 6 meses de papel con la estrategia invertida una parte relevante
  del tiempo, sin degradación. Si la señal sigue en efectivo, el reloj de la prueba no avanza.

## Ronda 3: más instrumentos

### ¿Añadir monedas a la estrategia cripto?

La versión en papel queda **congelada**. Como prueba de robustez, cambiando solo el tamaño del universo:

| Universo | Sharpe IS | Sharpe OOS | Caída máx. |
|---|---|---|---|
| Top 10 | 1,49 | 1,06 | −49% |
| Top 15 | 1,31 | 0,77 | −62% |
| Top 20 (en papel) | 1,59 | 0,93 | −69% |
| Top 30 | 1,98 | 0,89 | −72% |
| Top 40 | 2,17 | 0,92 | −74% |

La ventaja no depende de una lista concreta de monedas. Ampliar el universo sube el Sharpe in-sample pero no el
fuera de muestra, y aumenta la caída. No se cambia nada: elegir ahora el top 10 sería escoger mirando el periodo de prueba.

### Multi-activo: trend following en acciones, bonos, petróleo y divisas (FRED, 1976–2026)

```bash
python -m quantlab.macro          # descarga 12 series de FRED
python -m quantlab.macro_search   # 82 reglas + 7 pruebas
```

Nasdaq, Nikkei, bonos del Tesoro a 2/10/30 años (retorno total sintético), WTI y 6 divisas frente al USD. Cada activo
se dimensiona a 10% de volatilidad. In-sample 1976–2005, fuera de muestra 2006–2026.

**Resultado: ninguna regla sobrevive.** Todas las de tendencia fallan la prueba fuera de muestra. El Sharpe del ensemble
clásico de tendencia por década es 2,56 (1976–85), 1,82, 0,54, 0,20 y −0,18 (2016–26). Sigue funcionando como cobertura
en crisis (+7,8% en 2008, +4,6% en 2022), pero con estos 12 mercados ya no hay ventaja. La reversión a la media (RSI) en
índices tampoco pasa.

Limitaciones: índices sin dividendos, petróleo spot (sin roll), divisas sin carry y solo 12 mercados (los fondos de
futuros usan 50–100). El gas natural spot se excluyó porque no se puede operar así.

### Cripto: carry de funding (largo spot + corto perpetuo, neutral al precio)

```bash
python -m quantlab.funding   # funding cada 8h y velas de perpetuos, 72 monedas (data.binance.vision)
python -m quantlab.carry     # 47 reglas + 7 pruebas
```

El retorno incluye el funding cobrado y la variación real de la base entre spot y perpetuo, con 1,5 de capital por
unidad y 0,22% de costes por lado.

| Año | Carry BTC+ETH | Letras del Tesoro 3m |
|---|---|---|
| 2020 | 14,2% | 0,4% |
| 2021 | 25,4% | 0,0% |
| 2022 | 1,6% | 2,0% |
| 2023 | 5,4% | 5,1% |
| 2024 | 8,7% | 5,0% |
| 2025 | 3,4% | 4,1% |
| 2026 | 1,7% | 3,8% |

**Resultado: no es un edge hoy.** El Sharpe de 9–13 engaña: mide el riesgo, no la ventaja. Frente a las letras del
Tesoro, el exceso de 2023 a 2026 es de +0,28% anual, para asumir riesgo de exchange (FTX 2022). Las variantes selectivas
(entrar solo con funding alto, o las k monedas con más funding) fallan fuera de muestra y con comisiones dobles. Fue una
gran ventaja en 2020–2021, cuando el funding rendía 22–34% con tipos a 0%.

## Balance tras 934 intentos en total

| Investigación | Intentos | Sobrevive |
|---|---|---|
| Cripto, reglas por activo y rotación | 219 + 585 de evolución | Momentum entre criptos con filtro BTC (6/7) |
| Multi-activo (FRED, 1976–2026) | 82 | Nada |
| Carry de funding | 47 | Nada (≈ letras del Tesoro) |

El único candidato sigue siendo el que está en papel. Mejora práctica sin coste de investigación: el efectivo de la
estrategia (≈ 46% del tiempo) puede estar en letras o en un fondo monetario en lugar de parado.

### Oro (PAXG/USDT en Binance, 2020-08 → 2026)

```bash
python -m quantlab.gold   # 36 reglas sobre el oro + 2 combinaciones con la estrategia cripto
```

PAXG es un token respaldado por oro físico (1 PAXG = 1 onza troy). Solo hay ~6 años de historia (in-sample 2020–2022,
fuera de muestra 2023–2026), por lo que cualquier conclusión es débil. Costes: 0,20% por lado (poca liquidez al principio).

**Reglas sobre el oro: ninguna sobrevive.** Comprar y mantener PAXG dio un Sharpe de 0,91 fuera de muestra
(el oro subió de ~1.800$ a 4.337$ en 2025 y cayó a 3.560$ en 2026). Las reglas de tendencia quedan cerca, pero ninguna
aporta alfa frente a mantener y el DSR es ~0. La reversión a la media (RSI, Bollinger) falla fuera de muestra.

**Oro en lugar del efectivo de la estrategia cripto (declarado antes de mirar):**

| Variante (2021-03 → 2026) | Sharpe | Sharpe OOS | CAGR OOS | Caída máx. | 2022 | 2025 |
|---|---|---|---|---|---|---|
| Cripto sola (efectivo al 0%) | 1,15 | 0,93 | 49% | −69% | −34% | −25% |
| A: efectivo siempre en oro | 1,16 | 1,00 | 57% | −67% | −38% | −4% |
| B: efectivo en oro si oro > SMA200 | 1,17 | 1,04 | 62% | −67% | −43% | −4% |

La mejora es pequeña y se debe casi por completo a la subida del oro en 2024–2025. En 2022 empeora. La correlación diaria
entre la estrategia cripto y el oro es 0,07, así que diversifica, pero 6 años no bastan para distinguir una ventaja de una
buena racha del oro. **Conclusión:** no se adopta. Para el efectivo, las letras del Tesoro o un fondo monetario dan una
rentabilidad positiva sin añadir riesgo. Intentos acumulados: 972.

## Ronda 4: momentum sectorial en EE. UU. (1926–2026) — segunda superviviente

```bash
python -m quantlab.french          # 48 y 12 sectores + factores (biblioteca de Kenneth French, Dartmouth)
python -m quantlab.sectors         # 156 reglas + 7 pruebas
python -m quantlab.sectors_final   # ensemble declarado de antemano + tortura + versión de 12 sectores
```

Diseño fijado antes de mirar: in-sample 1946–1999, fuera de muestra 2000–2026 (operable con ETFs sectoriales; 1927–45
se excluyó del diseño por sectores con muy pocas empresas). El efectivo cobra el tipo sin riesgo y los Sharpe se miden
en exceso sobre él. Costes 0,05% por lado. Sin sesgo de supervivencia: las carteras de French incluyen todas las
acciones de CRSP, también las que desaparecieron.

**Regla (ensemble de 16 miembros, sin optimizar):** cada semana, si el mercado de EE. UU. está sobre su SMA de 100 o 200
días, comprar los k sectores con mayor retorno a 6 o 12 meses (saltando o no el último mes), k ∈ {5,10} de 48
(o {2,3} de 12); si no, efectivo.

**Pasa las 7 pruebas, incluido el Deflated Sharpe (0,999 con 1.130 intentos acumulados).**

| | Sharpe IS | Sharpe OOS (2000–26) | CAGR OOS | Caída máx. OOS |
|---|---|---|---|---|
| Estrategia, 48 sectores | 0,96 | 0,64 | 10,9% | −24% |
| Estrategia, 12 sectores | 0,91 | 0,66 | 10,3% | −21% |
| Mercado EE. UU. | 0,63 | 0,41 | 8,5% | −55% |

- Alfa 8,9% anual (t = 5,7), beta 0,50; fuera de muestra, alfa 9,0% (t = 2,5).
- Sharpe positivo y mejor o similar al mercado en **todas las décadas** desde 1930; también en 1927–45 (0,82 frente a 0,32).
- Protege en las crisis: 1929–31 (+20%, −4%, +7% frente a −15%, −29%, −44%), 1974 (+3% frente a −28%),
  2008 (+5,5% frente a −36,5%), 2022 (−5,5% frente a −20%).
- No depende de pocos días (sin los 100 mejores: 0,54), no es sensible a retrasar la ejecución y aguanta comisiones ×4 (0,51).
- Publicada en la literatura académica en 1999 (momentum de industrias): el periodo fuera de muestra coincide con el
  posterior a su publicación, y la ventaja sigue ahí.
- Pega: en mercados alcistas fuertes gana menos que el mercado (4 de los últimos 11 años). Su ventaja es ganar algo más
  con menos de la mitad de la caída.
- La regla exacta de la estrategia cripto trasladada a sectores (lookbacks de 7–60 días) **falla**: en acciones el
  momentum es de 6–12 meses; a corto plazo domina la reversión.

**Pendiente para operarla:** validarla con precios reales de ETFs sectoriales (desde aquí Yahoo y Stooq no dejan
descargar datos automáticamente) y paper trading semanal.

### ETFs sectoriales: validación y paper trading semanal (`quantlab/etf.py`)

Se ejecuta **en tu ordenador** (desde el servidor de Claude, Yahoo bloquea las descargas automáticas):

```bash
pip install numpy pandas requests yfinance
python -m quantlab.etf validate   # backtest con precios reales de los 11 ETFs Select Sector SPDR (1999 → hoy)
python -m quantlab.etf signal     # cartera objetivo actual
python -m quantlab.etf paper      # cada fin de semana: registra la semana cerrada y fija la nueva cartera
```

- Universo: XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY, XLRE (desde 2015), XLC (desde 2018). Régimen: SPY.
  Efectivo: BIL (letras del Tesoro) o, antes de 2007, letras a 3 meses de FRED.
- Misma regla que la investigada con 12 sectores: ensemble de 16 miembros, rebalanceo al cierre del último día hábil
  de la semana. Precios ajustados por dividendos. Costes 0,05% por lado.
- El periodo 1999–2026 de los ETFs es **posterior al diseño** (1946–1999): `validate` es una prueba independiente con
  el instrumento real. Referencia: Sharpe en exceso ≈ 0,6.
- **Sensibilidad al día de rebalanceo** (12 sectores de French, 2000–2026): Sharpe fuera de muestra entre 0,52 (lunes)
  y 0,67 (martes), mediana ~0,60; viernes 0,57. El 0,66 citado antes era el día más favorable: la expectativa realista
  es ~0,6 frente a 0,41 del mercado.
- `results/etf_paper_log.csv` solo se amplía. El monitor marca DEGRADADA si la caída en papel supera −35%
  (la peor del backtest ronda −21% a −25%).
- Si `yfinance` falla: descarga los históricos desde la web de Yahoo Finance y usa `--csv-dir carpeta`
  (un `TICKER.csv` con columnas `Date` y `Adj Close` por ETF).

Programarlo en tu ordenador (sábados 10:00; Linux/Mac con cron, en Windows con el Programador de tareas):

```
0 10 * * 6  cd /ruta/Mundial2026 && python -m quantlab.etf paper >> etf_paper.out 2>&1
```

**Criterio para dinero real** (análogo al de cripto, pero más exigente en caídas): ≥ 6 meses de papel, caída < −20%,
monitor ACTIVA y comportamiento coherente con las reglas. Desde Colombia: bróker internacional (p. ej. Interactive
Brokers) y valorar las versiones UCITS de los ETFs sectoriales por fiscalidad; consúltalo con un asesor.

## Ronda 6: ¿ganarle al mercado con sectores? (`python -m quantlab.sectors_beat`)

5 variantes declaradas de antemano (intentos totales: 1.135). OOS 2000–2026, rentabilidad anual / Sharpe / caída máxima:

| | Anual | Sharpe | Caída | Últimos 10 años (anual) |
|---|---|---|---|---|
| Mercado EE. UU. | 8,5% | 0,42 | −55% | 15,4% |
| Base (actual, la que se opera) | 9,0% | 0,57 | −25% | 13,3% |
| V1 siempre invertida | 11,2% | 0,55 | −47% | 18,5% |
| V2 mercado en vez de efectivo | 10,3% | 0,48 | −52% | 16,7% |
| V5 base apalancada 1,4x | 11,1% | 0,56 | −37% | 16,8% |

Todas ganan algo al mercado en rentabilidad (+2–2,5%/año), pero ninguna de forma significativa (t del exceso < 2):
ganar más exige asumir más riesgo, y la protección en crisis desaparece (V1/V2 caen casi como el mercado).
La base sigue siendo la mejor relación rentabilidad/riesgo. No se cambia la estrategia en paper trading.

## Capacidad: ¿cuánto capital admite la estrategia cripto? (`python -m quantlab.capacity`)

Simulación desde 2023-01-01 (fuera de muestra), reinvirtiendo, con comisión 0,15% + impacto de mercado
(modelo de raíz cuadrada: σ_diaria · √(orden / volumen diario)) y topes de liquidez de 2% (`quantlab/liquidity.py`):
cada posición ≤ 2% del volumen diario medio de la moneda y cada orden ≤ 2% de ese volumen por día.

| Capital inicial | Top 20 (congelada): anual / Sharpe / caída | Top 10: anual / Sharpe / caída |
|---|---|---|
| 10.000 $ | 46% / 0,90 / −70% | 55% / 1,04 / −49% |
| 1.000.000 $ | 27% / 0,68 / −73% | 42% / 0,89 / −52% |
| 5.000.000 $ | 6% / 0,41 / −74% | 25% / 0,67 / −53% |
| 20.000.000 $ | −10% / 0,09 / −69% | 11% / 0,46 / −53% |

- Hasta ~100.000 $ los topes no se activan: la estrategia es idéntica.
- El top 20 se degrada rápido a partir de ~1 M$ (monedas pequeñas); el top 10 aguanta bastante más (~5 M$).
- Aviso: que el top 10 rinda mejor que el top 20 también con 10.000 $ se ve en 2023–2026, datos ya mirados.
  No se cambia la estrategia en paper trading (top 20); el top 10 queda como plan de escalado, a validar en papel.
- `python -m quantlab.live --top-n 10` usa la versión top 10; los topes de liquidez se aplican siempre
  (`--max-adv-frac`, `--max-participation`).

## Ronda 7: momentum entre países (`python -m quantlab.countries`)

22 bolsas desarrolladas (Kenneth French, mensual en USD, 1975–2025), ensemble fijo de 16 reglas con filtro de mercado
mundial, coste 0,10%. **Pasa 6/7** (falla Deflated Sharpe: 0,77 con N = 1.256).

| | IS 1975–1999 | OOS 2000–2025 | Últimos 10 años | Caída OOS |
|---|---|---|---|---|
| Candidata | 20,0% / Sharpe 0,78 | 8,0% / 0,58 | 8,7% / 0,69 | −22% |
| Mundo a pesos iguales | 16,9% / 0,67 | 7,2% / 0,38 | 9,6% / 0,53 | −60% |
| EE. UU. | 17,4% / 0,70 | 8,3% / 0,47 | 14,9% / 0,82 | −50% |

Alfa frente al mundo +3,8%/año fuera de muestra (t = 3,2), beta 0,57; 100% de las 120 reglas de la rejilla con Sharpe
OOS > 0. Como la de sectores: gana por proteger en crisis (2000–2009: +11,9%/año frente a −0,4% de EE. UU.) y queda
atrás en mercados alcistas liderados por EE. UU. (2010–2019). Correlación mensual con sectores 0,52–0,59, con cripto 0,33.
Se operaría con ETFs de país (EWJ, EWG, EWU…). Candidata para paper trading, no para dinero real todavía.

## Ronda 8: opciones — venta de puts (`python -m quantlab.options`)

Índice PUT de CBOE (vender puts at-the-money del S&P 500 cada mes, cubiertos con letras) y VIX; −1%/año de fricción.
Datos diarios solo desde 2007 → sin periodo de diseño; 3 reglas fijadas de antemano, juzgadas en 2008–2026 (N = 1.259):

| 2008–2026 | Anual | Sharpe | Caída | Alfa vs mercado |
|---|---|---|---|---|
| Mercado EE. UU. | 11,3% | 0,56 | −51% | — |
| O1 PUT siempre | 6,1% | 0,39 | −38% | −1,6%/año (t −1,1) |
| O2 PUT con filtro de tendencia | 5,2% | 0,54 | −18% | +1,8%/año (t 1,3) |
| O3 PUT si VIX alto | 1,6% | 0,08 | −36% | −5,0%/año (t −2,8) |

La prima de volatilidad existe (el VIX superó a la volatilidad posterior el 81% de los días), pero tras costes la venta
de puts no mejora al mercado en 2008–2026: cobra primas pequeñas y devuelve mucho en los desplomes (2008: −27%;
2020: +1% frente a +24% del mercado). Ninguna regla sobrevive.

## Ronda 9: momentum de estilos / factores long-only (`python -m quantlab.styles`)

8 estilos value-weighted de Kenneth French (pequeñas, grandes, value, growth, rentables, inversión conservadora,
momentum, mercado), diarios 1963–2026, ensemble fijo de 16 reglas con filtro de mercado, rebalanceo semanal, coste 0,05%.
**Pasa 7/7** (Deflated Sharpe 0,967 con N = 1.320).

| | IS 1963–1999 | OOS 2000–2026 | 2010–2019 | Últimos 10 años | Caída OOS |
|---|---|---|---|---|---|
| Candidata | 16,9% / 1,04 | 8,4% / 0,56 | 7,3% / 0,60 | 10,7% / 0,66 | −27% |
| Mercado con el mismo filtro (solo timing) | 12,6% / 0,66 | 6,8% / 0,47 | 7,0% / 0,63 | 11,8% / 0,79 | −33% |
| Mercado | 12,6% / 0,50 | 8,5% / 0,41 | 13,6% / 0,88 | 15,4% / 0,73 | −55% |

Pero: el valor de la rotación frente a "mercado con filtro" está concentrado en 2000–2009 (alfa OOS +1,4%/año, t = 2,0);
desde 2010 no aporta nada sobre el simple timing. Correlación diaria con la estrategia de sectores 0,88 y la mezcla 50/50
no mejora a sectores sola (Sharpe 0,73 en los últimos 10 años en ambos casos). Conclusión: es otra confirmación del
momentum en bolsa de EE. UU., pero redundante con la de sectores; no se añade como estrategia separada.

## Ronda 10: oro con historia larga (`python -m quantlab.gold_long`)

Oro mensual 1975–2026 (promedios mensuales → todas las señales esperan un mes extra para evitar el falso momentum del
efecto Working). Candidata C1 = ensemble de tendencia (TSMOM 3/6/9/12 meses + precio > media de 6/10/12 meses), efectivo
en letras, coste 0,10%. **C1 pasa 5/7**: falla walk-forward (2012–2019: −1,8%/año, el oro −1,3%) y Deflated Sharpe (0,92).
Añadir tipos de interés reales (C2) no mejora.

| | IS 1975–1999 | OOS 2000–2026 | Caída OOS | 1980–2001 (mercado bajista del oro) |
|---|---|---|---|---|
| C1 tendencia | 8,7% / Sharpe 0,19 | 8,8% / 0,67 | −28% | 10.000 $ → 18.631 $ |
| Oro comprar y mantener | 1,7% / −0,17 | 10,2% / 0,66 | −39% | 10.000 $ → 3.896 $ |

Lectura: no gana al oro en sus mercados alcistas, pero evita sus mercados bajistas largos (1980–2001, 2011–2015) con la
mitad de caída. Es una regla de gestión de riesgo con el mismo Sharpe que el oro fuera de muestra, no una fuente de
rentabilidad extra. Mejora también el Sharpe de la plata y el platino. Operable con PAXG en Binance, decisión mensual.

## Ronda 11: más estrategias para el oro (`python -m quantlab.gold_more`)

13 reglas declaradas de antemano (N = 1.352). Ninguna pasa el Deflated Sharpe (máx. 0,86).

| Regla | IS 1975–99 Sharpe | OOS 2000–26 anual / Sharpe / caída | Veredicto |
|---|---|---|---|
| Oro comprar y mantener | −0,17 | 10,2% / 0,66 / −39% | referencia |
| C1 tendencia (ronda 10) | 0,19 | 8,8% / 0,67 / −28% | la mejor regla de riesgo |
| F C1 a volatilidad 10% | 0,12 | 9,9% / 0,73 / −35% | mejora leve de C1, no significativa |
| A ratio oro/plata (mejor variante) | −0,13 | 12,0% / 0,75 / −36% | sin respaldo en el diseño (IS negativo) |
| E estacionalidad (ene, jul–oct) | 0,23 | 6,4% / 0,54 / −14% | estable en todos los periodos, pero débil |
| B oro como refugio (en vez de letras) | 0,35 | 9,6% / 0,65 / −24% | no mejora de forma consistente a las letras |
| C dólar, D inflación, G combinada | ≤0,17 | 4–6% / 0,25–0,51 | fallan |

Las creencias populares (el oro sube cuando cae el dólar o sube la inflación) no sirven como señales de timing.

## Ronda 12: oro (III) — metales, crédito, momentum dual, valoración (`python -m quantlab.gold_more2`)

10 reglas declaradas de antemano (N = 1.362) + 1 combinación de cartera (N = 1.363). Ninguna regla pasa el Deflated Sharpe.
- Rotación entre oro, plata y platino por momentum: falla (Sharpe OOS 0,18–0,30, caídas de −53% a −75%).
- Estrés de crédito y valoración real del oro: fallan como señales.
- Momentum dual acciones/oro (6 meses): OOS 10,6% / Sharpe 0,70 / caída −19%, alfa vs oro t = 2,1, estable por periodos,
  pero la versión de 12 meses es mucho peor (0,43) → sensible al parámetro; DSR 0,75.

**Hallazgo principal — el oro funciona mejor como pieza de cartera que como señal:**

| | 1975–1999 Sharpe / caída | 2000–2026 anual / Sharpe / caída | Últimos 10 años Sharpe / caída |
|---|---|---|---|
| Sectores (estrategia) | 0,74 / −17% | 9,0% / 0,59 / −21% | 0,71 / −16% |
| Oro con tendencia (C1) | 0,19 / −24% | 8,9% / 0,68 / −28% | 0,75 / −17% |
| **50% sectores + 50% oro con tendencia** | **0,63 / −15%** | **9,3% / 0,85 / −10%** | **0,95 / −9%** |
| 50% sectores + 50% oro mantenido | 0,30 / −31% | 10,2% / 0,87 / −12% | 1,04 / −9% |
| 50% acciones + 50% oro | 0,31 / −34% | 10,1% / 0,82 / −26% | 1,11 / −17% |

Correlación mensual sectores / oro con tendencia: 0,09. Mantener el oro sin filtro fue mejor desde 2000 (mercado alcista
del oro), pero desastroso en 1975–1999; la versión con tendencia es la única que funciona en las dos épocas,
con una caída máxima de −15% en 50 años.

## Ronda 13: estrategias que no son momentum (`python -m quantlab.nonmom`)

13 reglas declaradas de antemano (N = 1.376). **Ninguna pasa el Deflated Sharpe** (máximo 0,37). OOS 2000–2026 (cripto 2023–):

| Regla | IS Sharpe | OOS anual / Sharpe / caída | Alfa OOS vs benchmark | Veredicto |
|---|---|---|---|---|
| Mercado EE. UU. (referencia) | — | 8,5% / 0,47 / −50% | — | |
| 5 Baja varianza | 0,51 | 10,0% / 0,69 / −36% | +3,7%/año (t 2,7) | la mejor; real pero modesta |
| 7 Calidad (rentables) | 0,51 | 10,2% / 0,61 / −41% | +2,1% (t 3,1) | real pero modesta |
| 9 Dividendo alto | 0,46 | 10,6% / 0,61 / −56% | +3,9% (t 2,0) | caídas grandes |
| 6 Baja beta | 0,50 | 8,4% / 0,58 / −43% | +2,7% (t 1,7) | no significativa |
| 3–4 Volatilidad gestionada | 0,49–0,51 | 8,2–8,9% / 0,56 / −36% | +1,4–1,7% (t <2) | no significativa |
| 8 Value (B/M alto) | 0,48 | 10,8% / 0,52 / −61% | +2,3% (t 1,2) | no significativa |
| 12 Value entre países | 0,91 | 8,0% / 0,43 / −57% | +1,1% (t 1,0) | se desvaneció |
| 1 Halloween | 0,49 | 6,4% / 0,43 / −30% | +1,1% (t 0,7) | se desvaneció |
| 2 Cambio de mes | 0,86 | 3,3% / 0,21 / −18% | +0,1% | desapareció tras publicarse (1988) |
| 10 Curva de tipos | 0,55 | 7,8% / 0,45 / −50% | +0,2% | falla |
| 11 CAPE | 0,26 | 0,1% / −0,10 / −39% | −3,4% | falla |
| 13 Pares BTC/ETH | ≈0 | 4,0% / 0,35 / −77% | −13,3% | falla |

Los factores defensivos (baja varianza, calidad) dejan alfa real pero pequeño; con 1.376 intentos no alcanzan el umbral.
Las anomalías de calendario y las señales de valoración se han debilitado o desaparecido desde que se publicaron.

## Ronda 14: más no-momentum — anomalías cripto, funding, hora del día, reversión a largo plazo (`python -m quantlab.round14`)

10 reglas declaradas de antemano (N = 1.386). **Ninguna pasa el Deflated Sharpe** (máximo 0,79).

| Regla | IS anual / Sharpe | OOS anual / Sharpe / caída | Benchmark OOS Sharpe | Veredicto |
|---|---|---|---|---|
| C1 Cripto baja volatilidad | 22,8% / 0,68 | 15,6% / 0,54 / −64% | 0,49 | sin ventaja significativa |
| C2 Cripto cerca del máximo anual | −0,6% / 0,46 | 36,7% / 0,82 / −63% | 0,49 | inconsistente (pierde en IS y en 2025–26) |
| C3 Cripto atención (volumen) | 1,1% / 0,53 | −3,3% / 0,35 / −85% | 0,49 | falla |
| C4 Funding BTC contrarian | 23,6% / 0,67 | 4,3% / 0,29 / −40% | 0,87 (BTC) | falla |
| C5 Funding transversal bajo | 7,6% / 0,61 | −19,1% / 0,02 / −86% | 0,53 | falla |
| C6 BTC hora del día | −48,8% | −80,9% | 0,83 | los costes lo destruyen |
| Países perdedores 36/60 meses | 0,80 / 0,76 | 5,2–7,0% / 0,27–0,38 | 0,38 | falla |
| Industrias perdedoras 36/60 meses | 0,43 / 0,60 | 10,7–11,1% / 0,52–0,54 / −55% | 0,47 | alfa +3%/año, t < 1,5 |

## Ronda 15: machine learning sin reglas humanas (`python -m quantlab.ml`)

Gradient boosting con ~30 variables por moneda-día (rangos transversales) + variables de mercado; objetivo: rango de la
rentabilidad a 7 días. Entrenamiento 2018–2021, validación 2022, prueba 2023–2026 con reentrenamiento anual (N = 1.390).

- **El modelo predice de verdad**: correlación de rangos (IC) 0,105 fuera de muestra, estable cada año (0,09–0,11).
- **Pero casi no se puede monetizar long-only**: quintil mejor +0,53%/semana frente a +0,20% del peor (diferencia 0,33%).

| 2023–2026 | Anual | Sharpe | Caída |
|---|---|---|---|
| ML pura (top 5) | 4,2% | 0,36 | −70% |
| ML + filtro BTC | 21,0% | 0,66 | −45% |
| Momentum congelada | 49,2% | 0,93 | −69% |
| Top 20 pesos iguales | 10,5% | 0,49 | −76% |

Qué aprendió: sus variables clave son volatilidad de 90 días, rango alto-bajo, tamaño (volumen) y distancia a mínimos.
Prefiere monedas grandes y estables (percentil de volatilidad 0,29) y evita las pequeñas y volátiles (0,75): redescubrió
el efecto "lotería" / baja volatilidad (Bali, Cakici y Whitelaw, 2011). Las monedas volátiles pierden la mayoría de las
semanas (por eso el IC es alto) pero de vez en cuando explotan (por eso su media no es peor): justo las explosiones que
captura la estrategia de momentum. No se adopta; posible uso futuro como filtro o en cortos, a validar aparte.

## Ronda 16: datos on-chain de Bitcoin (`python -m quantlab.onchain`)

Coin Metrics Community (MVRV, direcciones activas, transacciones, hashrate, flujos y oferta en exchanges, emisión) e
índice de miedo y codicia. 10 reglas BTC/efectivo declaradas de antemano (N = 1.400); señales con 2 días de margen.
**Ninguna supera al simple filtro de tendencia ni pasa el Deflated Sharpe** (máximo 0,67).

| 2020–2026 (OOS) | Anual | Sharpe | Caída | Exposición |
|---|---|---|---|---|
| Filtro de tendencia (referencia) | 42,2% | 1,10 | −47% | 56% |
| BTC comprar y mantener | 30,9% | 0,76 | −77% | 100% |
| O8 Puell < 3 | 34,8% | 0,81 | −77% | 99% (casi siempre invertida) |
| O3 Flujo neto a exchanges < 0 | 20,5% | 0,66 | −53% | 57% |
| O10 Combinada on-chain | 19,7% | 0,65 | −64% | 68% |
| O1 MVRV < 3 / O7 hash ribbons | 18–20% | 0,59–0,60 | −68/−77% | 73–96% |
| O4 oferta en exchanges, O5–O6 actividad | 10–14% | 0,45–0,55 | hasta −79% | 41–56% |
| O2 MVRV z-score, O9 miedo y codicia | −2/−5% | 0,17–0,20 | −71/−77% | 54–75% |

Patrón: en 2012–2019 casi todas las señales on-chain tenían Sharpe 1,1–1,6; desde 2020 se desploman. Funcionaban cuando
pocos las miraban; hoy las sigue todo el mercado (Glassnode, CryptoQuant…). Ninguna aporta alfa sobre la tendencia.

## Ronda 18: 100 reglas poco convencionales + 10 placebos (`python -m quantlab.novel100`)

50 de timing de BTC (25 variables × 2 direcciones: ratio de varianzas, entropía de permutación, autocorrelación, curtosis,
vol de vol, compresión de rango, posición del cierre, corr. precio-volumen, fin de semana, ETH/BTC, amplitud,
dispersión, correlación media, bolsa EE. UU., VIX, dólar, tipo a 10 años, halving…) y 40 de selección en el top 20
(20 variables × 2: beta, vol idiosincrática, Amihud, fuerza relativa, entropía…). Protocolo en dos etapas (N = 1.500).

- **Etapa 1 (diseño 2018–2022)**: pasa 1 de 90 (1%); se esperaban ~2 por puro azar. Placebos: 0 de 10.
- **Etapa 2 (prueba 2023–2026)**: la única superviviente (posición del cierre en la vela) fracasa: Sharpe 0,29 frente a 0,79 de BTC.
- Mediana del t de diseño: −0,62. Las mejores en la prueba (asimetría, autocorrelación) habían suspendido el diseño: es el
  patrón típico del ruido, donde lo que va bien en un periodo no va bien en el siguiente.
Conclusión: ninguna de las 90 variables nuevas contiene una ventaja detectable. Resultados en `results/novel100.csv`.

## Ronda 17: monedas pequeñas fuera del top 20 (`python -m quantlab.smallcaps`)

Universo sin sesgo de supervivencia: las 714 parejas USDT que han cotizado en Binance spot, incluidas las retiradas
(`quantlab.smallcaps_data`, archivo público). Puestos 21–100 por volumen (≥ 2 M$/día, ≥ 90 días). Coste 0,30%. N = 1.404.

| 2023–2026 | Anual | Sharpe | Caída |
|---|---|---|---|
| S1 Momentum congelada en puestos 21–100 | −86,8% | −1,67 | −100% |
| S2 Ídem en puestos 21–50 | −65,9% | −0,89 | −99% |
| S3 Reversión semanal 21–100 | −85,8% | −1,72 | −100% |
| S4 50% congelada + 50% S1 | −51,3% | −0,68 | −97% |
| Pesos iguales 21–100 | −11,5% | 0,21 | −89% |
| Estrategia congelada (top 20) | 49,2% | 0,93 | −69% |

No es un error de costes: la pérdida bruta de S1 es ~−122%/año (suma simple) y los costes añaden ~36%. En 2018–2022 el
momentum en pequeñas sí ganaba (+18%/año). Desde 2023 las subidas de las pequeñas son sobre todo "pump and dump": el
momentum compra tras la subida y se come la caída. 120 monedas operadas en la prueba fueron retiradas después y explican
la mitad de la pérdida: sin incluirlas, el resultado habría parecido mucho mejor (sesgo de supervivencia).
Conclusión: la estrategia congelada debe quedarse en el top 20; no ampliar el universo.
