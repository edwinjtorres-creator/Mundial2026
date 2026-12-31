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
