# Operar la estrategia en Binance (Colombia)

> Antes de usar dinero real: completa los 6 meses de paper trading y cumple los criterios en **verde**
> (ver más abajo). Esto no es asesoramiento financiero.

## ¿Se puede usar Binance desde Colombia?

Sí, para **spot**, que es lo único que usa esta estrategia (solo largo, sin apalancamiento ni futuros).
Colombia no está en la lista de países prohibidos por Binance (actualizada el 5 de enero de 2026). No hay una licencia
específica para exchanges cripto en Colombia: la Superintendencia Financiera no los supervisa, así que operas en una zona
regulatoria gris y sin la protección de una entidad vigilada.

- **Impuestos:** desde el año gravable 2026, la Resolución 000240 de la DIAN obliga a los exchanges a reportar las
  operaciones de usuarios colombianos. Esta estrategia genera muchas operaciones (rotación diaria de ~20% del capital):
  guarda `results/live_log.jsonl` y consulta a un contador por las ganancias ocasionales y el patrimonio.
- **Seguridad:** entra solo por binance.com; hay dominios falsos que imitan "Binance Colombia".
- **Depósitos:** COP → USDT por P2P o PSE dentro de Binance.
- Los datos de la investigación vienen del mismo mercado (Binance spot), así que el universo coincide con el backtest.

## Paso 1: testnet (dinero falso)

1. Entra en https://testnet.binance.vision, inicia sesión con GitHub y genera una clave HMAC. Te da saldo falso.
2. En tu servidor u ordenador (desde aquí la testnet está bloqueada por ubicación):
   ```bash
   git clone <repo> && cd Mundial2026 && git checkout claude/ai-trading-strategy-agents-79texk
   pip install numpy pandas requests ccxt
   export BINANCE_TESTNET_KEY=...   BINANCE_TESTNET_SECRET=...
   python -m quantlab.live                   # simulación local, no envía nada
   python -m quantlab.live --mode testnet    # órdenes a la testnet
   ```
3. Prográmalo a diario después del cierre UTC (00:05 UTC = 19:05 en Colombia):
   ```
   5 0 * * *  cd /ruta/Mundial2026 && python -m quantlab.live --mode testnet >> live.out 2>&1
   ```
   La testnet tiene menos monedas que Binance real: las que falten se quedan en USDT y aparecen como
   "sin mercado" en el aviso. Sirve para probar la mecánica, no el rendimiento.

## Paso 2: dinero real (solo tras el paper trading en verde)

1. En Binance: API Management → clave nueva con **solo "Enable Spot & Margin Trading"**. **Nunca** actives retiros.
   Restringe la clave a la IP de tu servidor.
2. ```bash
   export BINANCE_KEY=...  BINANCE_SECRET=...  QUANTLAB_LIVE=SI
   python -m quantlab.live --mode live --confirm-live --max-capital 300
   ```
3. Empieza con el 10–20% del capital previsto (`--max-capital`). La estrategia solo usa ese importe,
   aunque haya más USDT en la cuenta, y no toca monedas que no estén en su universo.

## Protecciones incluidas

| Protección | Por defecto |
|---|---|
| Modo simulación si no se indica otro | `dry` |
| Dinero real exige dos confirmaciones | `--confirm-live` y `QUANTLAB_LIVE=SI` |
| Capital máximo gestionado | 1.000 USDT (`--max-capital`) |
| Tope por orden (las grandes se dividen) | 500 USDT (`--max-order`) |
| Diferencias menores no se operan | 15 USDT |
| Órdenes límite IOC con deslizamiento máximo | 0,30% |
| Se detiene si el capital cae más de… desde la última ejecución | 25% |
| Se detiene si los datos tienen más de… | 30 horas |
| Se detiene si la rotación supera… | 2,1× el capital |
| Interruptor de apagado | crear un archivo `KILL` en la raíz del repo |
| Conciliación tras operar | aviso si la cartera real se desvía > 5% del objetivo |
| Avisos por Telegram (opcional) | `TELEGRAM_TOKEN` y `TELEGRAM_CHAT` |

Todo queda en `results/live_log.jsonl` (no se sube al repositorio). Pruebas: `python -m pytest tests`.

## Criterios tras 6 meses de paper trading (≥ 90 días invertida)

- **Verde → empezar con 10–20%:** retorno ≥ −10%, caída máxima menor que −40%, monitor ACTIVA y comportamiento
  coherente con las reglas.
- **Amarillo → 3–6 meses más en papel:** retorno entre −10% y −30%, o caída entre −40% y −55%.
- **Rojo → descartar:** caída peor que −55%, estado DEGRADADA o comportamiento que las reglas no explican.

Referencia histórica de cualquier ventana de 6 meses: mediana +14% a +24%, pérdidas en 1 de cada 3, caída típica −29%.
