"""Uso:
  python -m quantlab download     # descarga/actualiza velas diarias (Binance, público, sin clave)
  python -m quantlab search       # ronda 1: 219 reglas + 7 pruebas de eliminación
  python -m quantlab torture      # pruebas extra sobre el mejor de la ronda 1
  python -m quantlab evolve       # ronda 2: evolución (demuestra el sobreajuste)
  python -m quantlab final        # candidato final: pruebas, results/report.json y results/bot.json
  python -m quantlab signals      # actualiza datos y muestra la cartera objetivo para la próxima vela
  python -m quantlab paper        # paper trading diario: registra P&L y pesos en results/paper_log.csv
"""
import sys


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "download":
        from .data import BROAD, load
        for s in BROAD:
            try:
                d = load(s, "1d", refresh=True)
                print(s, len(d), d.index[-1].date())
            except Exception as e:
                print(s, "ERROR", e)
    elif cmd == "search":
        from .search import main as m; m()
    elif cmd == "torture":
        from .torture import main as m; m()
    elif cmd == "evolve":
        from .evolve import main as m; m()
    elif cmd == "final":
        from .final import main as m; m()
    elif cmd == "paper":
        from .paper import run; run()
    elif cmd == "signals":
        from .data import BROAD, load
        for s in BROAD:
            try:
                load(s, "1d", refresh=True)
            except Exception:
                pass
        from .evolve import Lab
        from .final import ensemble_weights
        lab = Lab()
        w = ensemble_weights(lab).iloc[-1]
        w = w[w > 1e-6].sort_values(ascending=False)
        btc = lab.c["BTCUSDT"]
        print(f"Datos hasta: {lab.c.index[-1].date()} | BTC={btc.iloc[-1]:.0f} "
              f"SMA50={btc.rolling(50).mean().iloc[-1]:.0f} SMA100={btc.rolling(100).mean().iloc[-1]:.0f} "
              f"SMA200={btc.rolling(200).mean().iloc[-1]:.0f}")
        if w.empty:
            print("Cartera objetivo: 100% EFECTIVO (BTC bajo sus medias: régimen bajista)")
        else:
            print("Cartera objetivo (fracción del capital):")
            for s, v in w.items():
                print(f"  {s:<12} {v:6.1%}")
            print(f"  EFECTIVO     {1 - w.sum():6.1%}")
    else:
        print(__doc__)


main()
