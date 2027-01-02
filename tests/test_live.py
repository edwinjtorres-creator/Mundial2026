"""Pruebas del módulo de ejecución contra un exchange simulado (sin red ni claves)."""
import json
import os

import pandas as pd
import pytest

from quantlab import live
from quantlab.live import Limits, PaperExchange, plan, run

NOW = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)


@pytest.fixture(autouse=True)
def tmp_files(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LOG", str(tmp_path / "log.jsonl"))
    monkeypatch.setattr(live, "STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(live, "KILL", str(tmp_path / "KILL"))
    return tmp_path


def prices():
    return {"BTC/USDT": 50_000.0, "ETH/USDT": 3_000.0, "SOL/USDT": 150.0}


def test_market_symbol_maps_relisted_segments():
    assert live.market_symbol("BTCUSDT") == "BTC/USDT"
    assert live.market_symbol("LUNAUSDT#2") == "LUNA/USDT"


def test_buys_reach_target_weights_from_cash():
    ex = PaperExchange(prices(), {"USDT": 1_000.0})
    ev = run("dry", Limits(max_capital=1_000), ex=ex, target={"ETH/USDT": 0.5, "SOL/USDT": 0.25}, data_time=NOW)
    assert not ev["halts"]
    assert abs(ev["actual"]["ETH/USDT"] - 0.5) < 0.01
    assert abs(ev["actual"]["SOL/USDT"] - 0.25) < 0.01
    assert ev["max_deviation"] < 0.01


def test_empty_target_sells_everything_to_usdt():
    ex = PaperExchange(prices(), {"USDT": 0.0, "ETH": 0.2, "SOL": 2.0})
    run("dry", Limits(), ex=ex, target={}, data_time=NOW)
    assert ex.bal["ETH"] < 1e-9 and ex.bal["SOL"] < 1e-9
    assert ex.bal["USDT"] > 890


def test_sells_are_sent_before_buys():
    ex = PaperExchange(prices(), {"USDT": 0.0, "ETH": 0.3})
    run("dry", Limits(), ex=ex, target={"SOL/USDT": 0.9}, data_time=NOW)
    sides = [o["side"] for o in ex.orders]
    assert sides and sides[0] == "sell" and "buy" in sides


def test_max_capital_caps_deployment():
    ex = PaperExchange(prices(), {"USDT": 50_000.0})
    run("dry", Limits(max_capital=1_000, max_order=10_000), ex=ex, target={"BTC/USDT": 1.0}, data_time=NOW)
    assert ex.bal["BTC"] * 50_000 == pytest.approx(1_000, rel=0.01)


def test_max_order_caps_each_order_but_reaches_target():
    ex = PaperExchange(prices(), {"USDT": 5_000.0})
    run("dry", Limits(max_capital=5_000, max_order=500), ex=ex, target={"BTC/USDT": 1.0}, data_time=NOW)
    assert max(o["amount"] * 50_000 for o in ex.orders) <= 500.01
    assert ex.bal["BTC"] * 50_000 == pytest.approx(5_000, rel=0.01)


def test_small_differences_are_ignored():
    usdt, qty, px = 900.0, {"BTC/USDT": 0.002, "ETH/USDT": 0, "SOL/USDT": 0}, prices()
    orders, _ = plan({"BTC/USDT": 0.105}, usdt, qty, px, PaperExchange(px).markets, Limits(min_order=15))
    assert orders == []


def test_missing_market_is_skipped_and_reported():
    px = prices()
    orders, summary = plan({"XYZ/USDT": 0.5, "ETH/USDT": 0.5}, 1_000, {s: 0 for s in px}, px,
                           PaperExchange(px).markets, Limits())
    assert "XYZ/USDT" in summary["skipped"]
    assert [o["symbol"] for o in orders] == ["ETH/USDT"]


def test_kill_switch_blocks_orders(tmp_files):
    open(live.KILL, "w").close()
    ex = PaperExchange(prices(), {"USDT": 1_000.0})
    ev = run("dry", Limits(), ex=ex, target={"ETH/USDT": 0.5}, data_time=NOW)
    assert ev["halts"] and ex.orders == []


def test_stale_data_blocks_orders():
    ex = PaperExchange(prices(), {"USDT": 1_000.0})
    ev = run("dry", Limits(), ex=ex, target={"ETH/USDT": 0.5}, data_time=NOW - pd.Timedelta(days=3))
    assert any("datos viejos" in h for h in ev["halts"]) and ex.orders == []


def test_daily_loss_halt():
    json.dump({"dry": {"capital": 2_000.0}}, open(live.STATE, "w"))
    ex = PaperExchange(prices(), {"USDT": 1_000.0})
    ev = run("dry", Limits(max_capital=5_000), ex=ex, target={"ETH/USDT": 0.5}, data_time=NOW)
    assert any("caída" in h for h in ev["halts"]) and ex.orders == []


def test_assets_outside_strategy_universe_are_untouched():
    # BNB en la cuenta pero no en el objetivo ni en los precios consultados: no se vende
    px = prices()
    ex = PaperExchange(px, {"USDT": 1_000.0, "BNB": 3.0})
    run("dry", Limits(), ex=ex, target={"ETH/USDT": 0.5}, data_time=NOW)
    assert ex.bal["BNB"] == 3.0


def test_live_mode_requires_explicit_confirmation(monkeypatch):
    monkeypatch.delenv("QUANTLAB_LIVE", raising=False)
    with pytest.raises(SystemExit):
        run("live", Limits(), ex=PaperExchange(prices()), target={}, data_time=NOW)
    with pytest.raises(SystemExit):
        live.main(["--mode", "live"])


# ---------------------------------------------------------------- topes de liquidez
def test_liquidity_caps_inactive_for_small_accounts():
    from quantlab.live import Limits, plan
    prices = {"BTC/USDT": 50_000.0, "ETH/USDT": 3_000.0}
    markets = {s: {"active": True, "limits": {"cost": {"min": 5}}} for s in prices}
    tgt = {"BTC/USDT": 0.5, "ETH/USDT": 0.5}
    adv = {"BTC/USDT": 1e9, "ETH/USDT": 5e8}
    a, _ = plan(tgt, 1_000.0, {}, prices, markets, Limits(max_capital=1_000))
    b, sb = plan(tgt, 1_000.0, {}, prices, markets, Limits(max_capital=1_000), adv)
    assert [o["notional"] for o in a] == [o["notional"] for o in b]
    assert sb["liquidity_capped"] == {}


def test_liquidity_position_cap_redistributes():
    from quantlab.liquidity import cap_weights
    import pandas as pd
    w = pd.Series({"A": 0.5, "B": 0.5})
    adv = pd.Series({"A": 1_000_000.0, "B": 1e9})          # A solo admite 2% de 1 M$ = 20.000 $
    out = cap_weights(w, adv, equity=1_000_000, pos_frac=0.02)
    assert out["A"] == pytest.approx(0.02)
    assert out["B"] == pytest.approx(0.98)                 # el sobrante va a B, que tiene hueco
    out2 = cap_weights(w, pd.Series({"A": 1e6, "B": 1e6}), equity=1_000_000, pos_frac=0.02)
    assert out2.sum() == pytest.approx(0.04)                # sin hueco: el resto queda en efectivo


def test_liquidity_order_cap_limits_each_run():
    from quantlab.live import Limits, plan
    prices = {"SMALL/USDT": 1.0}
    markets = {"SMALL/USDT": {"active": True, "limits": {"cost": {"min": 5}}}}
    L = Limits(max_capital=1e9, max_order=1e9, max_adv_frac=1.0, max_participation=0.02)
    orders, s = plan({"SMALL/USDT": 1.0}, 1_000_000.0, {}, prices, markets, L, {"SMALL/USDT": 10_000_000.0})
    assert sum(o["notional"] for o in orders) == pytest.approx(200_000)   # 2% de 10 M$ por ejecución
