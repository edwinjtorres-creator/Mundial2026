"""Pruebas del módulo de ETFs con precios sintéticos (sin red)."""
import numpy as np
import pandas as pd
import pytest

from quantlab import etf


def synthetic(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    cols = etf.SECTORS[:6] + [etf.MARKET]
    drift = np.linspace(-0.0004, 0.0008, len(cols))
    r = rng.normal(drift, 0.012, size=(n, len(cols)))
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=cols)


def test_weights_do_not_use_future():
    px = synthetic()
    full = etf.weights(px, rebalance="none")
    for cut in [400, 600, 850]:
        part = etf.weights(px.iloc[:cut], rebalance="none")
        assert np.allclose(full.iloc[:cut].values, part.values)


def test_weekly_weights_change_only_on_week_ends():
    px = synthetic()
    w = etf.weights(px)
    changes = w.index[(w.diff().abs().sum(axis=1) > 1e-12)]
    we = set(etf.week_ends(px.index))
    assert len(changes) > 0 and all(d in we for d in changes)


def test_weights_are_long_only_and_at_most_fully_invested():
    w = etf.weights(synthetic())
    assert (w.values >= -1e-12).all() and (w.sum(axis=1) <= 1 + 1e-9).all()


def test_bear_regime_is_cash():
    px = synthetic()
    px[etf.MARKET] = np.linspace(200, 50, len(px))  # mercado siempre bajista
    assert etf.weights(px).iloc[300:].sum(axis=1).max() == 0


def test_paper_is_append_only_and_matches_backtest(tmp_path, monkeypatch):
    px = synthetic()
    monkeypatch.setattr(etf, "cash_returns", lambda p: pd.Series(0.0, index=p.index))
    log, st = str(tmp_path / "log.csv"), str(tmp_path / "st.json")
    start = etf.week_ends(px.index)[-30]
    etf.paper(px.iloc[:-50], start=str(start.date()), log_path=log, status_path=st)
    first = pd.read_csv(log)
    etf.paper(px, log_path=log, status_path=st)
    etf.paper(px, log_path=log, status_path=st)          # repetir no duplica
    full = pd.read_csv(log)
    assert full["semana"].is_unique
    pd.testing.assert_frame_equal(full.iloc[:len(first)].reset_index(drop=True), first)   # filas antiguas intactas
    # capital del registro = backtest compuesto desde la primera semana
    w = etf.weights(px)
    bt = etf.backtest(px, w, pd.Series(0.0, index=px.index))
    seg = bt.loc[(bt.index > start) & (bt.index <= pd.Timestamp(full["semana"].iloc[-1]))]
    assert full["capital"].iloc[-1] == pytest.approx(float((1 + seg).prod()), rel=1e-4)
