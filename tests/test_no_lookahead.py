"""Si recortamos los datos en una fecha, las posiciones hasta esa fecha no deben cambiar."""
import numpy as np
import pandas as pd

from quantlab.evolve import Lab
from quantlab import final as F


def test_positions_do_not_use_future():
    full = Lab()
    w_full = F.ensemble_weights(full)
    for cut in ["2021-05-10", "2022-11-08", "2024-03-04"]:
        P = {f: df.loc[:cut] for f, df in full.P.items()}
        lab = Lab(P)
        w_cut = F.ensemble_weights(lab)
        a = w_full.loc[:cut].fillna(0)
        b = w_cut.reindex_like(a).fillna(0)
        assert np.allclose(a.values, b.values, atol=1e-9), cut


def test_return_uses_next_bar():
    idx = pd.date_range("2020-01-01", periods=4, tz="UTC")
    close = pd.DataFrame({"A": [100.0, 110.0, 121.0, 121.0]}, index=idx)
    pos = pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0]}, index=idx)
    from quantlab.engine import strat_returns
    r = strat_returns(pos, close, fee=0.0)["A"]
    # posición tomada al cierre del día 2 gana el retorno del día 3 (+10%), no el del día 2
    assert np.allclose(r.values[1:], [0.0, 0.10, 0.0])
