import numpy as np
import pytest
from scoringrules.visualization import reliability_diagram
from scoringrules.visualization.reliability import corp_reliability

from .conftest import OUT_DIR


@pytest.mark.parametrize("uncertainty_band", [None, "consistency", "confidence"])
def test_reliability_diagram(probability_forecasts, uncertainty_band):
    fct, obs = probability_forecasts.T

    ax = reliability_diagram(obs, fct, uncertainty_band=uncertainty_band)

    if OUT_DIR:
        fig = ax.get_figure()
        fig.savefig(OUT_DIR / f"reliability_diagram_{uncertainty_band}.png")
        fig.clf()


@pytest.mark.parametrize("dtype", [bool, np.uint8, int, float])
@pytest.mark.parametrize("obs", [[0, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 0, 0, 1, 0]])
def test_corp_reliability_pools_tied_forecasts(obs, dtype):
    """Equal forecasts get one CEP, whatever the order of their observations."""
    fct = np.array([0.2, 0.2, 0.2, 0.8, 0.8])

    _, _, cep = corp_reliability(np.array(obs, dtype=dtype), fct)

    np.testing.assert_allclose(cep, [1 / 3, 1 / 3, 1 / 3, 1 / 2, 1 / 2])
