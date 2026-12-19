import math

import numpy as np
import pytest

import scoringrules as sr


@pytest.mark.parametrize(
    ("score", "obs", "args", "expected"),
    [
        (
            sr.crps_beta,
            [-0.5, 0.0, 0.5, 1.0, 1.5],
            (2.0, 3.0),
            [11 / 14, 2 / 7, 41 / 560, 17 / 35, 69 / 70],
        ),
        (
            sr.crps_beta,
            [-5.0, -2.0, 1.0, 4.0, 7.0],
            (2.0, 3.0, -2.0, 4.0),
            [6 * value for value in [11 / 14, 2 / 7, 41 / 560, 17 / 35, 69 / 70]],
        ),
        (
            sr.crps_lognormal,
            [-1.0, 0.0, 1.0],
            (0.0, 1.0),
            [
                1 + math.exp(0.5) * math.erfc(0.5),
                math.exp(0.5) * math.erfc(0.5),
                math.exp(0.5) * (math.erfc(0.5) - math.erfc(1 / math.sqrt(2))),
            ],
        ),
        (
            sr.crps_loglogistic,
            [-1.0, 0.0, 1.0],
            (0.0, 0.5),
            [1 + math.pi / 4, math.pi / 4, 1 - math.pi / 4],
        ),
        (
            sr.crps_loglaplace,
            [-1.0, 0.0, 0.5, 1.0],
            (0.0, 0.5),
            [9 / 5, 4 / 5, 41 / 120, 2 / 15],
        ),
    ],
    ids=["beta", "beta-rescaled", "lognormal", "loglogistic", "loglaplace"],
)
def test_crps_outside_forecast_support(native, score, obs, args, expected):
    actual = native(score)(np.asarray(obs), *args)
    assert actual == pytest.approx(expected, rel=1e-6)
