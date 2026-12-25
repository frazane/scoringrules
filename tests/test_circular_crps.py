import math

import numpy as np
import pytest

import scoringrules as sr

from scoringrules.backend import get_namespace

from .conftest import assert_inferred


def angular(a, b):
    return abs(math.remainder(a - b, 2 * math.pi))


def scalar_oracle(a, members, fair):
    n = len(members)
    pair = [
        angular(x, y)
        for i, x in enumerate(members)
        for j, y in enumerate(members)
        if not fair or i != j
    ]
    return math.fsum(angular(x, a) for x in members) / n - 0.5 * math.fsum(pair) / len(
        pair
    )


@pytest.mark.parametrize("estimator", ["nrg", "fair"])
def test_circular_random_and_rotation(backend, to_backend, estimator):
    rng = np.random.default_rng(2118)
    obs = rng.uniform(-20, 20, 50)
    fct = rng.uniform(-20, 20, (50, 7))
    expected = np.array(
        [scalar_oracle(o, f, estimator == "fair") for o, f in zip(obs, fct)]
    )
    r = sr.crps_circular_ensemble(to_backend(obs), to_backend(fct), estimator=estimator)
    assert_inferred(r, backend)
    np.testing.assert_allclose(np.asarray(r), expected, atol=8e-6)
    r = sr.crps_circular_ensemble(
        to_backend(obs + 0.4), to_backend(fct + 0.4), estimator=estimator
    )
    np.testing.assert_allclose(np.asarray(r), expected, atol=8e-6)
    r = sr.crps_circular_ensemble(
        to_backend(obs), to_backend(fct + 2 * math.pi), estimator=estimator
    )
    np.testing.assert_allclose(np.asarray(r), expected, atol=8e-6)


def test_deterministic_periodic_and_antipodal(backend, to_backend):
    obs = to_backend(np.array([0.0, 0.0, math.pi - 0.01, 0.0, 0.0]))
    fct = to_backend(
        np.array([[0.0], [math.pi], [-math.pi + 0.01], [2 * math.pi], [1e-6]])
    )
    r = sr.crps_circular_ensemble(obs, fct)
    np.testing.assert_allclose(
        np.asarray(r), [0.0, math.pi, 0.02, 0.0, 1e-6], atol=1e-6
    )


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_nan_inf(backend, to_backend):
    obs = to_backend(np.array([np.nan, 0.0, np.inf, 0.0]))
    fct = to_backend(np.array([[0.0, 1.0], [np.nan, 0.0], [0.0, 1.0], [np.inf, 0.0]]))
    r = sr.crps_circular_ensemble(obs, fct)
    assert np.all(np.isnan(np.asarray(r)))


def test_float16_large_ensemble(backend, to_backend):
    obs = to_backend(np.array([1.0]))
    fct = to_backend(np.array([[1.0] * 256 + [2.0] * 256]))
    xp = get_namespace(obs, fct)
    r = sr.crps_circular_ensemble(
        xp.astype(obs, xp.float16), xp.astype(fct, xp.float16)
    )
    np.testing.assert_allclose(np.asarray(r), [0.25], atol=1e-6)
