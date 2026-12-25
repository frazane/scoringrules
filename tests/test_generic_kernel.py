import math

import numpy as np
import pytest

import scoringrules as sr

from scoringrules.backend import get_namespace

from .conftest import assert_inferred


def gaussian(x, y, *, xp):
    return xp.exp(-0.5 * (x - y) ** 2)


def laplace(x, y, *, xp):
    return xp.exp(-xp.abs(x - y))


def oracle(obs, members, estimator, fn):
    n = len(members)
    pairs = [
        fn(x, z)
        for i, x in enumerate(members)
        for j, z in enumerate(members)
        if estimator != "fair" or i != j
    ]
    return (
        -math.fsum(fn(x, obs) for x in members) / n
        + 0.5 * math.fsum(pairs) / len(pairs)
        + 0.5 * fn(obs, obs)
    )


@pytest.mark.parametrize("estimator", ["nrg", "fair"])
@pytest.mark.parametrize("axis", [0, -1, 1])
@pytest.mark.parametrize("size", [2, 3, 8])
def test_randomized(backend, to_backend, estimator, axis, size):
    rng = np.random.default_rng(2118 + size)
    o = rng.normal(size=(4, 5))
    f = rng.normal(size=(4, 5, size))
    expected = np.array(
        [
            [
                oracle(o[i, j], f[i, j], estimator, lambda a, b: math.exp(-abs(a - b)))
                for j in range(5)
            ]
            for i in range(4)
        ]
    )
    r = sr.kernel_score_ensemble(
        to_backend(o),
        to_backend(np.moveaxis(f, -1, axis)),
        m_axis=axis,
        kernel=laplace,
        estimator=estimator,
    )
    assert_inferred(r, backend)
    np.testing.assert_allclose(np.asarray(r), expected, atol=3e-6, rtol=2e-5)


@pytest.mark.parametrize("estimator", ["nrg", "fair"])
def test_gaussian_matches_native(backend, to_backend, estimator):
    o = to_backend(np.array([0.2, 1.7]))
    f = to_backend(np.array([[5.0, 2.5, -3.0], [1.0, 2.0, 3.0]]))
    a = sr.kernel_score_ensemble(o, f, kernel=gaussian, estimator=estimator)
    b = sr.gksuv_ensemble(o, f, estimator=estimator)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=2e-6, rtol=1e-5)


def test_nan_single_and_empty(backend, to_backend):
    o = to_backend(np.array([0.0, np.nan, 0.0]))
    f = to_backend(np.array([[0.0], [1.0], [np.nan]]))
    result = sr.kernel_score_ensemble(o, f, kernel=gaussian)
    np.testing.assert_allclose(
        np.asarray(result), [0.0, np.nan, np.nan], equal_nan=True
    )
    with pytest.raises(ValueError):
        sr.kernel_score_ensemble(o, f, kernel=gaussian, estimator="fair")
    with pytest.raises(ValueError):
        sr.kernel_score_ensemble(o, to_backend(np.empty((3, 0))), kernel=gaussian)


def test_input_checks():
    with pytest.raises(ValueError, match="member axis"):
        sr.kernel_score_ensemble(
            np.zeros(2), np.zeros((2, 4)), m_axis=-3, kernel=gaussian
        )
    with pytest.raises(ValueError, match="compatible"):
        sr.kernel_score_ensemble(np.zeros(3), np.zeros((2, 4)), kernel=gaussian)
    with pytest.raises(ValueError, match="broadcast"):
        sr.kernel_score_ensemble(
            np.zeros(2), np.zeros((2, 4)), kernel=lambda x, y, *, xp: 0.0
        )
    with pytest.raises(ValueError, match="estimator"):
        sr.kernel_score_ensemble(
            np.zeros(2), np.zeros((2, 4)), kernel=gaussian, estimator="akr"
        )
    with pytest.raises(TypeError, match="callable"):
        sr.kernel_score_ensemble(np.zeros(2), np.zeros((2, 4)), kernel=0)


@pytest.mark.parametrize("estimator", ["nrg", "fair"])
def test_float16_large_ensembles(backend, to_backend, estimator):
    obs = to_backend(np.array([1.0]))
    fct = to_backend(np.ones((1, 512)))
    xp = get_namespace(obs, fct)
    obs = xp.astype(obs, xp.float16)
    fct = xp.astype(fct, xp.float16)
    r = sr.kernel_score_ensemble(obs, fct, kernel=gaussian, estimator=estimator)
    np.testing.assert_allclose(np.asarray(r), [0.0], atol=1e-6)


def test_callback_precision_and_large_finite_constant(backend, to_backend):
    obs = to_backend(np.array([1.0]))
    fct = to_backend(np.ones((1, 512)))

    def half_kernel(x, y, *, xp):
        return xp.astype(xp.ones_like(x + y), xp.float16)

    def large_kernel(x, y, *, xp):
        return xp.ones_like(x + y) * 1e38

    half = sr.kernel_score_ensemble(obs, fct, kernel=half_kernel)
    np.testing.assert_allclose(np.asarray(half), [0.0], atol=1e-6)
    large = sr.kernel_score_ensemble(obs, fct, kernel=large_kernel)
    np.testing.assert_allclose(np.asarray(large) / 1e38, [0.0], atol=1e-6)


def test_float64_near_max_constant():
    def kernel(x, y, *, xp):
        return xp.ones_like(x + y) * 1e308

    for estimator in ("nrg", "fair"):
        r = sr.kernel_score_ensemble(
            np.array([0.0]), np.zeros((1, 2)), kernel=kernel, estimator=estimator
        )
        np.testing.assert_allclose(r, [0.0], atol=0.0)
