import numpy as np
import pytest

import scoringrules as sr
from .conftest import assert_inferred


def test_quantile_score(backend, to_backend):
    obs = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    fct = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    alpha = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    res = sr.quantile_score(to_backend(obs), to_backend(fct), to_backend(alpha))
    assert_inferred(res, backend)
    assert res.shape == (5,)
    assert np.allclose(np.asarray(res), 0.0)

    # correctness
    fa = to_backend
    res = sr.quantile_score(fa(0.3), fa(0.5), fa(0.2))
    assert_inferred(res, backend)
    assert np.isclose(np.asarray(res), 0.16)
    res = sr.quantile_score(fa(0.3), fa(0.1), fa(0.2))
    assert_inferred(res, backend)
    assert np.isclose(np.asarray(res), 0.04)

    # broadcasting a vector of levels against a batch of forecasts
    obs = np.array([0.0, 1.0])
    fct = np.array([[-1.0, 0.5], [2.0, 0.0]])
    alpha = np.array([0.25, 0.75])
    res = sr.quantile_score(fa(obs[:, None]), fa(fct), fa(alpha))
    assert_inferred(res, backend)
    expected = np.where(obs[:, None] < fct, 1 - alpha, -alpha) * (fct - obs[:, None])
    assert np.allclose(np.asarray(res), expected)

    # value checks
    with pytest.raises(ValueError):
        sr.quantile_score(fa(0.3), fa(0.5), fa(-0.2))
    with pytest.raises(ValueError):
        sr.quantile_score(fa(0.3), fa(0.5), fa([0.2, 1.2]))


@pytest.mark.parametrize(
    "dtype, values, expected",
    [("uint8", [5, 1], [1, 3]), ("int8", [100, -100], [50, 150])],
)
def test_quantile_score_integer_differences(backend, dtype, values, expected):
    xp = pytest.importorskip(
        {"jax": "jax.numpy", "torch": "torch"}.get(backend, "numpy")
    )
    obs = xp.asarray(values, dtype=getattr(xp, dtype))
    fct = xp.asarray(values[::-1], dtype=obs.dtype)
    res = sr.quantile_score(obs, fct, 0.25)
    assert_inferred(res, backend)
    np.testing.assert_array_equal(np.asarray(res), expected)


def test_quantile_score_nearby_large_integers():
    # Casting both operands to float64 before subtraction would lose a unit.
    obs = np.array([2**60 + 1, -(2**60 + 1)])
    fct = np.array([2**60, -(2**60)])
    np.testing.assert_array_equal(sr.quantile_score(obs, fct, 0.25), [0.25, 0.75])


def test_integer_differences_use_level_precision():
    torch = pytest.importorskip("torch")
    low = torch.tensor([0], dtype=torch.int32)
    high = torch.tensor([2**24 + 1], dtype=torch.int32)
    alpha = torch.tensor(0.5, dtype=torch.float64)
    assert sr.quantile_score(low, high, alpha).item() == 2**23 + 0.5
    assert sr.interval_score(low, low, high, alpha).item() == 2**24 + 1


def test_quantile_score_float32(backend, to_backend_float32):
    obs = to_backend_float32(np.random.randn(5))
    fct = to_backend_float32(np.random.randn(5))
    alpha = to_backend_float32(np.full(5, 0.3))
    for res in (
        sr.quantile_score(obs, fct, alpha),
        sr.quantile_score(obs, fct, 0.3),
        sr.quantile_score(0.5, fct, alpha),
    ):
        assert_inferred(res, backend)
        assert res.dtype == fct.dtype


def test_quantile_score_legacy_backend_string_deprecated():
    with pytest.warns(DeprecationWarning):
        sr.quantile_score(0.3, 0.5, 0.2, backend="numpy")


def test_quantile_score_grad_torch():
    torch = pytest.importorskip("torch")
    obs = torch.tensor([0.3, 0.6], dtype=torch.float64)
    fct = torch.tensor([0.5, 0.1], dtype=torch.float64, requires_grad=True)
    sr.quantile_score(obs, fct, 0.2).sum().backward()
    # d/dfct = 1{obs < fct} - alpha, exact in float64: the Python-float alpha
    # takes the tensors' dtype instead of torch's float32 default
    expected = torch.tensor([1.0 - 0.2, -0.2], dtype=torch.float64)
    torch.testing.assert_close(fct.grad, expected, rtol=0, atol=0)
    assert torch.autograd.gradcheck(lambda f: sr.quantile_score(obs, f, 0.2), (fct,))


def test_quantile_score_numba_arg_infers(backend, to_backend):
    # no gufunc: the deprecated backend="numba" means "infer", also for jax/torch
    with pytest.warns(DeprecationWarning, match="backend='numba'"):
        res = sr.quantile_score(
            to_backend([0.3]), to_backend([0.5]), to_backend(0.2), backend="numba"
        )
    assert_inferred(res, backend)
