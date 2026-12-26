import numpy as np
import pytest
import scipy.stats as st
import scoringrules as sr
from .conftest import assert_inferred


N = 100


def test_integer_interval_width(backend):
    xp = pytest.importorskip(
        {"jax": "jax.numpy", "torch": "torch"}.get(backend, "numpy")
    )
    obs = xp.asarray([0, 120, -120], dtype=xp.int8)
    lower = xp.asarray([-100], dtype=xp.int8)
    upper = xp.asarray([100], dtype=xp.int8)
    alpha = xp.asarray([0.5])
    # The endpoints fit in int8, but the width of 200 does not.
    score = sr.interval_score(obs, lower, upper, alpha)
    np.testing.assert_array_equal(np.asarray(score), [200, 280, 280])
    wis = sr.weighted_interval_score(obs, 0, lower, upper, alpha)
    np.testing.assert_allclose(np.asarray(wis), [100 / 3, 260 / 3, 260 / 3])


def test_interval_score(backend, to_backend):
    fa = to_backend

    # basic functionality
    res = sr.interval_score(fa(0.1), fa(0.0), fa(0.4), fa(0.5))
    assert_inferred(res, backend)
    assert res.shape == ()
    assert np.isclose(np.asarray(res), 0.4)

    # shapes
    res = sr.interval_score(
        obs=fa([0.1, 0.2, 0.3]),
        lower=fa([0.0, 0.1, 0.2]),
        upper=fa([0.4, 0.3, 0.5]),
        alpha=fa(0.5),
    )
    assert_inferred(res, backend)
    assert res.shape == (3,)
    assert np.allclose(np.asarray(res), [0.4, 0.2, 0.3])

    res = sr.interval_score(
        obs=fa(np.random.uniform(size=(10,))),
        lower=fa(np.ones((10, 5)) * 0.2),
        upper=fa(np.ones((10, 5)) * 0.8),
        alpha=fa(np.linspace(0.1, 0.9, 5)),
    )
    assert_inferred(res, backend)
    assert res.shape == (10, 5)

    # one alpha level in a (K,) array drops the K axis; N=1 keeps the batch axis
    res = sr.interval_score(
        obs=fa([0.1, 0.9]),
        lower=fa([[0.2], [0.2]]),
        upper=fa([[0.8], [0.8]]),
        alpha=fa([0.5]),
    )
    assert res.shape == (2,)
    assert np.allclose(np.asarray(res), [1.0, 1.0])
    res = sr.interval_score(fa([0.1]), fa([0.2]), fa([0.8]), fa(0.5))
    assert res.shape == (1,)

    # raise ValueError
    with pytest.raises(ValueError):
        _ = sr.interval_score(
            obs=fa(np.random.uniform(size=(10,))),
            lower=fa(np.ones((10, 5)) * 0.2),
            upper=fa(np.ones((10, 4)) * 0.8),
            alpha=fa(np.linspace(0.1, 0.9, 5)),
        )

    with pytest.raises(ValueError):
        _ = sr.interval_score(
            obs=fa(np.random.uniform(size=(10,))),
            lower=fa(np.ones((10, 5)) * 0.2),
            upper=fa(np.ones((10, 5)) * 0.8),
            alpha=fa(np.linspace(0.1, 0.9, 4)),
        )


def test_weighted_interval_score(backend, to_backend):
    # Approximate CRPS with 199 midpoint quantiles, including the median.
    obs = to_backend(np.full(N, 0.4))
    median = to_backend(np.zeros(N))
    alpha = np.arange(1, 199, 2) / 199
    upper = st.norm(0, 1).ppf(np.tile(1 - alpha / 2, (N, 1)))
    lower = st.norm(0, 1).ppf(np.tile(alpha / 2, (N, 1)))
    alpha, upper, lower = map(to_backend, (alpha, upper, lower))

    WIS = sr.weighted_interval_score(obs, median, lower, upper, alpha)
    assert_inferred(WIS, backend)
    assert WIS.shape == (N,)
    CRPS = sr.crps_normal(obs, 0, 1)
    WIS, CRPS = map(np.asarray, (WIS, CRPS))

    np.testing.assert_allclose(WIS, CRPS, rtol=1e-4)


@pytest.mark.parametrize("obs,expected", [(1.4, 0.338), (0.6, 0.218), (1.0, 0.058)])
def test_weighted_interval_score_median_term(backend, to_backend, obs, expected):
    # Bracher et al. (2021), Eq. (3): the weighted widths sum to 0.145.
    # Add the distances outside each interval and half the absolute error
    # from the median, then divide by 2.5.
    args = map(to_backend, (obs, 1.0, [0.5, 0.8], [1.2, 1.1], [0.2, 0.5]))
    res = sr.weighted_interval_score(*args)
    assert_inferred(res, backend)
    assert res.shape == ()
    np.testing.assert_allclose(np.asarray(res), expected, rtol=1e-6)


def test_weighted_interval_score_list_alpha(backend, to_backend):
    alpha = [0.2, 0.5, 0.8]
    obs = to_backend(np.zeros(3))
    lower, upper = to_backend(-np.ones((3, 3))), to_backend(np.ones((3, 3)))
    res = sr.weighted_interval_score(obs, obs, lower, upper, alpha)
    assert_inferred(res, backend)
    expected = sr.weighted_interval_score(obs, obs, lower, upper, to_backend(alpha))
    assert np.allclose(np.asarray(res), np.asarray(expected))


def test_interval_float32(backend, to_backend_float32):
    fa = to_backend_float32
    obs = fa(np.random.randn(5))
    alpha = fa(np.linspace(0.1, 0.9, 5))
    lower = fa(np.tile(-np.linspace(2.0, 0.1, 5), (5, 1)))
    upper = fa(np.tile(np.linspace(2.0, 0.1, 5), (5, 1)))
    for res in (
        sr.interval_score(obs, lower, upper, alpha),
        sr.weighted_interval_score(obs, obs, lower, upper, alpha),
        # Python-float parameters take the inputs' dtype
        sr.interval_score(obs, lower[:, 0], upper[:, 0], 0.1),
        sr.weighted_interval_score(obs, obs, lower, upper, alpha, 0.3),
        sr.weighted_interval_score(
            obs, obs, lower, upper, list(np.linspace(0.1, 0.9, 5))
        ),
    ):
        assert_inferred(res, backend)
        assert res.dtype == obs.dtype


def test_interval_legacy_backend_string_deprecated():
    with pytest.warns(DeprecationWarning):
        sr.interval_score(0.1, 0.0, 0.4, 0.5, backend="numpy")


def test_weighted_interval_score_grad_torch():
    torch = pytest.importorskip("torch")
    dt = torch.float64
    obs = torch.tensor([0.1, 1.5], dtype=dt)
    alpha = torch.tensor([0.2, 0.5], dtype=dt)
    lower = torch.tensor([[-1.0, -0.5], [-1.0, -0.5]], dtype=dt, requires_grad=True)
    upper = torch.tensor([[1.0, 0.5], [1.0, 0.5]], dtype=dt, requires_grad=True)
    # analytic: dIS/du = 1 - (2/a) 1{y > u}, dIS/dl = -1 + (2/a) 1{y < l}
    sr.interval_score(obs, lower, upper, alpha).sum().backward()
    y, a = obs[:, None], alpha
    expected_u = 1 - (2 / a) * (y > upper.detach())
    expected_l = -1 + (2 / a) * (y < lower.detach())
    torch.testing.assert_close(upper.grad, expected_u)
    torch.testing.assert_close(lower.grad, expected_l)
    # WIS with the default weights alpha/2, divided by K + 1/2
    lower.grad = upper.grad = None
    median = torch.tensor([0.3, 1.0], dtype=dt, requires_grad=True)
    sr.weighted_interval_score(obs, median, lower, upper, alpha).sum().backward()
    torch.testing.assert_close(
        median.grad, 0.5 * torch.sign(median.detach() - obs) / 2.5
    )
    torch.testing.assert_close(upper.grad, expected_u * (a / 2) / 2.5)
    torch.testing.assert_close(lower.grad, expected_l * (a / 2) / 2.5)
    # finite differences, also through the median term
    assert torch.autograd.gradcheck(
        lambda m, lo, up: sr.weighted_interval_score(obs, m, lo, up, alpha),
        (median, lower, upper),
    )


def test_interval_score_numba_arg_infers(backend, to_backend):
    # no gufunc: the deprecated backend="numba" means "infer", also for jax/torch
    fa = to_backend
    with pytest.warns(DeprecationWarning, match="backend='numba'"):
        res = sr.interval_score(fa(0.1), fa(0.0), fa(0.4), fa(0.5), backend="numba")
    assert_inferred(res, backend)


def test_weighted_interval_score_numba_dispatch(backend, to_backend):
    # the deprecated backend="numba" during its deprecation window
    args = [to_backend(x) for x in _wis_inputs("default")[0]]
    with pytest.warns(DeprecationWarning, match="backend='numba'"):
        if backend in ("jax", "torch"):
            with pytest.raises(ValueError, match="numpy-compatible"):
                sr.weighted_interval_score(*args, backend="numba")
        else:
            pytest.importorskip("numba")
            res = sr.weighted_interval_score(*args, backend="numba")
            assert_inferred(res, backend)


@pytest.mark.parametrize("mode,n_calls", [("auto", 1), (True, 1), (False, 0)])
def test_weighted_interval_score_numba_mode(mode, n_calls, requires_numba, monkeypatch):
    from scoringrules.core import interval

    calls = []
    gufunc = interval._weighted_interval_score_gufunc

    def spy(*args):
        calls.append(args)
        return gufunc(*args)

    monkeypatch.setattr(interval, "_weighted_interval_score_gufunc", spy)
    args, _ = _wis_inputs("default")
    with sr.config_context(numba=mode):
        sr.weighted_interval_score(*args)
        assert len(calls) == n_calls
        torch = pytest.importorskip("torch")
        res = sr.weighted_interval_score(*map(torch.as_tensor, args))
    assert len(calls) == n_calls and isinstance(res, torch.Tensor)


WIS_CASES = (
    "default",
    "n1",
    "int_obs",
    "int_bounds",
    "scalar_obs",
    "broadcast_obs",
    "unsigned",
    "batch",
    "list_inputs",
    "weights",
    "batched_alpha",
    "batched_weights",
    "w_median_array",
    "float32",
    "float32_alpha",
    "zero_d_obs",
    "median_term",
)


def _wis_inputs(case, K=4, N=5, seed=0):
    rng = np.random.default_rng(seed)
    batch = {"n1": (1,), "batch": (2, N), "scalar_obs": ()}.get(case, (N,))
    obs = rng.normal(size=batch)
    if case == "int_obs":
        obs = rng.integers(-2, 3, size=batch)
    alpha = np.linspace(0.1, 0.9, K)
    half = rng.uniform(0.1, 2.0, size=(*batch, K))
    center = rng.normal(size=(*batch, 1))
    lower, upper = center - half, center + half
    if case == "int_bounds":
        lower, upper = np.floor(lower).astype(int), np.ceil(upper).astype(int)
    median = obs + rng.normal(size=batch)
    kwargs = {}
    if case == "weights":
        kwargs["w_alpha"] = rng.uniform(0.1, 1.0, size=K)
    elif case == "batched_alpha":  # one set of levels per sample (#168)
        alpha = np.sort(rng.uniform(0.05, 0.95, size=(*batch, K)), axis=-1)
    elif case == "batched_weights":
        kwargs["w_alpha"] = rng.uniform(0.1, 1.0, size=(*batch, K))
    elif case == "w_median_array":
        kwargs["w_median"] = rng.uniform(0.1, 1.0, size=batch)
    elif case == "median_term":
        kwargs["w_median"] = 0.3
    if case == "scalar_obs":
        obs, median = float(obs), float(median)
    elif case == "broadcast_obs":
        obs = float(obs[0])
    elif case == "unsigned":
        obs, median = np.ones(batch, dtype=np.uint8), np.full(batch, 2, dtype=np.uint8)
    elif case == "zero_d_obs":
        obs, median, lower, upper = obs[0], median[0], lower[0], upper[0]
        obs, median = np.asarray(obs), np.asarray(median)
    elif case == "float32":
        obs, median, lower, upper, alpha = (
            np.asarray(a, dtype=np.float32) for a in (obs, median, lower, upper, alpha)
        )
    elif case == "float32_alpha":  # float64 data, float32 alpha: float64 out
        alpha = alpha.astype(np.float32)
    args = (obs, median, lower, upper, alpha)
    if case == "list_inputs":
        args = tuple(np.asarray(a).tolist() for a in args)
    return args, kwargs


@pytest.mark.parametrize("case", WIS_CASES)
def test_weighted_interval_score_paths_agree(case, paths_agree):
    args, kwargs = _wis_inputs(case)
    if case == "float32_alpha":  # the array path computes the alpha terms in float32
        kwargs["rtol"] = 1e-7
    paths_agree(sr.weighted_interval_score, *args, **kwargs)


def test_weighted_interval_score_batched_alpha(paths_agree):
    # alpha of shape (N, K) with N != K: K is the number of intervals (#168)
    rng = np.random.default_rng(1)
    n, k = 7, 3
    obs = rng.normal(size=n)
    median = rng.normal(size=n)
    alpha = np.sort(rng.uniform(0.1, 0.9, size=(n, k)), axis=-1)
    lower = obs[:, None] - rng.uniform(0.1, 2.0, size=(n, k))
    upper = obs[:, None] + rng.uniform(0.1, 2.0, size=(n, k))
    res = paths_agree(sr.weighted_interval_score, obs, median, lower, upper, alpha)[1]
    for i in range(n):
        expected = sr.weighted_interval_score(
            obs[i], median[i], lower[i], upper[i], alpha[i]
        )
        np.testing.assert_allclose(res[i], expected, rtol=1e-12)


def test_weighted_interval_score_float32_data_float64_alpha(paths_agree):
    # the numba path follows the array path's promotion (float64 here)
    rng = np.random.default_rng(2)
    obs = rng.normal(size=5).astype("f4")
    lower, upper = (
        obs[:, None] + s for s in (-np.ones((5, 3), "f4"), np.ones((5, 3), "f4"))
    )
    alpha = np.array([0.2, 0.5, 0.8])
    res_numba, res_numpy = paths_agree(
        sr.weighted_interval_score,
        obs,
        obs,
        lower,
        upper,
        alpha,
        rtol=1e-7,
    )
    assert res_numba.dtype == res_numpy.dtype == np.float64
