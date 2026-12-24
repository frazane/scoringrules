import numpy as np
import pytest
import scipy.stats as st
import scoringrules as sr
from ._parity import UV_CASES, uv_ensemble_inputs
from .conftest import assert_inferred

ENSEMBLE_SIZE = 11
N = 5

ESTIMATORS = ["nrg", "fair", "pwm", "int", "qd", "akr", "akr_circperm"]


def assert_close(result, expected, backend, *, rtol=1e-5, atol=1e-8):
    """Compare a (possibly framework-native) result to an expected numpy/scalar value.

    jax runs in float32 in the test environment (``jax_enable_x64`` is off), so its
    tolerances are loosened. torch runs in float64 and stays strict.
    """
    arr = np.asarray(result)
    if backend == "jax":
        rtol = max(rtol, 1e-4)
        atol = max(atol, 1e-5)
    assert np.allclose(
        arr, np.asarray(expected), rtol=rtol, atol=atol
    ), f"[{backend}] {arr} != {expected}"


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_crps_ensemble(estimator, backend, to_backend):
    """Test general behavior of scoringrules.crps_ensemble."""

    kwargs = {"estimator": estimator}

    # test data
    obs0 = np.random.randn(N)
    fct0 = np.random.randn(N, ENSEMBLE_SIZE)
    obs = to_backend(obs0)
    fct = to_backend(fct0)

    # test exceptions: undefined estimator
    with pytest.raises(ValueError):
        sr.crps_ensemble(obs, fct, estimator="undefined_estimator")

    # test shapes: default case
    res = sr.crps_ensemble(obs, fct, **kwargs)
    assert_inferred(res, backend)
    res = np.asarray(res)
    res_mean = np.mean(res)
    assert res.shape == (N,)
    # test shapes: with extra dimension
    res = sr.crps_ensemble(to_backend(obs0[None]), to_backend(fct0[None, :]), **kwargs)
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert res.shape == (1, N)
    if backend == "jax":
        assert np.allclose(np.mean(res), res_mean, rtol=1e-5)
    else:
        assert np.mean(res) == res_mean
    # test shapes: with non-default ensemble axis
    res = sr.crps_ensemble(
        to_backend(obs0[..., None]), to_backend(fct0[..., None]), m_axis=-2, **kwargs
    )
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert res.shape == (N, 1)
    if backend == "jax":
        assert np.allclose(np.mean(res), res_mean, rtol=1e-5)
    else:
        assert np.mean(res) == res_mean

    # non-negative values
    if estimator not in ["akr", "akr_circperm"]:
        res = sr.crps_ensemble(obs, fct, **kwargs)
        assert_inferred(res, backend)
        res = np.asarray(res)
        assert not np.any(res < 0.0)

    # approx zero when perfect forecast
    perfect_fct = obs0[..., None] + np.random.randn(N, ENSEMBLE_SIZE) * 0.00001
    res = sr.crps_ensemble(obs, to_backend(perfect_fct), **kwargs)
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert not np.any(res - 0.0 > 0.0001)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_crps_ensemble_nan_policy(estimator, backend, to_backend):
    """Test behavior of scoringrules.crps_ensemble with NaN values."""

    kwargs = {"estimator": estimator}

    # test data
    obs0 = np.random.randn(N)
    fct0 = np.random.randn(N, ENSEMBLE_SIZE)

    fct_nan0 = fct0.copy()
    fct_nan0[0, [0, 3, 6]] = np.nan
    fct_nan0[2, [5]] = np.nan
    nan_positions = np.isnan(fct_nan0).any(axis=1)

    obs = to_backend(obs0)
    fct_nan = to_backend(fct_nan0)

    # default nan policy (propagate)
    res = sr.crps_ensemble(obs, fct_nan, **kwargs)
    assert_inferred(res, backend)
    assert np.all(np.isnan(np.asarray(res)[nan_positions]))

    # 'propagate' nan policy
    res = sr.crps_ensemble(obs, fct_nan, nan_policy="propagate", **kwargs)
    assert_inferred(res, backend)
    assert np.all(np.isnan(np.asarray(res)[nan_positions]))

    # 'raise' nan policy
    with pytest.raises(ValueError):
        sr.crps_ensemble(obs, fct_nan, nan_policy="raise", **kwargs)

    # 'omit' nan policy: exceptions for int, akr, akr_circperm estimators
    if estimator in ["int", "akr", "akr_circperm"]:
        with pytest.raises(NotImplementedError):
            sr.crps_ensemble(obs, fct_nan, nan_policy="omit", **kwargs)
        return

    # 'omit' nan policy: no nans in results
    res = sr.crps_ensemble(obs, fct_nan, nan_policy="omit", **kwargs)
    assert_inferred(res, backend)
    assert not np.any(np.isnan(np.asarray(res)))

    # 'omit' nan policy: equivalence with clean ensemble
    rtol = 1e-4 if backend == "jax" else 1e-5
    for i in range(fct0.shape[0]):
        fct_clean = fct_nan0[i, ~np.isnan(fct_nan0[i])]
        res_clean = sr.crps_ensemble(
            to_backend(obs0[i : i + 1]), to_backend(fct_clean[None, :]), **kwargs
        )
        res = sr.crps_ensemble(
            to_backend(obs0[i : i + 1]),
            to_backend(fct_nan0[i : i + 1]),
            nan_policy="omit",
            **kwargs,
        )
        assert np.allclose(np.asarray(res), np.asarray(res_clean), rtol=rtol)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_crps_ensemble_w_ens(estimator, backend, to_backend):
    """Test behavior of scoringrules.crps_ensemble with ensemble weights."""
    kwargs = {"estimator": estimator}

    # test data
    obs0 = np.random.randn(N)
    mu = obs0 + np.random.randn(N) * 0.3
    sigma = abs(np.random.randn(N)) * 0.5
    fct0 = np.random.randn(N, ENSEMBLE_SIZE) * sigma[..., None] + mu[..., None]
    obs = to_backend(obs0)
    fct = to_backend(fct0)
    uniform_ens_w = to_backend(np.ones(fct0.shape))
    non_uniform_ens_w = to_backend(np.random.rand(*fct0.shape))

    # default
    res = sr.crps_ensemble(obs, fct, **kwargs)
    assert_inferred(res, backend)

    # equivalence for uniform weights
    res_uniform_weights = sr.crps_ensemble(obs, fct, ens_w=uniform_ens_w, **kwargs)
    assert_inferred(res_uniform_weights, backend)
    atol = 1e-4 if backend == "jax" else 1e-6
    assert np.allclose(np.asarray(res_uniform_weights), np.asarray(res), atol=atol)

    # non-equivalence for non-uniform weights
    res_non_uniform_weights = sr.crps_ensemble(
        obs, fct, ens_w=non_uniform_ens_w, **kwargs
    )
    assert_inferred(res_non_uniform_weights, backend)
    assert not np.allclose(
        np.asarray(res_non_uniform_weights), np.asarray(res), atol=1e-6
    )

    # estimator equivalence with weights
    w = to_backend(np.abs(np.random.randn(N, ENSEMBLE_SIZE) * sigma[..., None]))
    res_nrg = sr.crps_ensemble(obs, fct, ens_w=w, estimator="nrg")
    res_qd = sr.crps_ensemble(obs, fct, ens_w=w, estimator="qd")
    assert_inferred(res_nrg, backend)
    assert_inferred(res_qd, backend)
    if backend in ["torch", "jax"]:
        assert np.allclose(np.asarray(res_nrg), np.asarray(res_qd), rtol=1e-03)
    else:
        assert np.allclose(np.asarray(res_nrg), np.asarray(res_qd))

    # correctness against a known value (qd estimator with integer weights);
    # exercised once on the pure-python/numpy path
    if backend == "numpy":
        obs_known = -0.6042506
        fct_known = np.array(
            [
                1.7812118,
                0.5863797,
                0.7038174,
                -0.7743998,
                -0.2751647,
                1.1863249,
                1.2990966,
                -0.3242982,
                -0.5968781,
                0.9064937,
            ]
        )
        res_known = sr.crps_ensemble(
            obs_known, fct_known, ens_w=np.arange(10), estimator="qd"
        )
        assert np.isclose(res_known, 0.4923673)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_crps_ensemble_w_ens_nan_policy(estimator, backend, to_backend):
    """Test behavior of scoringrules.crps_ensemble with ensemble weights and NaN values."""

    kwargs = {"estimator": estimator}

    # test data
    obs0 = np.random.randn(N)
    mu = obs0 + np.random.randn(N) * 0.3
    sigma = abs(np.random.randn(N)) * 0.5
    fct0 = np.random.randn(N, ENSEMBLE_SIZE) * sigma[..., None] + mu[..., None]
    uniform_ens_w0 = np.ones(fct0.shape)
    non_uniform_ens_w0 = np.random.rand(*fct0.shape)
    fct_nan0 = fct0.copy()
    fct_nan0[0, [0, 3, 6]] = np.nan
    fct_nan0[2, [5]] = np.nan
    nan_positions = np.isnan(fct_nan0).any(axis=1)

    obs = to_backend(obs0)
    fct = to_backend(fct0)
    fct_nan = to_backend(fct_nan0)
    uniform_ens_w = to_backend(uniform_ens_w0)
    non_uniform_ens_w = to_backend(non_uniform_ens_w0)

    # default nan policy (propagate): ensembles with NaN members return NaN
    res = sr.crps_ensemble(obs, fct_nan, ens_w=uniform_ens_w, **kwargs)
    assert_inferred(res, backend)
    assert np.all(np.isnan(np.asarray(res)[nan_positions]))

    # 'propagate' nan policy: ensembles with NaN members return NaN
    res = sr.crps_ensemble(
        obs, fct_nan, ens_w=uniform_ens_w, nan_policy="propagate", **kwargs
    )
    assert_inferred(res, backend)
    assert np.all(np.isnan(np.asarray(res)[nan_positions]))

    # 'raise' nan policy: error if NaN is encountered
    with pytest.raises(ValueError):
        sr.crps_ensemble(
            obs, fct_nan, ens_w=uniform_ens_w, nan_policy="raise", **kwargs
        )

    # 'omit' nan policy: exceptions for int, akr, akr_circperm estimators
    if estimator in ["int", "akr", "akr_circperm"]:
        with pytest.raises(NotImplementedError):
            sr.crps_ensemble(
                obs, fct_nan, ens_w=uniform_ens_w, nan_policy="omit", **kwargs
            )
        return

    # 'omit' nan policy: no nans in results
    res = sr.crps_ensemble(
        obs, fct_nan, ens_w=uniform_ens_w, nan_policy="omit", **kwargs
    )
    assert_inferred(res, backend)
    assert not np.any(np.isnan(np.asarray(res)))

    # 'omit' nan policy: non-equivalence if non-uniform weights are used
    res = sr.crps_ensemble(
        obs, fct, ens_w=non_uniform_ens_w, nan_policy="omit", **kwargs
    )
    res_nans = sr.crps_ensemble(
        obs, fct_nan, ens_w=non_uniform_ens_w, nan_policy="omit", **kwargs
    )
    assert_inferred(res, backend)
    assert_inferred(res_nans, backend)
    res, res_nans = np.asarray(res), np.asarray(res_nans)
    assert not np.any(np.isnan(res_nans))
    assert not np.allclose(res[nan_positions], res_nans[nan_positions])
    assert np.allclose(res[~nan_positions], res_nans[~nan_positions])

    # 'omit' nan policy: equivalence with clean ensemble
    rtol = 1e-4 if backend == "jax" else 1e-5
    for i in range(fct0.shape[0]):
        valid = ~np.isnan(fct_nan0[i])
        fct_clean = fct_nan0[i, valid]
        uniform_ens_w_clean = uniform_ens_w0[i, valid]
        res_clean = sr.crps_ensemble(
            to_backend(obs0[i]),
            to_backend(fct_clean),
            ens_w=to_backend(uniform_ens_w_clean),
            nan_policy="omit",
            **kwargs,
        )
        res = sr.crps_ensemble(
            to_backend(obs0[i]),
            to_backend(fct_nan0[i]),
            ens_w=to_backend(uniform_ens_w0[i]),
            nan_policy="omit",
            **kwargs,
        )
        assert np.allclose(np.asarray(res), np.asarray(res_clean), rtol=rtol)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_crps_ensemble_nan_weights(estimator, backend, to_backend):
    """Test crps_ensemble when the ensemble weights (ens_w) contain NaN.

    A member is invalid if its forecast value OR its weight is NaN:
    'propagate' -> NaN, 'raise' -> error, 'omit' -> zero weight (dropped).
    """
    kwargs = {"estimator": estimator}

    obs0 = np.random.randn(N)
    fct0 = np.random.randn(N, ENSEMBLE_SIZE)
    ens_w0 = np.random.rand(N, ENSEMBLE_SIZE)
    ens_w0[0, [0, 3, 6]] = np.nan
    ens_w0[2, [5]] = np.nan
    nan_positions = np.isnan(ens_w0).any(axis=1)

    obs = to_backend(obs0)
    fct = to_backend(fct0)
    ens_w = to_backend(ens_w0)

    # 'propagate': a NaN weight yields NaN output
    res = sr.crps_ensemble(obs, fct, ens_w=ens_w, nan_policy="propagate", **kwargs)
    assert_inferred(res, backend)
    assert np.all(np.isnan(np.asarray(res)[nan_positions]))

    # 'raise': error if a weight is NaN
    with pytest.raises(ValueError):
        sr.crps_ensemble(obs, fct, ens_w=ens_w, nan_policy="raise", **kwargs)

    # 'omit': not implemented for int/akr/akr_circperm estimators
    if estimator in ["int", "akr", "akr_circperm"]:
        with pytest.raises(NotImplementedError):
            sr.crps_ensemble(obs, fct, ens_w=ens_w, nan_policy="omit", **kwargs)
        return

    # 'omit': NaN-weighted members get zero weight (equivalent to dropping them)
    res = sr.crps_ensemble(obs, fct, ens_w=ens_w, nan_policy="omit", **kwargs)
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert not np.any(np.isnan(res))
    rtol = 1e-4 if backend == "jax" else 1e-5
    for i in range(fct0.shape[0]):
        valid = ~np.isnan(ens_w0[i])
        res_clean = sr.crps_ensemble(
            to_backend(obs0[i]),
            to_backend(fct0[i, valid]),
            ens_w=to_backend(ens_w0[i, valid]),
            nan_policy="omit",
            **kwargs,
        )
        assert np.allclose(res[i], np.asarray(res_clean), rtol=rtol)

    # the same result is obtained with the ensemble on a non-default axis
    res_axis = sr.crps_ensemble(
        to_backend(obs0[..., None]),
        to_backend(fct0[..., None]),
        ens_w=to_backend(ens_w0[..., None]),
        m_axis=-2,
        nan_policy="omit",
        **kwargs,
    )
    assert_inferred(res_axis, backend)
    assert np.allclose(np.asarray(res_axis).ravel(), res, rtol=rtol)


@pytest.mark.parametrize("weighted", [False, True])
def test_crps_pwm_large_offset(weighted, to_backend_float32):
    # All differences are exactly representable. The mean absolute error is
    # 4/3 and the fair pairwise correction is 1 for the first forecast.
    offset = 2**23
    obs = to_backend_float32(np.array([1, 1]) + offset)
    fct = to_backend_float32(np.array([[0, 2, 3], [1, 1, 1]]) + offset)
    w = to_backend_float32(np.ones((2, 3))) if weighted else None
    result = sr.crps_ensemble(obs, fct, estimator="pwm", ens_w=w)
    np.testing.assert_allclose(np.asarray(result), [1 / 3, 0], atol=1e-6)


def test_crps_pwm_small_member_weight(to_backend_float32):
    obs = to_backend_float32(np.array([2, 2]))
    fct = to_backend_float32(np.ones((2, 2)))
    w = to_backend_float32(np.array([[1, 1e-8], [1e-8, 1]]))
    result = sr.crps_ensemble(obs, fct, estimator="pwm", ens_w=w)
    np.testing.assert_allclose(np.asarray(result), [1, 1], atol=1e-6)


@pytest.mark.parametrize("members", [2, 3, 7])
def test_crps_pwm_equal_weights_large_spread(members, to_backend_float32):
    # The largest member cancels, leaving a score of 3 - 1 for any size.
    obs = to_backend_float32(np.array([1]))
    fct = to_backend_float32(np.array([[3] * (members - 1) + [2**24]]))
    w = to_backend_float32(np.ones((1, members)))
    for kwargs in ({}, {"ens_w": w}, {"nan_policy": "omit"}):
        result = sr.crps_ensemble(obs, fct, estimator="pwm", **kwargs)
        np.testing.assert_allclose(np.asarray(result), [2], atol=1e-6)


def test_crps_ensemble_correctness(backend, to_backend):
    obs0 = np.random.randn(N)
    mu = obs0 + np.random.randn(N) * 0.3
    sigma = abs(np.random.randn(N)) * 0.5
    fct0 = np.random.randn(N, ENSEMBLE_SIZE) * sigma[..., None] + mu[..., None]
    obs = to_backend(obs0)
    fct = to_backend(fct0)

    # test equivalence of different estimators
    res_nrg = sr.crps_ensemble(obs, fct, estimator="nrg")
    res_qd = sr.crps_ensemble(obs, fct, estimator="qd")
    res_fair = sr.crps_ensemble(obs, fct, estimator="fair")
    res_pwm = sr.crps_ensemble(obs, fct, estimator="pwm")
    for r in (res_nrg, res_qd, res_fair, res_pwm):
        assert_inferred(r, backend)
    res_nrg, res_qd = np.asarray(res_nrg), np.asarray(res_qd)
    res_fair, res_pwm = np.asarray(res_fair), np.asarray(res_pwm)
    if backend in ["torch", "jax"]:
        assert np.allclose(res_nrg, res_qd, rtol=1e-03)
        assert np.allclose(res_fair, res_pwm, rtol=1e-03)
    else:
        assert np.allclose(res_nrg, res_qd)
        assert np.allclose(res_fair, res_pwm)

    # correctness on the pure-python/numpy path (exercised once)
    if backend == "numpy":
        obs_known = -0.6042506
        fct_known = np.array(
            [
                1.7812118,
                0.5863797,
                0.7038174,
                -0.7743998,
                -0.2751647,
                1.1863249,
                1.2990966,
                -0.3242982,
                -0.5968781,
                0.9064937,
            ]
        )
        res = sr.crps_ensemble(obs_known, fct_known, estimator="qd")
        assert np.isclose(res, 0.6126602)


def _expected_raise(case, estimator):
    if case == "nan_raise":
        return ValueError
    if case.startswith("nan_omit") and estimator in ("int", "akr", "akr_circperm"):
        return NotImplementedError
    return None


def _ensemble_parity_params():
    for estimator in ESTIMATORS:
        for weighted in (False, True):
            for M in (6, 7):
                for case in UV_CASES:
                    yield pytest.param(
                        estimator,
                        weighted,
                        M,
                        case,
                        id=f"{estimator}-{'w' if weighted else 'uw'}-M{M}-{case}",
                    )


@pytest.mark.parametrize("estimator,weighted,M,case", _ensemble_parity_params())
def test_crps_ensemble_paths_agree(estimator, weighted, M, case, paths_agree):
    obs, fct, kwargs = uv_ensemble_inputs(case, M, weighted)
    raises = _expected_raise(case, estimator)
    paths_agree(
        sr.crps_ensemble, obs, fct, estimator=estimator, raises=raises, **kwargs
    )


@pytest.mark.parametrize("weighted", [False, True], ids=["uw", "w"])
@pytest.mark.parametrize("estimator", ["qd", "pwm", "int"])
def test_crps_ensemble_tied_members_order(estimator, weighted, backend, to_backend):
    """The ensemble sort is not stable: reordering tied members (and their
    weights) must not change the score."""
    rng = np.random.default_rng(1)
    obs = rng.normal(size=6)
    fct = np.round(rng.normal(size=(6, 8)))  # many ties
    fct[0] = 0.0
    fct[0, ::2] = -0.0  # signed zeros compare equal
    w = rng.uniform(0.1, 2.0, size=fct.shape)
    perm = rng.permutation(fct.shape[-1])
    kwargs = {"estimator": estimator}
    res = sr.crps_ensemble(
        to_backend(obs),
        to_backend(fct),
        ens_w=to_backend(w) if weighted else None,
        **kwargs,
    )
    res_perm = sr.crps_ensemble(
        to_backend(obs),
        to_backend(fct[:, perm]),
        ens_w=to_backend(w[:, perm]) if weighted else None,
        **kwargs,
    )
    rtol = 1e-5 if backend == "jax" else 1e-12
    np.testing.assert_allclose(np.asarray(res_perm), np.asarray(res), rtol=rtol)


@pytest.mark.parametrize("case", [c for c in UV_CASES if not c.startswith("nan_")])
def test_crps_quantile_paths_agree(case, paths_agree):
    obs, fct, kwargs = uv_ensemble_inputs(case, 7, weighted=False)
    fct = np.sort(fct, axis=kwargs.get("m_axis", -1))
    alpha = np.linspace(0.1, 0.9, 7)
    if case == "float32":  # float64 alpha would promote (see the alpha variants)
        alpha = alpha.astype(np.float32)
    paths_agree(sr.crps_quantile, obs, fct, alpha, **kwargs)


def _quantile_alpha_inputs(case):
    """``(obs, fct, alpha, kwargs)`` for a ``crps_quantile`` alpha variant."""
    rng = np.random.default_rng(4)
    obs = rng.normal(size=N)
    fct = np.sort(rng.normal(size=(N, 7)), axis=-1)
    alpha = np.linspace(0.1, 0.9, 7)
    kwargs = {}
    if case == "list":
        alpha = alpha.tolist()
    elif case == "batched":  # one set of levels per sample
        alpha = np.sort(rng.uniform(0.05, 0.95, size=(N, 7)), axis=-1)
    elif case == "batched_m_axis":
        alpha = np.sort(rng.uniform(0.05, 0.95, size=(N, 7)), axis=-1)
        fct, kwargs["m_axis"] = fct.T.copy(), 0
    elif case == "float32":
        obs, fct, alpha = (x.astype(np.float32) for x in (obs, fct, alpha))
    elif case == "float32_alpha":  # float64 data, float32 alpha
        alpha = alpha.astype(np.float32)
    elif case == "int_obs":
        obs = rng.integers(-2, 3, size=N)
    return obs, fct, alpha, kwargs


@pytest.mark.parametrize(
    "case",
    ["list", "batched", "batched_m_axis", "float32", "float32_alpha", "int_obs"],
)
def test_crps_quantile_alpha_paths_agree(case, paths_agree):
    obs, fct, alpha, kwargs = _quantile_alpha_inputs(case)
    if case == "float32_alpha":  # float64 out, partly float32 inside
        kwargs["rtol"] = 1e-7
    paths_agree(sr.crps_quantile, obs, fct, alpha, **kwargs)


@pytest.mark.parametrize("weighted", [False, True], ids=["uw", "w"])
@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_crps_ensemble_sorted_paths_agree(estimator, weighted, paths_agree):
    # sorted_ensemble=True skips the sort on both paths
    obs, fct, kwargs = uv_ensemble_inputs("default", 7, weighted)
    order = np.argsort(fct, axis=-1)
    fct = np.take_along_axis(fct, order, axis=-1)
    if weighted:
        kwargs["ens_w"] = np.take_along_axis(kwargs["ens_w"], order, axis=-1)
    res = paths_agree(
        sr.crps_ensemble,
        obs,
        fct,
        estimator=estimator,
        sorted_ensemble=True,
        **kwargs,
    )[1]
    expected = sr.crps_ensemble(obs, fct, estimator=estimator, **kwargs)
    np.testing.assert_allclose(res, expected, rtol=1e-12)


def test_unsigned_ensemble_scores(backend):
    mod = {"jax": "jax.numpy", "torch": "torch"}.get(backend, "numpy")
    xp = pytest.importorskip(mod)
    obs = xp.asarray([1, 5], dtype=xp.uint8)
    fct = xp.asarray([[0, 2, 9], [3, 4, 8]], dtype=xp.uint8)

    # With a single variable the energy score reduces to the CRPS.
    expected = [4 / 3, 8 / 9]
    assert_close(sr.crps_ensemble(obs, fct, estimator="nrg"), expected, backend)
    assert_close(sr.es_ensemble(obs[..., None], fct[..., None]), expected, backend)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_crps_ensemble_int_fct_float_weights(estimator, backend):
    # integer fct must not truncate float ens_w (it used to be cast to fct.dtype)
    mod = {"jax": "jax.numpy", "torch": "torch"}.get(backend, "numpy")
    xp_mod = pytest.importorskip(mod)
    rng = np.random.default_rng(3)
    obs0 = rng.normal(size=N)
    fct0 = rng.integers(-3, 4, size=(N, ENSEMBLE_SIZE))
    w0 = rng.uniform(0.1, 2.0, size=(N, ENSEMBLE_SIZE))
    kwargs = {"estimator": estimator}
    res = sr.crps_ensemble(
        xp_mod.asarray(obs0), xp_mod.asarray(fct0), ens_w=xp_mod.asarray(w0), **kwargs
    )
    expected = sr.crps_ensemble(obs0, fct0.astype(float), ens_w=w0, **kwargs)
    assert_close(res, expected, backend)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_crps_ensemble_float32(estimator, backend, to_backend_float32):
    obs = to_backend_float32(np.random.randn(N))
    fct = to_backend_float32(np.random.randn(N, ENSEMBLE_SIZE))
    ens_w = to_backend_float32(np.random.uniform(0.1, 1.0, (N, ENSEMBLE_SIZE)))
    kwargs = {"estimator": estimator}
    for res in (
        sr.crps_ensemble(obs, fct, **kwargs),
        sr.crps_ensemble(obs, fct, ens_w=ens_w, **kwargs),
    ):
        assert_inferred(res, backend)
        assert res.dtype == fct.dtype


def test_crps_quantile(backend, to_backend):
    # test shapes
    obs = np.random.randn(N)
    fct = np.random.randn(N, ENSEMBLE_SIZE)
    alpha = np.linspace(0.1, 0.9, ENSEMBLE_SIZE)
    res = sr.crps_quantile(to_backend(obs), to_backend(fct), to_backend(alpha))
    assert_inferred(res, backend)
    assert np.asarray(res).shape == (N,)

    fct_t = np.random.randn(ENSEMBLE_SIZE, N)
    res = sr.crps_quantile(
        to_backend(obs),
        to_backend(fct_t),
        to_backend(alpha),
        m_axis=0,
    )
    assert_inferred(res, backend)
    assert np.asarray(res).shape == (N,)

    # Test quantile approximation close to analytical normal crps if forecast comes
    # from the normal distribution
    for mu in np.random.sample(size=10):
        for A in [9, 99, 999]:
            a0 = 1 / (A + 1)
            a1 = 1 - a0
            fctq = (
                st.norm(np.repeat(mu, N), np.ones(N))
                .ppf(np.linspace(np.repeat(a0, N), np.repeat(a1, N), A))
                .T
            )
            alphaq = np.linspace(a0, a1, A)
            obsq = np.repeat(mu, N)
            qcrps = sr.crps_quantile(
                to_backend(obsq), to_backend(fctq), to_backend(alphaq)
            )
            ncrps = sr.crps_normal(
                to_backend(obsq),
                to_backend(np.repeat(mu, N)),
                to_backend(np.ones(N)),
            )
            assert_inferred(qcrps, backend)
            assert_inferred(ncrps, backend)
            percentage_error_to_analytic = 1 - np.asarray(qcrps) / np.asarray(ncrps)
            # jax runs in float32; allow a little extra slack on the tightest grids
            tol = (1 / A) + (1e-3 if backend == "jax" else 0.0)
            assert np.all(
                np.abs(percentage_error_to_analytic) < tol
            ), "Quantile CRPS should be close to normal CRPS"

    # Test raise valueerror if array sizes don't match
    with pytest.raises(ValueError):
        sr.crps_quantile(to_backend(obs), to_backend(fct_t), to_backend(alpha))


def test_crps_beta(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    if backend == "torch":
        # betainc has no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_beta(
                fa(np.random.uniform(0, 1, (3, 3))),
                fa(np.random.uniform(0, 3, (3, 3))),
                fa(1.1),
            )
        return

    res = sr.crps_beta(
        fa(np.random.uniform(0, 1, (3, 3))),
        fa(np.random.uniform(0, 3, (3, 3))),
        fa(1.1),
    )
    assert_inferred(res, backend)
    res_np = np.asarray(res)
    assert res_np.shape == (3, 3)
    assert not np.any(np.isnan(res_np))

    # test exceptions
    with pytest.raises(ValueError):
        sr.crps_beta(fa(0.3), fa(0.7), fa(1.1), lower=fa(1.0), upper=fa(0.0))

    # correctness tests
    res = sr.crps_beta(fa(0.3), fa(0.7), fa(1.1))
    assert_inferred(res, backend)
    assert_close(res, 0.0850102437, backend)

    res = sr.crps_beta(fa(-3.0), fa(0.7), fa(1.1), lower=fa(-5.0), upper=fa(4.0))
    assert_inferred(res, backend)
    assert_close(res, 0.883206751, backend)

    # test when lower and upper are arrays
    res = sr.crps_beta(
        fa(-3.0),
        fa(0.7),
        fa(1.1),
        lower=fa([-5.0, -5.0]),
        upper=fa([4.0, 4.0]),
    )
    assert_inferred(res, backend)
    assert_close(res, np.array([0.883206751, 0.883206751]), backend)


def test_crps_binomial(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    if backend == "torch":
        # betainc has no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_binomial(fa([8, 8]), fa([10, 10]), fa([0.9, 0.9]))
        return

    # test correctness
    res = sr.crps_binomial(fa(8), fa(10), fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 0.6685115, backend)

    res = sr.crps_binomial(fa(-8), fa(10), fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 16.49896, backend)

    res = sr.crps_binomial(fa(18), fa(10), fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 8.498957, backend)

    # large n: a factorial-based comb gave nan here (200! overflows float64).
    # Expected: sum_k (scipy.stats.binom.cdf(k, 200, 0.4) - 1{50 <= k})^2.
    res = sr.crps_binomial(fa(50), fa(200), fa(0.4))
    assert_inferred(res, backend)
    # comb(200, 100) ~ 9e58 does not fit jax's float32 (x64 off), so only the
    # numeric comparison is skipped on jax.
    if backend != "jax":
        assert_close(res, 26.0938367772019, backend)

    # test broadcasting
    ones = np.ones(2)
    k, n, p = 8, 10, 0.9
    expected = np.array([0.6685115, 0.6685115])
    for args in [
        (fa(k * ones), fa(n), fa(p)),
        (fa(k * ones), fa(n * ones), fa(p)),
        (fa(k * ones), fa(n * ones), fa(p * ones)),
        (fa(k), fa(n * ones), fa(p * ones)),
        (fa(k * ones), fa(n), fa(p * ones)),
    ]:
        s = sr.crps_binomial(*args)
        assert_inferred(s, backend)
        assert_close(s, expected, backend)


def test_crps_exponential(backend, to_backend):
    # TODO: add and test exception handling
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    # test correctness
    res = sr.crps_exponential(fa(3), fa(0.7))
    assert_inferred(res, backend)
    assert_close(res, 1.20701837, backend)


def test_crps_exponentialM(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    res = sr.crps_exponentialM(fa(0.3), fa(0.1), fa(0.0), fa(1.0))
    assert_inferred(res, backend)
    assert_close(res, 0.2384728, backend)

    res = sr.crps_exponentialM(fa(0.3), fa(0.1), fa(-2.0), fa(3.0))
    assert_inferred(res, backend)
    assert_close(res, 0.6236187, backend)

    res = sr.crps_exponentialM(fa(-1.2), fa(0.1), fa(-2.0), fa(3.0))
    assert_inferred(res, backend)
    assert_close(res, 0.751013, backend)


def test_crps_exponentialM_does_not_modify_obs(backend, to_backend):
    # #153: the location shift used to be applied in place to the caller's obs
    obs = to_backend(np.asarray([1.0, 2.0]))
    sr.crps_exponentialM(obs, 0.1, 0.5, 1.0)
    np.testing.assert_array_equal(np.asarray(obs), [1.0, 2.0])


def test_crps_2pexponential(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    res = sr.crps_2pexponential(fa(0.3), fa(0.1), fa(4.3), fa(0.0))
    assert_inferred(res, backend)
    assert_close(res, 1.787032, backend)

    res = sr.crps_2pexponential(fa(-20.8), fa(7.1), fa(2.0), fa(-25.4))
    assert_inferred(res, backend)
    assert_close(res, 6.018359, backend)


def test_crps_gamma(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, shape, rate = 0.2, 1.1, 0.7
    expected = 0.6343718

    res = sr.crps_gamma(fa(obs), fa(shape), fa(rate))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    res = sr.crps_gamma(fa(obs), fa(shape), scale=fa(1 / rate))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    with pytest.raises(ValueError):
        sr.crps_gamma(fa(obs), fa(shape), fa(rate), scale=fa(1 / rate))

    with pytest.raises(ValueError):
        sr.crps_gamma(fa(obs), fa(shape))


def test_crps_csg0(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, shape, rate, shift = 0.7, 0.5, 2.0, 0.3
    expected = 0.5411044

    expected_gamma = sr.crps_gamma(fa(obs), fa(shape), fa(rate))
    res_gamma = sr.crps_csg0(fa(obs), shape=fa(shape), rate=fa(rate), shift=fa(0.0))
    assert_inferred(res_gamma, backend)
    assert_close(res_gamma, np.asarray(expected_gamma), backend)

    res = sr.crps_csg0(fa(obs), shape=fa(shape), rate=fa(rate), shift=fa(shift))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    res = sr.crps_csg0(
        fa(obs),
        shape=fa(shape),
        scale=fa(1.0 / rate),
        shift=fa(shift),
    )
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    with pytest.raises(ValueError):
        sr.crps_csg0(
            fa(obs),
            shape=fa(shape),
            rate=fa(rate),
            scale=fa(1.0 / rate),
            shift=fa(shift),
        )

    with pytest.raises(ValueError):
        sr.crps_csg0(fa(obs), shape=fa(shape), shift=fa(shift))


def test_crps_gev(backend, to_backend):
    def fa(x):
        return to_backend(np.full(2, float(x)))

    if backend == "torch":
        # `expi` has no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_gev(fa(0.3), fa(0.0))
        return

    obs, xi = 0.3, 0.0
    res = sr.crps_gev(fa(obs), fa(xi))
    assert_inferred(res, backend)
    assert_close(res, 0.276440963, backend)
    res = sr.crps_gev(fa(obs + 0.1), fa(xi), location=fa(0.1))
    assert_inferred(res, backend)
    assert_close(res, 0.276440963, backend)
    res = sr.crps_gev(fa(obs * 0.9), fa(xi), scale=fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 0.276440963 * 0.9, backend)

    obs, xi = 0.3, 0.7
    res = sr.crps_gev(fa(obs), fa(xi))
    assert_inferred(res, backend)
    assert_close(res, 0.458044365, backend)
    res = sr.crps_gev(fa(obs + 0.1), fa(xi), location=fa(0.1))
    assert_inferred(res, backend)
    assert_close(res, 0.458044365, backend)
    res = sr.crps_gev(fa(obs * 0.9), fa(xi), scale=fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 0.458044365 * 0.9, backend)

    obs, xi = 0.3, -0.7
    res = sr.crps_gev(fa(obs), fa(xi))
    assert_inferred(res, backend)
    assert_close(res, 0.207621488, backend)
    res = sr.crps_gev(fa(obs + 0.1), fa(xi), location=fa(0.1))
    assert_inferred(res, backend)
    assert_close(res, 0.207621488, backend)
    res = sr.crps_gev(fa(obs * 0.9), fa(xi), scale=fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 0.207621488 * 0.9, backend)


def test_crps_gpd(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    res = sr.crps_gpd(fa(0.3), fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 0.6849332, backend)
    res = sr.crps_gpd(fa(-0.3), fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 1.209091, backend)
    res = sr.crps_gpd(fa(0.3), fa(-0.9))
    assert_inferred(res, backend)
    assert_close(res, 0.1338672, backend)
    res = sr.crps_gpd(fa(-0.3), fa(-0.9))
    assert_inferred(res, backend)
    assert_close(res, 0.6448276, backend)

    res = sr.crps_gpd(fa(0.3), fa(1.0))
    assert_inferred(res, backend)
    assert np.isnan(np.asarray(res))
    res = sr.crps_gpd(fa(0.3), fa(1.2))
    assert_inferred(res, backend)
    assert np.isnan(np.asarray(res))
    res = sr.crps_gpd(fa(0.3), fa(0.9), mass=fa(-0.1))
    assert_inferred(res, backend)
    assert np.isnan(np.asarray(res))
    res = sr.crps_gpd(fa(0.3), fa(0.9), mass=fa(1.1))
    assert_inferred(res, backend)
    assert np.isnan(np.asarray(res))

    expected = 0.281636441
    res = sr.crps_gpd(fa(0.3 + 0.1), fa(0.0), location=fa(0.1))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)
    res = sr.crps_gpd(fa(0.3 * 0.9), fa(0.0), scale=fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, expected * 0.9, backend)


def test_crps_gtclogis(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, location, scale, lower, upper, lmass, umass = (
        1.8,
        -3.0,
        3.3,
        -5.0,
        4.7,
        0.1,
        0.15,
    )
    expected = 1.599721
    res = sr.crps_gtclogistic(
        fa(obs),
        fa(location),
        fa(scale),
        fa(lower),
        fa(upper),
        fa(lmass),
        fa(umass),
    )
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_logistic
    res0 = sr.crps_logistic(fa(obs), fa(location), fa(scale))
    res = sr.crps_gtclogistic(fa(obs), fa(location), fa(scale))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)

    # aligns with crps_tlogistic
    res0 = sr.crps_tlogistic(fa(obs), fa(location), fa(scale), fa(lower), fa(upper))
    res = sr.crps_gtclogistic(fa(obs), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)


def test_crps_tlogis(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, location, scale, lower, upper = 4.9, 3.5, 2.3, 0.0, 20.0
    expected = 0.7658979
    res = sr.crps_tlogistic(fa(obs), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_logistic
    res0 = sr.crps_logistic(fa(obs), fa(location), fa(scale))
    res = sr.crps_tlogistic(fa(obs), fa(location), fa(scale))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)


@pytest.mark.parametrize(
    ("score", "tail_factor"),
    [(sr.crps_tlogistic, 2.0), (sr.crps_clogistic, 1.0)],
)
def test_crps_logistic_one_sided(score, tail_factor, backend, to_backend):
    # At the lower bound (the location), the standardised survival function
    # for x > 0 is tail_factor / (1 + exp(x)). Its squared integral is
    # tail_factor**2 * (log(2) - 1/2). Reflection gives the upper-bound case.
    location = to_backend(np.array([0.0, 3.0]))
    scale = to_backend(np.array([1.0, 2.0]))
    lower = to_backend(np.array([0.0, -np.inf]))
    upper = to_backend(np.array([np.inf, 3.0]))

    res = score(location, location, scale, lower, upper)

    expected = np.array([1.0, 2.0]) * tail_factor**2 * (np.log(2) - 0.5)
    assert_inferred(res, backend)
    assert_close(res, expected, backend)


def test_crps_clogis(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, location, scale, lower, upper = -0.9, 0.4, 1.1, 0.0, 1.0
    expected = 1.13237
    res = sr.crps_clogistic(fa(obs), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_logistic
    res0 = sr.crps_logistic(fa(obs), fa(location), fa(scale))
    res = sr.crps_clogistic(fa(obs), fa(location), fa(scale))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)


def test_crps_gtcnormal(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, location, scale, lower, upper, lmass, umass = (
        0.9,
        -2.3,
        4.1,
        -7.3,
        1.7,
        0.0,
        0.21,
    )
    expected = 1.422805
    res = sr.crps_gtcnormal(
        fa(obs),
        fa(location),
        fa(scale),
        fa(lower),
        fa(upper),
        fa(lmass),
        fa(umass),
    )
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_normal
    res0 = sr.crps_normal(fa(obs), fa(location), fa(scale))
    res = sr.crps_gtcnormal(fa(obs), fa(location), fa(scale))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)

    # aligns with crps_tnormal
    res0 = sr.crps_tnormal(fa(obs), fa(location), fa(scale), fa(lower), fa(upper))
    res = sr.crps_gtcnormal(fa(obs), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)


def test_crps_tnormal(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, location, scale, lower, upper = -1.0, 2.9, 2.2, 1.5, 17.3
    expected = 3.982434
    res = sr.crps_tnormal(fa(obs), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_normal
    res0 = sr.crps_normal(fa(obs), fa(location), fa(scale))
    res = sr.crps_tnormal(fa(obs), fa(location), fa(scale))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)


def test_crps_cnormal(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, location, scale, lower, upper = 1.8, 0.4, 1.1, 0.0, 2.0
    expected = 0.8296078
    res = sr.crps_cnormal(fa(obs), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_normal (default unbounded). The infinite-bound arithmetic
    # overflows to NaN in jax's float32; it is correct under float64 (jax x64), so
    # only the numeric comparison is skipped on jax -- inference is still asserted.
    res0 = sr.crps_normal(fa(obs), fa(location), fa(scale))
    res = sr.crps_cnormal(fa(obs), fa(location), fa(scale))
    assert_inferred(res, backend)
    if backend != "jax":
        assert_close(res, np.asarray(res0), backend)


def test_crps_gtct(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    if backend == "torch":
        # betainc/hyp2f1 have no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_gtct(
                fa(0.9),
                fa(20.1),
                fa(-2.3),
                fa(4.1),
                fa(-7.3),
                fa(1.7),
                fa(0.0),
                fa(0.21),
            )
        return

    obs, df, location, scale, lower, upper, lmass, umass = (
        0.9,
        20.1,
        -2.3,
        4.1,
        -7.3,
        1.7,
        0.0,
        0.21,
    )
    expected = 1.423042
    res = sr.crps_gtct(
        fa(obs),
        fa(df),
        fa(location),
        fa(scale),
        fa(lower),
        fa(upper),
        fa(lmass),
        fa(umass),
    )
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_t
    res0 = sr.crps_t(fa(obs), fa(df), fa(location), fa(scale))
    res = sr.crps_gtct(fa(obs), fa(df), fa(location), fa(scale))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)

    # aligns with crps_tt
    res0 = sr.crps_tt(fa(obs), fa(df), fa(location), fa(scale), fa(lower), fa(upper))
    res = sr.crps_gtct(fa(obs), fa(df), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)


def test_crps_tt(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    if backend == "torch":
        # betainc/hyp2f1 have no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_tt(fa(-1.0), fa(2.9), fa(3.1), fa(4.2), fa(1.5), fa(17.3))
        return

    obs, df, location, scale, lower, upper = -1.0, 2.9, 3.1, 4.2, 1.5, 17.3
    expected = 5.084272
    res = sr.crps_tt(fa(obs), fa(df), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_t
    res0 = sr.crps_t(fa(obs), fa(df), fa(location), fa(scale))
    res = sr.crps_tt(fa(obs), fa(df), fa(location), fa(scale))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)


def test_crps_ct(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    if backend == "torch":
        # betainc/hyp2f1 have no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_ct(fa(1.8), fa(5.4), fa(0.4), fa(1.1), fa(0.0), fa(2.0))
        return

    obs, df, location, scale, lower, upper = 1.8, 5.4, 0.4, 1.1, 0.0, 2.0
    expected = 0.8028996
    res = sr.crps_ct(fa(obs), fa(df), fa(location), fa(scale), fa(lower), fa(upper))
    assert_inferred(res, backend)
    assert_close(res, expected, backend)

    # aligns with crps_t
    res0 = sr.crps_t(fa(obs), fa(df), fa(location), fa(scale))
    res = sr.crps_ct(fa(obs), fa(df), fa(location), fa(scale))
    assert_inferred(res, backend)
    assert_close(res, np.asarray(res0), backend)


def test_crps_hypergeometric(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    # test shapes
    res = sr.crps_hypergeometric(fa(5 * np.ones((2, 2))), fa(7), fa(13), fa(12))
    assert_inferred(res, backend)
    assert np.asarray(res).shape == (2, 2)

    res = sr.crps_hypergeometric(fa(5), fa(7 * np.ones((2, 2))), fa(13), fa(12))
    assert_inferred(res, backend)
    assert np.asarray(res).shape == (2, 2)

    res = sr.crps_hypergeometric(fa(5), fa(7), fa(13 * np.ones((2, 2))), fa(12))
    assert_inferred(res, backend)
    assert np.asarray(res).shape == (2, 2)

    # test correctness
    res = sr.crps_hypergeometric(fa(5), fa(7), fa(13), fa(12))
    assert_inferred(res, backend)
    assert_close(res, 0.4469742, backend)

    # test correctness against E|X - y| - E|X - X'| / 2, including more successes
    # than failures (m > n), where the support extends beyond n
    def crps_reference(y, m, n, k):
        x = np.arange(k + 1)
        p = st.hypergeom.pmf(x, m + n, m, k)
        return np.sum(p * np.abs(x - y)) - 0.5 * np.sum(
            np.outer(p, p) * np.abs(x[:, None] - x[None, :])
        )

    cases = [(5, 7, 2, 6), (6, 7, 2, 6), (4, 10, 3, 8), (3, 7, 5, 6), (0, 7, 2, 6)]
    for y, m, n, k in cases:
        res = sr.crps_hypergeometric(fa(y), fa(m), fa(n), fa(k))
        assert_inferred(res, backend)
        assert_close(res, crps_reference(y, m, n, k), backend)

    # array-valued number of draws
    obs, m, n, k = (
        np.array([5, 4, 3]),
        np.array([7, 10, 7]),
        np.array([2, 3, 5]),
        np.array([6, 8, 6]),
    )
    res = sr.crps_hypergeometric(fa(obs), fa(m), fa(n), fa(k))
    assert_inferred(res, backend)
    expected = np.array([crps_reference(*args) for args in zip(obs, m, n, k)])
    assert_close(res, expected, backend)


def test_crps_laplace(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    res = sr.crps_laplace(fa(-3))
    assert_inferred(res, backend)
    assert_close(res, 2.29978707, backend)

    res = sr.crps_laplace(fa(-3 + 0.1), location=fa(0.1))
    assert_inferred(res, backend)
    assert_close(res, 2.29978707, backend)

    res = sr.crps_laplace(fa(-3 * 0.9), scale=fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 0.9 * 2.29978707, backend)


def test_crps_logis(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    res = sr.crps_logistic(fa(17.1), fa(13.8), fa(3.3))
    assert_inferred(res, backend)
    assert_close(res, 2.067527, backend)

    res = sr.crps_logistic(fa(3.1), fa(4.0), fa(0.5))
    assert_inferred(res, backend)
    assert_close(res, 0.5529776, backend)


def test_crps_logistic_tails(backend, to_backend):
    obs = to_backend(np.array([-1000.0, 0.0, 1000.0]))
    res = sr.crps_logistic(obs, 0.0, 1.0)
    assert_inferred(res, backend)
    assert_close(res, [999.0, 2 * np.log(2.0) - 1, 999.0], backend)


def test_crps_loglaplace(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    res = sr.crps_loglaplace(fa(3.0), fa(0.1), fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 1.16202051, backend)


def test_crps_loglogistic(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    if backend == "torch":
        # hyp2f1 has no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_loglogistic(fa(3.0), fa(0.1), fa(0.9))
        return

    # JAX results differ slightly from other backends -> looser atol
    res = sr.crps_loglogistic(fa(3.0), fa(0.1), fa(0.9))
    assert_inferred(res, backend)
    assert_close(res, 1.13295277, backend, atol=1e-4)


def test_crps_lognormal(backend, to_backend):
    obs0 = np.exp(np.random.randn(N))
    mulog = np.log(obs0) + np.random.randn(N) * 0.1
    sigmalog = abs(np.random.randn(N)) * 0.3

    # non-negative values
    res = sr.crps_lognormal(to_backend(obs0), to_backend(mulog), to_backend(sigmalog))
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert not np.any(np.isnan(res))
    assert not np.any(res < 0.0)

    # approx zero when perfect forecast
    mulog = np.log(obs0) + np.random.randn(N) * 1e-6
    sigmalog = abs(np.random.randn(N)) * 1e-6
    res = sr.crps_lognormal(to_backend(obs0), to_backend(mulog), to_backend(sigmalog))
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert not np.any(np.isnan(res))
    assert not np.any(res - 0.0 > 0.0001)


def test_crps_mixnorm(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    obs, m, s, w = 0.3, [0.0, -2.9, 0.9], [0.5, 1.4, 0.7], [1 / 3, 1 / 3, 1 / 3]
    res = sr.crps_mixnorm(fa(obs), fa(m), fa(s), fa(w))
    assert_inferred(res, backend)
    assert_close(res, 0.4510451, backend)

    res0 = sr.crps_mixnorm(fa(obs), fa(m), fa(s))
    assert_inferred(res0, backend)
    assert_close(res, np.asarray(res0), backend)

    w = [0.3, 0.1, 0.6]
    res = sr.crps_mixnorm(fa(obs), fa(m), fa(s), fa(w))
    assert_inferred(res, backend)
    assert_close(res, 0.2354619, backend)

    obs = [-1.6, 0.3]
    m = [[0.0, -2.9], [0.6, 0.0], [-1.1, -2.3]]
    s = [[0.5, 1.7], [1.1, 0.7], [1.4, 1.5]]
    res1 = sr.crps_mixnorm(fa(obs), fa(m), fa(s), m_axis=0)
    assert_inferred(res1, backend)

    m = [[0.0, 0.6, -1.1], [-2.9, 0.0, -2.3]]
    s = [[0.5, 1.1, 1.4], [1.7, 0.7, 1.5]]
    res2 = sr.crps_mixnorm(fa(obs), fa(m), fa(s))
    assert_inferred(res2, backend)
    assert_close(res1, np.asarray(res2), backend)


def test_crps_negbinom(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    if backend == "torch":
        # betainc/hyp2f1 have no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_negbinom(fa(2.0), fa(7.0), fa(0.8))
        return

    # test exceptions
    with pytest.raises(ValueError):
        sr.crps_negbinom(fa(0.3), fa(7.0), fa(0.8), mu=fa(7.3))

    # test correctness
    res = sr.crps_negbinom(fa(2.0), fa(7.0), fa(0.8))
    assert_inferred(res, backend)
    assert_close(res, 0.3834322, backend)

    res = sr.crps_negbinom(fa(1.5), fa(2.0), fa(0.5))
    assert_inferred(res, backend)
    assert_close(res, 0.462963, backend)

    # large-magnitude case: overflows to NaN in jax's float32 but is correct under
    # float64 (jax x64), so only the numeric comparison is skipped on jax.
    res = sr.crps_negbinom(fa(-1.0), fa(17.0), fa(0.1))
    assert_inferred(res, backend)
    if backend != "jax":
        assert_close(res, 132.0942, backend)

    res = sr.crps_negbinom(fa(2.3), fa(11.0), mu=fa(7.3))
    assert_inferred(res, backend)
    assert_close(res, 3.149218, backend)


def test_crps_normal(backend, to_backend):
    obs0 = np.random.randn(N)
    mu = obs0 + np.random.randn(N) * 0.1
    sigma = abs(np.random.randn(N)) * 0.3

    # non-negative values
    res = sr.crps_normal(to_backend(obs0), to_backend(mu), to_backend(sigma))
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert not np.any(np.isnan(res))
    assert not np.any(res < 0.0)

    # approx zero when perfect forecast
    mu = obs0 + np.random.randn(N) * 1e-6
    sigma = abs(np.random.randn(N)) * 1e-6
    res = sr.crps_normal(to_backend(obs0), to_backend(mu), to_backend(sigma))
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert not np.any(np.isnan(res))
    assert not np.any(res - 0.0 > 0.0001)


@pytest.mark.parametrize("python_params", [False, True])
def test_crps_2pnormal_float32(backend, to_backend_float32, python_params):
    obs = np.array([-0.7, 0.3, 1.2])
    params = (obs, 0.8, 1.2, 0.1)
    args = [to_backend_float32(x) for x in params]
    if python_params:
        args[1:] = params[1:]
    res = sr.crps_2pnormal(*args)
    assert_inferred(res, backend)
    assert res.dtype == args[0].dtype
    assert_close(res, sr.crps_2pnormal(*params), backend)


def test_crps_2pnormal_python_floats():
    obs = np.array([0.3], dtype=np.float32)
    scale = np.array([[1.0], [2.0]], dtype=np.float32)
    res = sr.crps_2pnormal(obs, scale, 1e8, 0.1)
    assert res.dtype == np.float32
    assert np.isfinite(res).all()
    expected = sr.crps_2pnormal(
        obs.astype(np.float64), scale.astype(np.float64), 1e8, 0.1
    )
    np.testing.assert_allclose(res, expected, rtol=1e-5)
    assert sr.crps_2pnormal(obs, scale, np.float64(1.2), 0.1).dtype == np.float64


def test_crps_2pnormal_float16_asymmetric_scales():
    args = [np.array([x], dtype=np.float16) for x in (0.3, 0.005, 0.6, 0.1)]
    expected = sr.crps_2pnormal(*(x.astype(np.float64) for x in args))
    np.testing.assert_allclose(sr.crps_2pnormal(*args), expected, rtol=1e-3)


def test_crps_2pnormal(backend, to_backend):
    obs0 = np.random.randn(N)
    mu = obs0 + np.random.randn(N) * 0.1
    sigma1 = abs(np.random.randn(N)) * 0.3
    sigma2 = abs(np.random.randn(N)) * 0.2

    res = sr.crps_2pnormal(
        to_backend(obs0),
        to_backend(sigma1),
        to_backend(sigma2),
        to_backend(mu),
    )
    assert_inferred(res, backend)
    res = np.asarray(res)
    assert not np.any(np.isnan(res))
    assert not np.any(res < 0.0)


def test_crps_poisson(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    res = sr.crps_poisson(fa(1.0), fa(3.0))
    assert_inferred(res, backend)
    assert_close(res, 1.143447, backend)

    res = sr.crps_poisson(fa(1.5), fa(2.3))
    assert_inferred(res, backend)
    assert_close(res, 0.5001159, backend)

    res = sr.crps_poisson(fa(-1.0), fa(1.5))
    assert_inferred(res, backend)
    assert_close(res, 1.840259, backend)


def test_crps_t(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    if backend == "torch":
        # betainc has no native torch implementation
        with pytest.raises(NotImplementedError):
            sr.crps_t(fa(11.1), fa(5.2), fa(13.8), fa(2.3))
        return

    res = sr.crps_t(fa(11.1), fa(5.2), fa(13.8), fa(2.3))
    assert_inferred(res, backend)
    assert_close(res, 1.658226, backend)

    res = sr.crps_t(fa(0.7), fa(4.0))
    assert_inferred(res, backend)
    assert_close(res, 0.4387929, backend)


def test_crps_uniform(backend, to_backend):
    def fa(x):
        return to_backend(np.asarray(x, dtype=float))

    res = sr.crps_uniform(fa(0.3), fa(-1.0), fa(2.1), fa(0.3), fa(0.1))
    assert_inferred(res, backend)
    assert_close(res, 0.3960968, backend)

    res = sr.crps_uniform(fa(-17.9), fa(-15.2), fa(-8.7), fa(0.2))
    assert_inferred(res, backend)
    assert_close(res, 4.086667, backend)

    res = sr.crps_uniform(fa(2.2), fa(0.1), fa(3.1))
    assert_inferred(res, backend)
    assert_close(res, 0.37, backend)


def test_crps_ensemble_legacy_backend_string_deprecated():
    obs = np.random.randn(N)
    fct = np.random.randn(N, ENSEMBLE_SIZE)
    with pytest.warns(DeprecationWarning):
        sr.crps_ensemble(obs, fct, backend="numpy")


def test_crps_ensemble_grad_jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    obs = jnp.asarray(np.random.randn(N))
    fct = jnp.asarray(np.random.randn(N, ENSEMBLE_SIZE))
    g = jax.grad(lambda f: sr.crps_ensemble(obs, f).sum())(fct)
    assert jnp.all(jnp.isfinite(g))


def test_crps_normal_grad_torch():
    torch = pytest.importorskip("torch")
    obs = torch.tensor([0.2], dtype=torch.float64)
    mu = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    sigma = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    sr.crps_normal(obs, mu, sigma).sum().backward()
    assert torch.isfinite(mu.grad).all() and torch.isfinite(sigma.grad).all()


def test_crps_ensemble_akr_circperm_ens_w_known_value(backend, to_backend):
    """Weighted akr_circperm pairs member i with (i + M // 2) % M and uses w_i (#149).

    M = 3, partners [1, 2, 0]:
    sum_i w_i |x_i - y| = 0.5 * 0.2 + 0.3 * 0.7 + 0.2 * 0.9 = 0.49,
    sum_i w_i |x_i - x_sigma(i)| = 0.5 * 0.5 + 0.3 * 1.6 + 0.2 * 1.1 = 0.95,
    so CRPS = 0.49 - 0.5 * 0.95 = 0.015 (pairing with i - 1 instead gives -0.02).
    """
    obs = to_backend(np.array([0.3]))
    fct = to_backend(np.array([[0.1, -0.4, 1.2]]))
    ens_w = to_backend(np.array([[0.5, 0.3, 0.2]]))
    res = sr.crps_ensemble(obs, fct, ens_w=ens_w, estimator="akr_circperm")
    assert_inferred(res, backend)
    assert_close(res, [0.015], backend)


def test_crps_quantile_float32_data_float64_alpha(paths_agree):
    # the numba path follows the array path's promotion (float64 here)
    rng = np.random.default_rng(3)
    obs = rng.normal(size=N).astype("f4")
    fct = np.sort(rng.normal(size=(N, 7)), axis=-1).astype("f4")
    alpha = np.linspace(0.1, 0.9, 7)
    res_numba, res_numpy = paths_agree(sr.crps_quantile, obs, fct, alpha, rtol=1e-7)
    assert res_numba.dtype == res_numpy.dtype == np.float64


@pytest.mark.parametrize(
    "fn,obs,args",
    [
        (sr.crps_normal, [0.3, 1.2], (0.0, 1.0)),
        (sr.crps_beta, [0.3, 0.7], (2.0, 3.0)),
        (sr.crps_exponential, [0.3, 1.2], (1.5,)),
        (sr.crps_poisson, [0.0, 2.0], (1.5,)),
        (sr.crps_loglaplace, [0.3, 1.2], (0.0, 0.5)),
        (sr.crps_binomial, [1.0, 3.0], (5.0, 0.4)),
        (sr.crps_hypergeometric, [1.0, 2.0], (5.0, 4.0, 3.0)),
    ],
    ids=lambda x: x.__name__ if callable(x) else None,
)
def test_closed_form_crps_keeps_float32(fn, obs, args):
    """float32 data with Python-scalar parameters returns float32, matching float64 (#145)."""
    res32 = fn(np.array(obs, dtype=np.float32), *args)
    res64 = fn(np.array(obs, dtype=np.float64), *args)
    assert res32.dtype == np.float32
    assert res64.dtype == np.float64
    np.testing.assert_allclose(res32, res64, rtol=1e-5)
