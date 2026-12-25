import numpy as np
import pytest
import scoringrules as sr

from .conftest import assert_inferred


def reference(y, x):
    x = np.asarray(x, dtype=np.longdouble)
    y = np.longdouble(y)
    spread = np.mean(np.abs(x[:, None] - x[None, :]))
    return float(np.mean(np.abs(x - y)) / spread + np.log(spread) / 2)


def test_scrps_reference(backend, to_backend):
    rng = np.random.default_rng(2009)
    for n in [2, 3, 7, 16, 97]:
        x = rng.integers(-512, 513, size=(50, n)) / 128
        y = rng.integers(-512, 513, size=50) / 128
        # Keep all affine inputs exactly representable on float32 JAX.
        x[:, 0] = x[:, 1] - 1 / 128
        expected = np.array([reference(a, b) for a, b in zip(y, x)])
        actual = sr.scrps_ensemble(to_backend(y), to_backend(x))
        assert_inferred(actual, backend)
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)
        np.testing.assert_allclose(
            sr.scrps_ensemble(to_backend(y), to_backend(x.T), 0),
            expected,
            atol=3e-6,
            rtol=3e-6,
        )
        np.testing.assert_allclose(
            sr.scrps_ensemble(to_backend(-4 * y + 9), to_backend(-4 * x + 9)),
            expected + np.log(4) / 2,
            atol=3e-6,
            rtol=3e-6,
        )
        np.testing.assert_allclose(
            sr.scrps_ensemble(to_backend(y), to_backend(x[:, ::-1].copy())),
            expected,
            atol=3e-6,
            rtol=3e-6,
        )


def test_scrps_invalid(backend, to_backend):
    for xs, ys in [
        ([1.0, 1.0], 1.0),
        ([1.0, np.nan], 1.0),
        ([1.0, np.inf], 1.0),
        ([1.0, 2.0], np.nan),
    ]:
        assert np.isnan(np.asarray(sr.scrps_ensemble(to_backend(ys), to_backend(xs))))
    for xs in [[], [1.0]]:
        with pytest.raises(ValueError):
            sr.scrps_ensemble(to_backend(1.0), to_backend(xs))


def test_scrps_large(backend, to_backend):
    x = np.array([-1e37, 0.0, 1e37])
    y = 5e36
    np.testing.assert_allclose(
        sr.scrps_ensemble(to_backend(y), to_backend(x)), reference(y, x), rtol=2e-6
    )


def test_scrps_float32_extremes(backend, to_backend_float32):
    for x, y in [
        ([-3e38, 0, 3e38], 2e38),
        ([3e38, 3e38, 2.9999998e38], 2.9999998e38),
        ([-2e-38, 0, 3e-38], 2e-38),
        ([1, 1, 2, 3, 3], 2),
    ]:
        x = np.asarray(x, dtype=np.float32)
        y = np.float32(y)
        np.testing.assert_allclose(
            sr.scrps_ensemble(to_backend_float32(y), to_backend_float32(x)),
            reference(y, x),
            rtol=3e-6,
            atol=3e-6,
        )


def test_scrps_orientation(backend, to_backend):
    # The distribution supported at -1 and +1 is exactly represented by
    # the matching forecast; a different scale is worse in expectation.
    y = to_backend(np.array([-1.0, 1.0]))
    correct = to_backend(np.array([[-1.0, 1.0], [-1.0, 1.0]]))
    for c in [0.5, 2.0, 100.0]:
        assert np.mean(np.asarray(sr.scrps_ensemble(y, correct))) < np.mean(
            np.asarray(sr.scrps_ensemble(y, correct * c))
        )


def test_scrps_shape(backend, to_backend):
    x = to_backend(np.arange(24.0).reshape(2, 3, 4))
    y = to_backend(np.ones((2, 4)))
    np.testing.assert_allclose(
        sr.scrps_ensemble(y, x, m_axis=-2),
        sr.scrps_ensemble(y, x, m_axis=1),
    )
    with pytest.raises(ValueError, match="axis"):
        sr.scrps_ensemble(y, x, m_axis=3)
    with pytest.raises(ValueError):
        sr.scrps_ensemble(y, x, m_axis=-1)
    with pytest.raises(ValueError):
        sr.scrps_ensemble(to_backend(1.0), to_backend(2.0))


def test_scrps_differentiation(backend, to_backend):
    x = to_backend([0.0, 1.0, 3.0])
    y = to_backend(0.2)
    if backend == "jax":
        import jax

        g = jax.grad(lambda t: sr.scrps_ensemble(y, t))(x)
        np.testing.assert_allclose(
            jax.jit(sr.scrps_ensemble)(y, x), reference(0.2, [0, 1, 3]), rtol=2e-6
        )
    elif backend == "torch":
        x.requires_grad_()
        sr.scrps_ensemble(y, x).backward()
        g = x.grad
    else:
        pytest.skip("autodiff available only for JAX and Torch")
    eps = 1e-3
    x_ref = np.asarray([0.0, 1.0, 3.0])
    fd = [
        (reference(0.2, x_ref + eps * v) - reference(0.2, x_ref - eps * v)) / (2 * eps)
        for v in np.eye(3)
    ]
    np.testing.assert_allclose(g, fd, rtol=3e-5, atol=3e-5)


@pytest.mark.parametrize(
    "dtype, obs, expected",
    [
        (np.float32, 1e-29, 1.4272476972318667e16),
        (np.float64, 1e-300, 4.048045066146212e23),
    ],
)
def test_scrps_subnormal_spread_with_distant_observation(dtype, obs, expected):
    x = np.array([0, np.nextafter(dtype(0), dtype(1))], dtype=dtype)
    y = dtype(obs)
    np.testing.assert_allclose(sr.scrps_ensemble(y, x), expected, rtol=3e-6)


def test_scrps_small_normal_adjacency(backend, to_backend_float32):
    y = np.float32(1e-36)
    x = np.array([y, np.nextafter(y, np.float32(np.inf))], dtype=np.float32)
    np.testing.assert_allclose(
        sr.scrps_ensemble(to_backend_float32(y), to_backend_float32(x)),
        -48.90659700031606,
        rtol=3e-6,
    )


def test_scrps_small_normal_float64_torch():
    torch = pytest.importorskip("torch")
    y = np.float64(1e-300)
    x = np.array([y, np.nextafter(y, np.inf)], dtype=np.float64)
    expected = reference(y, x)
    result = sr.scrps_ensemble(torch.tensor(y), torch.tensor(x))
    np.testing.assert_allclose(np.asarray(result), expected, rtol=3e-6)


def cutoff_crossing(dtype):
    m = 3
    fi = np.finfo(dtype)
    cutoff = dtype(fi.tiny * max(4, m) / fi.eps)
    x = np.full(m, np.nextafter(cutoff, dtype(0)), dtype=dtype)
    x[0] = -x[0]
    return cutoff, x


def test_scrps_mixed_scale_cutoff_float32(backend, to_backend_float32):
    y, x = cutoff_crossing(np.float32)
    np.testing.assert_allclose(
        sr.scrps_ensemble(to_backend_float32(y), to_backend_float32(x)),
        -34.31282409885252,
        rtol=3e-6,
    )


def test_scrps_mixed_scale_cutoff_float64_jax():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    y, x = cutoff_crossing(np.float64)
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        np.testing.assert_allclose(
            sr.scrps_ensemble(jnp.asarray(y), jnp.asarray(x)),
            -334.79212690884174,
            rtol=3e-6,
        )
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize(
    "dtype, obs, expected",
    [
        (np.float32, 1e-29, 1.4272476972318667e16),
        (np.float64, 1e-300, 4.048045066146212e23),
    ],
)
def test_scrps_subnormal_spread_torch(dtype, obs, expected):
    torch = pytest.importorskip("torch")
    x = np.array([0, np.nextafter(dtype(0), dtype(1))], dtype=dtype)
    result = sr.scrps_ensemble(torch.tensor(dtype(obs)), torch.tensor(x))
    np.testing.assert_allclose(np.asarray(result), expected, rtol=3e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scrps_subnormal_spread_with_larger_observation(
    backend, to_backend, to_backend_float32, dtype
):
    info = np.finfo(dtype)
    gap = info.smallest_subnormal
    obs = dtype(8 * info.tiny)
    members = np.array([0, gap], dtype=dtype)
    # The empirical spread is gap / 2, below the smallest positive value.
    # Evaluate the ratio and logarithm without rounding that spread to zero.
    expected = (
        2 * (float(obs) / float(gap)) - 1 + 0.5 * (np.log(float(gap)) - np.log(2))
    )
    convert = to_backend_float32 if dtype == np.float32 else to_backend
    x = convert(members)
    if not bool(x[1] > 0):
        pytest.skip("Backend cannot distinguish the smallest subnormal from zero")
    actual = sr.scrps_ensemble(convert(np.asarray(obs)), x)
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=5 * info.eps)


@pytest.mark.parametrize("m", [3, 16, 64, 256])
def test_scrps_normal_values_at_scaling_cutoff(backend, to_backend_float32, m):
    dtype = np.float32
    info = np.finfo(dtype)
    y = dtype(info.tiny * max(4, m) / info.eps)
    x = np.full(m, y, dtype=dtype)
    x[0] = np.nextafter(y, dtype(0))
    np.testing.assert_allclose(
        sr.scrps_ensemble(to_backend_float32(y), to_backend_float32(x)),
        reference(y, x),
        rtol=3e-6,
    )


@pytest.mark.parametrize("m", [3, 16, 64, 256])
def test_scrps_normal_float64_at_scaling_cutoff_jax(m):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    dtype = np.float64
    info = np.finfo(dtype)
    y = dtype(info.tiny * max(4, m) / info.eps)
    x = np.full(m, y, dtype=dtype)
    x[0] = np.nextafter(y, dtype(0))
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        np.testing.assert_allclose(
            sr.scrps_ensemble(jnp.asarray(y), jnp.asarray(x)),
            reference(y, x),
            rtol=3e-6,
        )
    finally:
        jax.config.update("jax_enable_x64", previous)
