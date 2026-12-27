import typing as tp

from scoringrules._dispatch import resolve_backend_arg
from scoringrules.backend import get_namespace
from scoringrules.core import logarithmic
from scoringrules.core.utils import asarray_matching, univariate_array_check

if tp.TYPE_CHECKING:
    from scoringrules.core.typing import Array, ArrayLike, Backend


def logs_ensemble(
    obs: "ArrayLike",
    fct: "Array",
    m_axis: int = -1,
    *,
    bw: "ArrayLike" = None,
    backend: "Backend" = None,
) -> "Array":
    r"""Estimate the Logarithmic score for a finite ensemble via kernel density estimation.

    Gaussian kernel density estimation is used to convert the finite ensemble to a
    mixture of normal distributions, with the component distributions centred at each
    ensemble member, with scale equal to the bandwidth parameter 'bw'.

    The log score for the ensemble forecast is then the log score for the mixture of
    normal distributions.

    Parameters
    ----------
    obs : array_like
        The observed values.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the last axis.
    m_axis : int
        The axis corresponding to the ensemble. Default is the last axis.
    bw : array_like
        The bandwidth parameter for each forecast ensemble. If not given, estimated using
        Silverman's rule of thumb.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between the forecast ensemble and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_ensemble(obs, pred)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, fct, bw)
    obs, fct, bw = asarray_matching(obs, fct, bw, xp=xp)
    obs, fct = univariate_array_check(obs, fct, m_axis, xp=xp)
    bw = _ensemble_bw(fct, bw, xp=xp)

    M = fct.shape[-1]  # number of ensemble members
    w = xp.ones(fct.shape, dtype=xp.float_dtype(fct), device=xp.device(fct)) / M

    return logarithmic.mixnorm(obs, fct, bw, w, xp=xp)


def _ensemble_bw(fct: "Array", bw: "Array | None", *, xp) -> "Array":
    """Kernel bandwidth for every ensemble member, of shape ``fct.shape``.

    ``bw`` is one bandwidth per forecast (broadcast over the members). If not
    given, it is estimated with Silverman's rule of thumb. A given ``bw`` is
    already an array (``asarray_matching`` in the callers).
    """
    M = fct.shape[-1]  # number of ensemble members
    if bw is None:
        sigmahat = xp.std(fct, axis=-1, correction=1)
        q75 = xp.quantile(fct, 0.75, axis=-1)
        q25 = xp.quantile(fct, 0.25, axis=-1)
        iqr = q75 - q25
        bw = 1.06 * xp.minimum(sigmahat, iqr / 1.34) * (M ** (-1 / 5))
    return xp.broadcast_to(bw[..., None], (*bw.shape, M))


def clogs_ensemble(
    obs: "ArrayLike",
    fct: "Array",
    a: "ArrayLike" = float("-inf"),
    b: "ArrayLike" = float("inf"),
    m_axis: int = -1,
    *,
    bw: "ArrayLike" = None,
    cens: bool = True,
    backend: "Backend" = None,
) -> "Array":
    r"""Estimate the conditional and censored likelihood score for an ensemble forecast.

    The conditional and censored likelihood scores are introduced by
    [Diks et al. (2011)](https://doi.org/10.1016/j.jeconom.2011.04.001):

    The weight function is an indicator function of the form :math:`w(z) = 1\{a < z < b\}`.

    The ensemble forecast is converted to a mixture of normal distributions using Gaussian
    kernel density estimation. The score is then calculated for this smoothed distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the last axis.
    a : array_like
        The lower bound in the weight function, scalar or broadcastable to ``obs``.
    b : array_like
        The upper bound in the weight function, scalar or broadcastable to ``obs``.
    m_axis : int
        The axis corresponding to the ensemble. Default is the last axis.
    bw : array_like
        The bandwidth parameter for each forecast ensemble. If not given, estimated using
        Silverman's rule of thumb.
    cens : Boolean
        Boolean specifying whether to return the conditional ('cens = False') or the censored
        likelihood score ('cens = True').
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The CoLS or CeLS between the forecast ensemble and obs for the chosen weight parameters.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.clogs_ensemble(obs, pred, -1.0, 1.0)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, fct, a, b, bw)
    obs, fct, a, b, bw = asarray_matching(obs, fct, a, b, bw, xp=xp)
    obs, fct = univariate_array_check(obs, fct, m_axis, xp=xp)
    bw = _ensemble_bw(fct, bw, xp=xp)

    return logarithmic.clogs_ensemble(
        obs,
        fct,
        a=a,
        b=b,
        bw=bw,
        cens=cens,
        xp=xp,
    )


def logs_beta(
    obs: "ArrayLike",
    a: "ArrayLike",
    b: "ArrayLike",
    lower: "ArrayLike" = 0.0,
    upper: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the beta distribution.

    This score is equivalent to the negative log likelihood of the beta distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    a : array_like
        First shape parameter of the forecast beta distribution.
    b : array_like
        Second shape parameter of the forecast beta distribution.
    lower : array_like
        Lower bound of the forecast beta distribution.
    upper : array_like
        Upper bound of the forecast beta distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between Beta(a, b) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_beta(0.3, 0.7, 1.1)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, a, b, lower, upper)
    obs, a, b, lower, upper = asarray_matching(obs, a, b, lower, upper, xp=xp)
    return logarithmic.beta(obs, a, b, lower, upper, xp=xp)


def logs_binomial(
    obs: "ArrayLike",
    n: "ArrayLike",
    prob: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the binomial distribution.

    This score is equivalent to the negative log likelihood of the binomial distribution

    Parameters
    ----------
    obs : array_like
        The observed values.
    n : array_like
        Size parameter of the forecast binomial distribution as an integer or array of integers.
    prob : array_like
        Probability parameter of the forecast binomial distribution as a float or array of floats.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between Binomial(n, prob) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_binomial(4, 10, 0.5)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, n, prob)
    obs, n, prob = asarray_matching(obs, n, prob, xp=xp)
    return logarithmic.binomial(obs, n, prob, xp=xp)


def logs_exponential(
    obs: "ArrayLike",
    rate: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the exponential distribution.

    This score is equivalent to the negative log likelihood of the exponential distribution

    Parameters
    ----------
    obs : array_like
        The observed values.
    rate : array_like
        Rate parameter of the forecast exponential distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between Exp(rate) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_exponential(0.8, 3.0)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, rate)
    obs, rate = asarray_matching(obs, rate, xp=xp)
    return logarithmic.exponential(obs, rate, xp=xp)


def logs_exponential2(
    obs: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the exponential distribution with location and scale parameters.

    This score is equivalent to the negative log likelihood of the exponential distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    location : array_like
        Location parameter of the forecast exponential distribution.
    scale : array_like
        Scale parameter of the forecast exponential distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between obs and Exp2(location, scale).

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_exponential2(0.2, 0.0, 1.0)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale)
    obs, location, scale = asarray_matching(obs, location, scale, xp=xp)
    return logarithmic.exponential2(obs, location, scale, xp=xp)


def logs_2pexponential(
    obs: "ArrayLike",
    scale1: "ArrayLike",
    scale2: "ArrayLike",
    location: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the two-piece exponential distribution.

    This score is equivalent to the negative log likelihood of the two-piece exponential distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    scale1 : array_like
        First scale parameter of the forecast two-piece exponential distribution.
    scale2 : array_like
        Second scale parameter of the forecast two-piece exponential distribution.
    location : array_like
        Location parameter of the forecast two-piece exponential distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between 2pExp(sigma1, sigma2, location) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_2pexponential(0.8, 3.0, 1.4, 0.0)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, scale1, scale2, location)
    obs, scale1, scale2, location = asarray_matching(
        obs, scale1, scale2, location, xp=xp
    )
    return logarithmic.twopexponential(obs, scale1, scale2, location, xp=xp)


def logs_gamma(
    obs: "ArrayLike",
    shape: "ArrayLike",
    rate: "ArrayLike | None" = None,
    *,
    scale: "ArrayLike | None" = None,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the gamma distribution.

    This score is equivalent to the negative log likelihood of the gamma distribution

    Parameters
    ----------
    obs : array_like
        The observed values.
    shape : array_like
        Shape parameter of the forecast gamma distribution.
    rate : array_like
        Rate parameter of the forecast gamma distribution.
    scale : array_like
        Scale parameter of the forecast gamma distribution, where `scale = 1 / rate`.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between obs and Gamma(shape, rate).

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_gamma(0.2, 1.1, 0.1)

    Raises
    ------
    ValueError
        If both `rate` and `scale` are provided, or if neither is provided.
    """
    if (scale is None and rate is None) or (scale is not None and rate is not None):
        raise ValueError(
            "Either `rate` or `scale` must be provided, but not both or neither."
        )

    if rate is None:
        rate = 1.0 / scale

    resolve_backend_arg(backend)
    xp = get_namespace(obs, shape, rate, scale)
    obs, shape, rate = asarray_matching(obs, shape, rate, xp=xp)
    return logarithmic.gamma(obs, shape, rate, xp=xp)


def logs_gev(
    obs: "ArrayLike",
    shape: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the generalised extreme value (GEV) distribution.

    This score is equivalent to the negative log likelihood of the GEV distribution

    Parameters
    ----------
    obs : array_like
        The observed values.
    shape : array_like
        Shape parameter of the forecast GEV distribution.
    location : array_like
        Location parameter of the forecast GEV distribution.
    scale : array_like
        Scale parameter of the forecast GEV distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between obs and GEV(shape, location, scale).

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_gev(0.3, 0.1)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, shape, location, scale)
    obs, shape, location, scale = asarray_matching(obs, shape, location, scale, xp=xp)
    return logarithmic.gev(obs, shape, location, scale, xp=xp)


def logs_gpd(
    obs: "ArrayLike",
    shape: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the generalised Pareto distribution (GPD).

    This score is equivalent to the negative log likelihood of the GPD


    Parameters
    ----------
    obs : array_like
        The observed values.
    shape : array_like
        Shape parameter of the forecast GPD distribution.
    location : array_like
        Location parameter of the forecast GPD distribution.
    scale : array_like
        Scale parameter of the forecast GPD distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between obs and GPD(shape, location, scale).

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_gpd(0.3, 0.9)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, shape, location, scale)
    obs, shape, location, scale = asarray_matching(obs, shape, location, scale, xp=xp)
    return logarithmic.gpd(obs, shape, location, scale, xp=xp)


def logs_hypergeometric(
    obs: "ArrayLike",
    m: "ArrayLike",
    n: "ArrayLike",
    k: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the hypergeometric distribution.

    This score is equivalent to the negative log likelihood of the hypergeometric distribution

    Parameters
    ----------
    obs : array_like
        The observed values.
    m : array_like
        Number of success states in the population.
    n : array_like
        Number of failure states in the population.
    k : array_like
        Number of draws, without replacement. Must be in 0, 1, ..., m + n.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between obs and Hypergeometric(m, n, k).

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_hypergeometric(5, 7, 13, 12)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, m, n, k)
    obs, m, n, k = asarray_matching(obs, m, n, k, xp=xp)
    return logarithmic.hypergeometric(obs, m, n, k, xp=xp)


def logs_laplace(
    obs: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the Laplace distribution.

    This score is equivalent to the negative log likelihood of the Laplace distribution


    Parameters
    ----------
    obs : array_like
        Observed values.
    location : array_like
        Location parameter of the forecast laplace distribution.
    scale : array_like
        Scale parameter of the forecast laplace distribution.
        The LS between obs and Laplace(location, scale).
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between obs and Laplace(location, scale).

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_laplace(0.3, 0.1, 0.2)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale)
    obs, location, scale = asarray_matching(obs, location, scale, xp=xp)
    return logarithmic.laplace(obs, location, scale, xp=xp)


def logs_loglaplace(
    obs: "ArrayLike",
    locationlog: "ArrayLike",
    scalelog: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the log-Laplace distribution.

    This score is equivalent to the negative log likelihood of the log-Laplace distribution

    Parameters
    ----------
    obs : array_like
        Observed values.
    locationlog : array_like
        Location parameter of the forecast log-laplace distribution.
    scalelog : array_like
        Scale parameter of the forecast log-laplace distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between obs and Loglaplace(locationlog, scalelog).

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_loglaplace(3.0, 0.1, 0.9)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, locationlog, scalelog)
    obs, locationlog, scalelog = asarray_matching(obs, locationlog, scalelog, xp=xp)
    return logarithmic.loglaplace(obs, locationlog, scalelog, xp=xp)


def logs_logistic(
    obs: "ArrayLike",
    mu: "ArrayLike",
    sigma: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the logistic distribution.

    This score is equivalent to the negative log likelihood of the logistic distribution

    Parameters
    ----------
    obs : array_like
        Observed values.
    mu : array_like
        Location parameter of the forecast logistic distribution.
    sigma : array_like
        Scale parameter of the forecast logistic distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS for the Logistic(mu, sigma) forecasts given the observations.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_logistic(0.0, 0.4, 0.1)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mu, sigma)
    obs, mu, sigma = asarray_matching(obs, mu, sigma, xp=xp)
    return logarithmic.logistic(obs, mu, sigma, xp=xp)


def logs_loglogistic(
    obs: "ArrayLike",
    mulog: "ArrayLike",
    sigmalog: "ArrayLike",
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the log-logistic distribution.

    This score is equivalent to the negative log likelihood of the log-logistic distribution

    Parameters
    ----------
    obs : array_like
        The observed values.
    mulog : array_like
        Location parameter of the log-logistic distribution.
    sigmalog : array_like
        Scale parameter of the log-logistic distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between obs and Loglogis(mulog, sigmalog).

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_loglogistic(3.0, 0.1, 0.9)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mulog, sigmalog)
    obs, mulog, sigmalog = asarray_matching(obs, mulog, sigmalog, xp=xp)
    return logarithmic.loglogistic(obs, mulog, sigmalog, xp=xp)


def logs_lognormal(
    obs: "ArrayLike",
    mulog: "ArrayLike",
    sigmalog: "ArrayLike",
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the log-normal distribution.

    This score is equivalent to the negative log likelihood of the log-normal distribution

    The score is evaluated directly in log space to avoid density underflow
    for observations far into either tail.

    Parameters
    ----------
    obs : array_like
        The observed values.
    mulog : array_like
        Mean of the normal underlying distribution.
    sigmalog : array_like
        Standard deviation of the underlying normal distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between Lognormal(mu, sigma) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_lognormal(0.0, 0.4, 0.1)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mulog, sigmalog)
    obs, mulog, sigmalog = asarray_matching(obs, mulog, sigmalog, xp=xp)
    return logarithmic.lognormal(obs, mulog, sigmalog, xp=xp)


def logs_mixnorm(
    obs: "ArrayLike",
    m: "ArrayLike",
    s: "ArrayLike",
    w: "ArrayLike" = None,
    mc_axis: "ArrayLike" = -1,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score for a mixture of normal distributions.

    This score is equivalent to the negative log likelihood of the normal mixture distribution

    Parameters
    ----------
    obs : array_like
        The observed values.
    m : array_like
        Means of the component normal distributions.
    s : array_like
        Standard deviations of the component normal distributions.
    w : array_like
        Non-negative weights assigned to each component.
    mc_axis : int
        The axis corresponding to the mixture components. Default is the last axis.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between MixNormal(m, s) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_mixnormal(0.0, [0.1, -0.3, 1.0], [0.4, 2.1, 0.7], [0.1, 0.2, 0.7])
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, m, s, w)
    obs, m, s, w = asarray_matching(obs, m, s, w, xp=xp)

    if w is None:
        M: int = m.shape[mc_axis]
        w = xp.ones(m.shape, dtype=xp.float_dtype(m), device=xp.device(m)) / M

    if mc_axis != -1:
        m = xp.moveaxis(m, mc_axis, -1)
        s = xp.moveaxis(s, mc_axis, -1)
        w = xp.moveaxis(w, mc_axis, -1)

    return logarithmic.mixnorm(obs, m, s, w, xp=xp)


def logs_negbinom(
    obs: "ArrayLike",
    n: "ArrayLike",
    prob: "ArrayLike | None" = None,
    *,
    mu: "ArrayLike | None" = None,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the negative binomial distribution.

    This score is equivalent to the negative log likelihood of the negative binomial distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    n : array_like
        Size parameter of the forecast negative binomial distribution.
    prob : array_like
        Probability parameter of the forecast negative binomial distribution.
    mu : array_like
        Mean of the forecast negative binomial distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between NegBinomial(n, prob) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_negbinom(2, 5, 0.5)

    Raises
    ------
    ValueError
        If both `prob` and `mu` are provided, or if neither is provided.
    """
    if (prob is None and mu is None) or (prob is not None and mu is not None):
        raise ValueError(
            "Either `prob` or `mu` must be provided, but not both or neither."
        )

    if prob is None:
        prob = n / (n + mu)

    resolve_backend_arg(backend)
    xp = get_namespace(obs, n, prob, mu)
    obs, n, prob = asarray_matching(obs, n, prob, xp=xp)
    return logarithmic.negbinom(obs, n, prob, xp=xp)


def logs_normal(
    obs: "ArrayLike",
    mu: "ArrayLike",
    sigma: "ArrayLike",
    *,
    negative: bool = True,
    backend: "Backend" = None,
) -> "Array":
    r"""Compute the logarithmic score (LS) for the normal distribution.

    This score is equivalent to the (negative) log likelihood (if `negative = True`)

    The score is evaluated directly in log space to avoid density underflow
    for observations far into either tail.

    Parameters
    ----------
    obs : array_like
        The observed values.
    mu : array_like
        Mean of the forecast normal distribution.
    sigma : array_like
        Standard deviation of the forecast normal distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between Normal(mu, sigma) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_normal(0.0, 0.4, 0.1)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mu, sigma)
    obs, mu, sigma = asarray_matching(obs, mu, sigma, xp=xp)
    return logarithmic.normal(obs, mu, sigma, negative=negative, xp=xp)


def logs_2pnormal(
    obs: "ArrayLike",
    scale1: "ArrayLike",
    scale2: "ArrayLike",
    location: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the two-piece normal distribution.

    This score is equivalent to the negative log likelihood of the two-piece normal distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    scale1 : array_like
        Scale parameter of the lower half of the forecast two-piece normal distribution.
    scale2 : array_like
        Scale parameter of the upper half of the forecast two-piece normal distribution.
    location : array_like
        Location parameter of the forecast two-piece normal distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between 2pNormal(scale1, scale2, location) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_2pnormal(0.0, 0.4, 2.0, 0.1)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, scale1, scale2, location)
    obs, scale1, scale2, location = asarray_matching(
        obs, scale1, scale2, location, xp=xp
    )
    return logarithmic.twopnormal(obs, scale1, scale2, location, xp=xp)


def logs_poisson(
    obs: "ArrayLike",
    mean: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the Poisson distribution.

    This score is equivalent to the negative log likelihood of the Poisson distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    mean : array_like
        Mean parameter of the forecast poisson distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between Pois(mean) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_poisson(1, 2)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mean)
    obs, mean = asarray_matching(obs, mean, xp=xp)
    return logarithmic.poisson(obs, mean, xp=xp)


def logs_t(
    obs: "ArrayLike",
    df: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the Student's t distribution.

    This score is equivalent to the negative log likelihood of the t distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    df : array_like
        Degrees of freedom parameter of the forecast t distribution.
    location : array_like
        Location parameter of the forecast t distribution.
    sigma : array_like
        Scale parameter of the forecast t distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between t(df, location, scale) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_t(0.0, 0.1, 0.4, 0.1)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, df, location, scale)
    obs, df, location, scale = asarray_matching(obs, df, location, scale, xp=xp)
    return logarithmic.t(obs, df, location, scale, xp=xp)


def logs_tlogistic(
    obs: "ArrayLike",
    location: "ArrayLike",
    scale: "ArrayLike",
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the truncated logistic distribution.

    This score is equivalent to the negative log likelihood of the truncated logistic distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    location : array_like
        Location parameter of the forecast distribution.
    scale : array_like
        Scale parameter of the forecast distribution.
    lower : array_like
        Lower boundary of the truncated forecast distribution.
    upper : array_like
        Upper boundary of the truncated forecast distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between tLogistic(location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_tlogistic(0.0, 0.1, 0.4, -1.0, 1.0)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale, lower, upper)
    obs, location, scale, lower, upper = asarray_matching(
        obs, location, scale, lower, upper, xp=xp
    )
    return logarithmic.tlogistic(obs, location, scale, lower, upper, xp=xp)


def logs_tnormal(
    obs: "ArrayLike",
    location: "ArrayLike",
    scale: "ArrayLike",
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the truncated normal distribution.

    This score is equivalent to the negative log likelihood of the truncated normal distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    location : array_like
        Location parameter of the forecast distribution.
    scale : array_like
        Scale parameter of the forecast distribution.
    lower : array_like
        Lower boundary of the truncated forecast distribution.
    upper : array_like
        Upper boundary of the truncated forecast distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between tNormal(location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_tnormal(0.0, 0.1, 0.4, -1.0, 1.0)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale, lower, upper)
    obs, location, scale, lower, upper = asarray_matching(
        obs, location, scale, lower, upper, xp=xp
    )
    return logarithmic.tnormal(obs, location, scale, lower, upper, xp=xp)


def logs_tt(
    obs: "ArrayLike",
    df: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the truncated Student's t distribution.

    This score is equivalent to the negative log likelihood of the truncated t distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    df : array_like
        Degrees of freedom parameter of the forecast distribution.
    location : array_like
        Location parameter of the forecast distribution.
    scale : array_like
        Scale parameter of the forecast distribution.
    lower : array_like
        Lower boundary of the truncated forecast distribution.
    upper : array_like
        Upper boundary of the truncated forecast distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between tt(df, location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_tt(0.0, 2.0, 0.1, 0.4, -1.0, 1.0)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, df, location, scale, lower, upper)
    obs, df, location, scale, lower, upper = asarray_matching(
        obs, df, location, scale, lower, upper, xp=xp
    )
    return logarithmic.tt(obs, df, location, scale, lower, upper, xp=xp)


def logs_uniform(
    obs: "ArrayLike",
    min: "ArrayLike",
    max: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the logarithmic score (LS) for the uniform distribution.

    This score is equivalent to the negative log likelihood of the uniform distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    min : array_like
        Lower bound of the forecast uniform distribution.
    max : array_like
        Upper bound of the forecast uniform distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    score : array_like
        The LS between U(min, max, lmass, umass) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.logs_uniform(0.4, 0.0, 1.0)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, min, max)
    obs, min, max = asarray_matching(obs, min, max, xp=xp)
    return logarithmic.uniform(obs, min, max, xp=xp)


__all__ = [
    "logs_beta",
    "logs_binomial",
    "logs_ensemble",
    "logs_exponential",
    "logs_exponential2",
    "logs_2pexponential",
    "logs_gamma",
    "logs_tlogistic",
    "logs_tnormal",
    "logs_tt",
    "logs_hypergeometric",
    "logs_logistic",
    "logs_loglogistic",
    "logs_lognormal",
    "logs_mixnorm",
    "logs_negbinom",
    "logs_normal",
    "logs_2pnormal",
    "logs_poisson",
    "logs_t",
    "logs_uniform",
    "clogs_ensemble",
]
