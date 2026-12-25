import typing as tp

from scoringrules.backend import get_namespace
from scoringrules.core import crps, stats
from scoringrules.core.utils import (
    estimator_check,
    asarray_matching,
    univariate_array_check,
    univariate_weight_check,
    uv_outcome_weights,
    uv_weighted_score_chain,
    univariate_sort_ens,
    apply_nan_policy_ens_uv,
)
from scoringrules._dispatch import (
    gufunc_inputs_supported,
    resolve_backend_arg,
    use_numba,
)

if tp.TYPE_CHECKING:
    from scoringrules.core.typing import Array, ArrayLike, Backend, NanPolicy

_CRPS_ESTIMATORS = ("nrg", "fair", "pwm", "qd", "akr", "akr_circperm", "int")


def crps_ensemble(
    obs: "ArrayLike",
    fct: "Array",
    m_axis: int = -1,
    *,
    ens_w: "Array | None" = None,
    estimator: str = "qd",
    sorted_ensemble: bool = False,
    nan_policy: "NanPolicy" = "propagate",
    backend: "Backend" = None,
) -> "Array":
    r"""Estimate the Continuous Ranked Probability Score (CRPS) for a finite ensemble.

    For a forecast :math:`F` and observation :math:`y`, the CRPS is formally defined as:

    .. math::
        \mathrm{CRPS}(F, y) &= \int_{-\infty}^{\infty} (F(x)
            - \mathbf{1}\{y \le x\})^{2} dx \\
            &= \mathbb{E} | X - y | - \frac{1}{2} \mathbb{E} | X - X^{\prime} |,

    where :math:`X, X^{\prime} \sim F` are independent. When :math:`F` is the empirical
    distribution function of an ensemble forecast :math:`x_{1}, \dots, x_{M}`, the CRPS
    can be estimated in several ways. Currently, scoringrules supports several
    alternatives for ``estimator``:

    - the energy estimator (``"nrg"``),
    - the fair estimator (``"fair"``),
    - the probability weighted moment estimator (``"pwm"``),
    - the approximate kernel representation estimator (``"akr"``).
    - the AKR with circular permutation estimator (``"akr_circperm"``).
    - the integral estimator (``"int"``).
    - the quantile decomposition estimator (``"qd"``).

    Parameters
    ----------
    obs : array_like
        The observed values.
    fct : array_like, shape (..., m)
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the last axis.
    m_axis : int
        The axis corresponding to the ensemble. Default is the last axis.
    ens_w : array, shape (..., m)
        Weights assigned to the ensemble members. Array with the same shape as fct.
        Default is equal weighting. Weights are normalised so that they sum to one
        across the ensemble members.
    estimator : str
        Indicates the CRPS estimator to be used.
    sorted_ensemble : bool
        Boolean indicating whether the ensemble members are already in ascending order.
        Default is False.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        Defines how to handle NaN values. A member is considered invalid if
        either its forecast value or its weight (``ens_w``) is NaN.

        - ``'propagate'``: return NaN if any ensemble member or its weight is NaN.
        - ``'omit'``: drop invalid members from the computation (they are given
          zero weight).
        - ``'raise'``: raise a ValueError if NaN values are encountered in
          ``obs``, ``fct`` or ``ens_w``.

        Note: under ``'propagate'`` and ``'omit'`` a NaN observation always
        yields a NaN result, since an observation cannot be omitted. With
        ``'omit'`` the ``int``, ``akr`` and ``akr_circperm`` estimators are not
        supported and raise ``NotImplementedError``.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between the forecast ensemble and obs.

    See Also
    --------
    twcrps_ensemble, owcrps_ensemble, vrcrps_ensemble
        Weighted variants of the CRPS.
    crps_quantile
        CRPS for quantile forecasts.
    es_ensemble
        The multivariate equivalent of the CRPS.

    Notes
    -----
    :ref:`crps-estimators`
        Information on the different estimators available for the CRPS.

    References
    ----------
    .. [1] Matheson JE, Winkler RL (1976). “Scoring rules for continuous
        probability distributions.” Management Science, 22(10), 1087-1096.
        doi:10.1287/mnsc.22.10.1087.
    .. [2] Gneiting T, Raftery AE (2007). “Strictly proper scoring rules,
        prediction, and estimation.” Journal of the American Statistical
        Association, 102(477), 359-378. doi:10.1198/016214506000001437.

    Examples
    --------
    >>> import numpy as np
    >>> import scoringrules as sr
    >>> rng = np.random.default_rng(123)
    >>> obs = rng.normal(size=3)
    >>> pred = rng.normal(size=(3, 10))
    >>> sr.crps_ensemble(obs, pred)
    array([0.69605316, 0.32865417, 0.39048665])
    """

    resolve_backend_arg(backend)
    numba = use_numba(("crps_ensemble", estimator), backend, obs, fct, aux=(ens_w,))
    xp = get_namespace(obs, fct)
    obs, fct = univariate_array_check(obs, fct, m_axis, xp=xp)
    obs, fct, ens_w = apply_nan_policy_ens_uv(
        obs, fct, nan_policy, ens_w, estimator=estimator, m_axis=m_axis, xp=xp
    )
    # also checks and normalises ens_w
    fct, ens_w = univariate_sort_ens(fct, ens_w, -1, estimator, sorted_ensemble, xp=xp)

    if numba:
        estimator_check(estimator, _CRPS_ESTIMATORS)
        if ens_w is None:
            return crps.estimator_gufuncs(estimator)(obs, fct)
        return crps.estimator_gufuncs_w(estimator)(obs, fct, ens_w)
    if ens_w is None:
        return crps.ensemble(obs, fct, estimator, xp=xp)
    return crps.ensemble_w(obs, fct, ens_w, estimator, xp=xp)


def scrps_ensemble(
    obs: "ArrayLike",
    fct: "Array",
    m_axis: int = -1,
) -> "Array":
    r"""Scaled CRPS for an equally weighted empirical ensemble.

    Uses the negative of the score in Bolin and Wallin (2023), following
    the package's lower-is-better convention. For independent draws
    :math:`X,X'\sim F`, put :math:`A=E|X-y|` and :math:`D=E|X-X'|`.
    The loss is :math:`A/D+\tfrac12\log D`. Here both expectations are
    evaluated under the empirical ensemble distribution (diagonal
    terms are included). The score is undefined for zero dispersion;
    these cases return NaN, as do nonfinite observations/members.
    At least two ensemble members are required. Joint positive rescaling
    by c shifts the score by 0.5 log(c), rather than leaving its value
    unchanged. Numerical results for subnormal inputs are backend-dependent
    because some array frameworks flush such values to zero.

    Parameters
    ----------
    obs : array_like
        Observations with the same shape as fct with m_axis removed.
    fct : array_like
        Forecast ensemble.
    m_axis : int
        Ensemble axis.

    References
    ----------
    Bolin D, Wallin J (2023). Local scale invariance and robustness of
    proper scoring rules. Statistical Science 38(3).
    doi:10.1214/22-STS864.
    """
    xp = get_namespace(obs, fct)
    obs, fct = asarray_matching(obs, fct, xp=xp)
    if not -fct.ndim <= m_axis < fct.ndim:
        raise ValueError("m_axis is out of range for the ensemble.")
    obs, fct = univariate_array_check(obs, fct, m_axis, xp=xp)
    if xp.isdtype(obs.dtype, "complex floating") or xp.isdtype(
        fct.dtype, "complex floating"
    ):
        raise ValueError("SCRPS requires real-valued observations and forecasts.")
    m = fct.shape[-1]
    if m < 2:
        raise ValueError("SCRPS requires at least two ensemble members.")
    dtype = xp.result_type(xp.float_dtype(obs), xp.float_dtype(fct), xp.float32)
    obs = xp.astype(obs, dtype, copy=False)
    fct = xp.astype(fct, dtype, copy=False)
    valid = xp.isfinite(obs) & xp.all(xp.isfinite(fct), axis=-1)
    fct = xp.where(valid[..., None], fct, 0.0)
    obs = xp.where(valid, obs, 0.0)

    # The adjacent sorted gaps count the number of pairs spanning each gap.
    # This avoids forming a quadratic matrix and avoids cancellation
    # from sums of signed order-statistic moments.
    ordered = xp.sort(fct, axis=-1, stable=False)
    i = xp.arange(1, m, dtype=dtype, device=xp.device(fct)) / m
    coeff = 2 * i * (1 - i)
    # Scale forecast spread separately from the forecast-observation error.
    # A distant observation must not hide very small ensemble differences.
    tiny = xp.finfo(dtype).tiny
    # Include a margin for weighting a gap of one ULP at the scale boundary.
    cutoff = tiny * max(8, 2 * m) / xp.finfo(dtype).eps
    device = xp.device(fct)
    # Some namespaces default scalar-only where() branches to float32.
    # Preserve the forecast dtype, especially for float64's much smaller tiny.
    tiny_value = xp.asarray(tiny, dtype=dtype, device=device)
    one = xp.asarray(1.0, dtype=dtype, device=device)
    four = xp.asarray(4.0, dtype=dtype, device=device)

    def scale_for(magnitude):
        return xp.where(
            magnitude > xp.finfo(dtype).max / 4,
            four,
            xp.where((magnitude > 0) & (magnitude <= cutoff), tiny_value, one),
        )

    forecast_magnitude = xp.max(xp.abs(fct), axis=-1)
    spread_scale = scale_for(forecast_magnitude)
    error_scale = scale_for(xp.maximum(forecast_magnitude, xp.abs(obs)))
    normalized = ordered / spread_scale[..., None]
    delta = normalized[..., 1:] - normalized[..., :-1]
    spread = xp.sum(coeff * delta, axis=-1)
    error = xp.sum(
        xp.abs(obs[..., None] / error_scale[..., None] - fct / error_scale[..., None])
        / m,
        axis=-1,
    )
    valid = valid & (spread > 0) & xp.isfinite(spread)
    safe = xp.where(valid, spread, one)
    same_scale = error_scale == spread_scale
    numerator_scale = xp.where(same_scale, one, error_scale)
    denominator_scale = xp.where(same_scale, one, spread_scale)
    # Apply the tiny denominator before dividing by the normalized spread
    # when doing so cannot overflow. This avoids a subnormal intermediate.
    predivide = (denominator_scale == tiny_value) & (
        error <= xp.finfo(dtype).max * tiny
    )
    error = error / xp.where(predivide, denominator_scale, one)
    denominator_scale = xp.where(predivide, one, denominator_scale)
    ratio = (error / safe * numerator_scale) / denominator_scale
    score = ratio + 0.5 * (xp.log(safe) + xp.log(spread_scale))
    return xp.where(valid, score, float("nan"))


def twcrps_ensemble(
    obs: "ArrayLike",
    fct: "Array",
    a: float = float("-inf"),
    b: float = float("inf"),
    m_axis: int = -1,
    *,
    ens_w: "Array | None" = None,
    v_func: tp.Callable[["ArrayLike"], "ArrayLike"] | None = None,
    estimator: str = "qd",
    sorted_ensemble: bool = False,
    nan_policy: "NanPolicy" = "propagate",
    backend: "Backend" = None,
) -> "Array":
    r"""Estimate the threshold-weighted CRPS (twCRPS) for a finite ensemble.

    Computation is performed using the ensemble representation of the twCRPS in [1]_.

    .. math::
        \mathrm{twCRPS}(F_{ens}, y) = \frac{1}{M} \sum_{m = 1}^{M} |v(x_{m}) - v(y)|
          - \frac{1}{2 M^{2}} \sum_{m = 1}^{M} \sum_{j = 1}^{M} |v(x_{m}) - v(x_{j})|,

    where :math:`F_{ens}(x) = \sum_{m=1}^{M} 1 \{ x_{m} \leq x \}/M` is the empirical
    distribution function associated with an ensemble forecast :math:`x_{1}, \dots, x_{M}` with
    :math:`M` members, and :math:`v` is the chaining function used to target particular outcomes.


    Parameters
    ----------
    obs : array_like
        The observed values.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the last axis.
    a : float
        The lower bound to be used in the default weight function that restricts attention
        to values in the range [a, b].
    b : float
        The upper bound to be used in the default weight function that restricts attention
        to values in the range [a, b].
    m_axis : int
        The axis corresponding to the ensemble. Default is the last axis.
    ens_w : array, shape (..., m)
        Weights assigned to the ensemble members. Array with the same shape as fct.
        Default is equal weighting. Weights are normalised so that they sum to one
        across the ensemble members.
    v_func : callable, array_like -> array_like
        Chaining function used to emphasise particular outcomes. For example, a function that
        only considers values above a certain threshold :math:`t` by projecting forecasts and observations
        to :math:`[t, \inf)`.
    estimator : str
        Indicates the CRPS estimator to be used.
    sorted_ensemble : bool
        Boolean indicating whether the ensemble members are already in ascending order.
        Default is False.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        Defines how to handle NaN values in the ensemble members. Forwarded to
        :func:`crps_ensemble`. See its documentation for details.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    twcrps : array_like
        The twCRPS between the forecast ensemble and obs for the chosen chaining function.

    See Also
    --------
    crps_ensemble : Compute the CRPS for a finite ensemble.

    Notes
    -----
    :ref:`theory.weighted`
        Some theoretical background on weighted versions of scoring rules.

    References
    ----------
    .. [1] Allen, S., Ginsbourger, D., & Ziegel, J. (2023).
        Evaluating forecasts for high-impact events using transformed kernel scores.
        SIAM/ASA Journal on Uncertainty Quantification, 11(3), 906-940.
        Available at https://arxiv.org/abs/2202.12732.

    Examples
    --------
    >>> import numpy as np
    >>> import scoringrules as sr
    >>> rng = np.random.default_rng(123)
    ...
    >>> def v_func(x):
    ...    return np.maximum(x, -1.0)
    ...
    >>> obs = rng.normal(size=3)
    >>> fct = rng.normal(size=(3, 10))
    >>> sr.twcrps_ensemble(obs, fct, v_func=v_func)
    array([0.69605316, 0.32865417, 0.39048665])
    """
    # warns here, at the user's call; crps_ensemble below does not
    backend = resolve_backend_arg(backend)
    xp = get_namespace(obs, fct)
    obs, fct = uv_weighted_score_chain(obs, fct, a=a, b=b, v_func=v_func, xp=xp)
    return crps_ensemble(
        obs,
        fct,
        m_axis=m_axis,
        ens_w=ens_w,
        estimator=estimator,
        sorted_ensemble=sorted_ensemble,
        nan_policy=nan_policy,
        backend=backend,
    )


def owcrps_ensemble(
    obs: "ArrayLike",
    fct: "Array",
    a: float = float("-inf"),
    b: float = float("inf"),
    m_axis: int = -1,
    *,
    ens_w: "Array | None" = None,
    w_func: tp.Callable[["ArrayLike"], "ArrayLike"] | None = None,
    nan_policy: "NanPolicy" = "propagate",
    backend: "Backend" = None,
) -> "Array":
    r"""Estimate the outcome-weighted CRPS (owCRPS) for a finite ensemble.

    Computation is performed using the ensemble representation of the owCRPS in [1]_.

    .. math::
        \begin{aligned}
        \mathrm{owCRPS}(F_{ens}, y)
        &= \frac{1}{M \bar{w}} \sum_{m = 1}^{M} |x_{m} - y|\,w(x_{m})\,w(y)\\
        &\quad - \frac{1}{2 M^{2} \bar{w}^{2}}
        \sum_{m = 1}^{M} \sum_{j = 1}^{M} |x_{m} - x_{j}|\,
        w(x_{m})\,w(x_{j})\,w(y).
        \end{aligned}


    where :math:`F_{ens}(x) = \sum_{m=1}^{M} 1\{ x_{m} \leq x \}/M` is the empirical
    distribution function associated with an ensemble forecast
    :math:`x_{1}, \dots, x_{M}`  with :math:`M` members, :math:`w` is the chosen weight
    function, and :math:`\bar{w} = \sum_{m=1}^{M}w(x_{m})/M` is the average weight.

    Parameters
    ----------
    obs : array_like
        The observed values.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the last axis.
    a : float
        The lower bound to be used in the default weight function that restricts attention
        to values in the range [a, b].
    b : float
        The upper bound to be used in the default weight function that restricts attention
        to values in the range [a, b].
    m_axis : int
        The axis corresponding to the ensemble. Default is the last axis.
    ens_w : array, shape (..., m)
        Weights assigned to the ensemble members. Array with the same shape as fct.
        Default is equal weighting. Weights are normalised so that they sum to one
        across the ensemble members.
    w_func : callable, array_like -> array_like
        Weight function used to emphasise particular outcomes.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        Defines how to handle NaN values in the ensemble members. Applied before
        weight computation so NaN members do not contribute to the mean weight.
        See :func:`crps_ensemble` for details.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    owcrps : array_like
        The owCRPS between the forecast ensemble and obs for the chosen weight function.

    Notes
    -----
    :ref:`theory.weighted`
        Some theoretical background on weighted versions of scoring rules.

    References
    ----------
    .. [1] Allen, S., Ginsbourger, D., & Ziegel, J. (2023).
        Evaluating forecasts for high-impact events using transformed kernel scores.
        SIAM/ASA Journal on Uncertainty Quantification, 11(3), 906-940.
        Available at https://arxiv.org/abs/2202.12732.

    Examples
    --------
    >>> import numpy as np
    >>> import scoringrules as sr
    >>> rng = np.random.default_rng(123)
    ...
    >>> def w_func(x):
    ...    return (x > -1).astype(float)
    ...
    >>> obs = rng.normal(size=3)
    >>> fct = rng.normal(size=(3, 10))
    >>> sr.owcrps_ensemble(obs, fct, w_func=w_func)
    array([0.91103733, 0.45212402, 0.35686667])
    """

    resolve_backend_arg(backend)
    numba = use_numba("owcrps_ensemble", backend, obs, fct, aux=(ens_w,))
    xp = get_namespace(obs, fct)
    obs, fct = univariate_array_check(obs, fct, m_axis, xp=xp)
    obs_w, fct_w = uv_outcome_weights(obs, fct, a, b, w_func, xp=xp)
    numba = numba and gufunc_inputs_supported(obs_w, fct_w)  # e.g. masked w_func output
    obs, fct, ens_w = apply_nan_policy_ens_uv(
        obs, fct, nan_policy, ens_w, m_axis=m_axis, xp=xp
    )
    obs_w, fct_w, ens_w = apply_nan_policy_ens_uv(
        obs_w, fct_w, nan_policy, ens_w=ens_w, xp=xp
    )
    if ens_w is not None:
        ens_w = univariate_weight_check(ens_w, fct, -1, xp=xp)

    if numba:
        if ens_w is None:
            return crps.estimator_gufuncs("ownrg")(obs, fct, obs_w, fct_w)
        return crps.estimator_gufuncs_w("ownrg")(obs, fct, obs_w, fct_w, ens_w)
    if ens_w is None:
        return crps.ow_ensemble(obs, fct, obs_w, fct_w, xp=xp)
    return crps.ow_ensemble_w(obs, fct, obs_w, fct_w, ens_w, xp=xp)


def vrcrps_ensemble(
    obs: "ArrayLike",
    fct: "Array",
    a: float = float("-inf"),
    b: float = float("inf"),
    m_axis: int = -1,
    *,
    ens_w: "Array | None" = None,
    w_func: tp.Callable[["ArrayLike"], "ArrayLike"] | None = None,
    nan_policy: "NanPolicy" = "propagate",
    backend: "Backend" = None,
) -> "Array":
    r"""Estimate the vertically re-scaled CRPS (vrCRPS) for a finite ensemble.

    Computation is performed using the ensemble representation of the vrCRPS in [1]_.

    .. math::
        \begin{split}
            \mathrm{vrCRPS}(F_{ens}, y) = & \frac{1}{M} \sum_{m = 1}^{M} |x_{m}
            - y|w(x_{m})w(y) - \frac{1}{2 M^{2}} \sum_{m = 1}^{M} \sum_{j = 1}^{M} |x_{m}
            - x_{j}|w(x_{m})w(x_{j}) \\
            & + \left( \frac{1}{M} \sum_{m = 1}^{M} |x_{m}| w(x_{m})
            - |y| w(y) \right) \left( \frac{1}{M} \sum_{m = 1}^{M} w(x_{m}) - w(y) \right),
        \end{split}

    where :math:`F_{ens}(x) = \sum_{m=1}^{M} 1 \{ x_{m} \leq x \}/M` is the empirical
    distribution function associated with an ensemble forecast :math:`x_{1}, \dots, x_{M}` with
    :math:`M` members, :math:`w` is the chosen weight function, and :math:`\bar{w} = \sum_{m=1}^{M}w(x_{m})/M`.

    Parameters
    ----------
    obs : array_like
        The observed values.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the last axis.
    a : float
        The lower bound to be used in the default weight function that restricts attention
        to values in the range [a, b].
    b : float
        The upper bound to be used in the default weight function that restricts attention
        to values in the range [a, b].
    m_axis : int
        The axis corresponding to the ensemble. Default is the last axis.
    ens_w : array, shape (..., m)
        Weights assigned to the ensemble members. Array with the same shape as fct.
        Default is equal weighting. Weights are normalised so that they sum to one
        across the ensemble members.
    w_func : callable, array_like -> array_like
        Weight function used to emphasise particular outcomes.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        Defines how to handle NaN values in the ensemble members. Applied before
        weight computation so NaN members do not contribute to the mean weight.
        See :func:`crps_ensemble` for details.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    vrcrps : array_like
        The vrCRPS between the forecast ensemble and obs for the chosen weight function.

    Notes
    -----
    :ref:`theory.weighted`
        Some theoretical background on weighted versions of scoring rules.

    References
    ----------
    .. [1] Allen, S., Ginsbourger, D., & Ziegel, J. (2023).
        Evaluating forecasts for high-impact events using transformed kernel scores.
        SIAM/ASA Journal on Uncertainty Quantification, 11(3), 906-940.
        Available at https://arxiv.org/abs/2202.12732.

    Examples
    --------
    >>> import numpy as np
    >>> import scoringrules as sr
    >>> rng = np.random.default_rng(123)
    ...
    >>> def w_func(x):
    ...    return (x > -1).astype(float)
    ...
    >>> obs = rng.normal(size=3)
    >>> fct = rng.normal(size=(3, 10))
    >>> sr.vrcrps_ensemble(obs, fct, w_func)
    array([0.90036433, 0.41515255, 0.41653833])
    """

    resolve_backend_arg(backend)
    numba = use_numba("vrcrps_ensemble", backend, obs, fct, aux=(ens_w,))
    xp = get_namespace(obs, fct)
    obs, fct = univariate_array_check(obs, fct, m_axis, xp=xp)
    obs_w, fct_w = uv_outcome_weights(obs, fct, a, b, w_func, xp=xp)
    numba = numba and gufunc_inputs_supported(obs_w, fct_w)  # e.g. masked w_func output
    obs, fct, ens_w = apply_nan_policy_ens_uv(
        obs, fct, nan_policy, ens_w, m_axis=m_axis, xp=xp
    )
    obs_w, fct_w, ens_w = apply_nan_policy_ens_uv(
        obs_w, fct_w, nan_policy, ens_w=ens_w, xp=xp
    )
    if ens_w is not None:
        ens_w = univariate_weight_check(ens_w, fct, -1, xp=xp)

    if numba:
        if ens_w is None:
            return crps.estimator_gufuncs("vrnrg")(obs, fct, obs_w, fct_w)
        return crps.estimator_gufuncs_w("vrnrg")(obs, fct, obs_w, fct_w, ens_w)
    if ens_w is None:
        return crps.vr_ensemble(obs, fct, obs_w, fct_w, xp=xp)
    return crps.vr_ensemble_w(obs, fct, obs_w, fct_w, ens_w, xp=xp)


def crps_quantile(
    obs: "ArrayLike",
    fct: "Array",
    alpha: "Array",
    m_axis: int = -1,
    *,
    backend: "Backend" = None,
) -> "Array":
    r"""Approximate the CRPS from quantile predictions via the Pinball Loss.

    It is based on the notation in [1]_.

    The CRPS can be approximated as the mean pinball loss for all
    quantile forecasts :math:`F_q` with level :math:`q \in Q`:

    .. math::
        \text{quantileCRPS} = \frac{2}{|Q|} \sum_{q \in Q} PB_q

    where the pinball loss is defined as:

    .. math::
        \text{PB}_q = \begin{cases}
            q(y - F_q) &\text{if} & y \geq F_q  \\
            (1-q)(F_q - y) &\text{else.} &  \\
        \end{cases}

    Parameters
    ----------
    obs : array_like
        The observed values.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the last axis.
    alpha : array_like
        The percentile levels. We expect the quantile array to match the axis (see below) of the forecast array.
    m_axis : int
        The axis corresponding to the ensemble. Default is the last axis.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    qcrps : array_like
        An array of CRPS scores for each forecast, which should be averaged to get meaningful values.

    References
    ----------
    .. [1] Berrisch, J., & Ziel, F. (2023). CRPS learning.
        Journal of Econometrics, 237(2), 105221.
        Available at https://arxiv.org/abs/2102.00968.

    # TODO: add example
    """
    resolve_backend_arg(backend)
    numba = use_numba("crps_quantile", backend, obs, fct, aux=(alpha,))
    xp = get_namespace(obs, fct)
    obs, fct = univariate_array_check(obs, fct, m_axis, xp=xp)
    alpha = xp.asarray(alpha)
    if xp.any(alpha <= 0) or xp.any(alpha >= 1):
        raise ValueError("`alpha` contains entries that are not between 0 and 1.")
    if not fct.shape[-1] == alpha.shape[-1]:
        raise ValueError("Expected matching length of `fct` and `alpha` values.")
    if numba:
        # the array path promotes obs, fct and alpha, so do the same for the gufunc
        dtype = xp.result_type(*(xp.float_dtype(a) for a in (obs, fct, alpha)))
        obs, fct, alpha = (xp.astype(a, dtype) for a in (obs, fct, alpha))
        return crps.quantile_pinball_gufunc(obs, fct, alpha)
    return crps.quantile_pinball(obs, fct, alpha, xp=xp)


def crps_beta(
    obs: "ArrayLike",
    a: "ArrayLike",
    b: "ArrayLike",
    lower: "ArrayLike" = 0.0,
    upper: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the beta distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \begin{split}
        \mathrm{CRPS}(F_{\alpha, \beta}, y) = & (u - l)\left\{ \frac{y - l}{u - l}
        \left( 2F_{\alpha, \beta} \left( \frac{y - l}{u - l} \right) - 1 \right) \right. \\
        & \left. + \frac{\alpha}{\alpha + \beta} \left( 1 - 2F_{\alpha + 1, \beta}
        \left( \frac{y - l}{u - l} \right)
        - \frac{2B(2\alpha, 2\beta)}{\alpha B(\alpha, \beta)^{2}} \right) \right\}
        \end{split}


    where :math:`F_{\alpha, \beta}` is the beta distribution function with
    shape parameters :math:`\alpha, \beta > 0`, and lower and upper bounds
    :math:`l, u \in \mathbb{R}`, :math:`l < u`.

    Parameters
    ----------
    obs : array_like
        The observed values.
    a: array_like
        First shape parameter of the forecast beta distribution.
    b: array_like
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
    crps : array_like
        The CRPS between Beta(a, b) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_beta(0.3, 0.7, 1.1)
    0.08501024366637236
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, a, b, lower, upper)
    return crps.beta(obs, a, b, lower, upper, xp=xp)


def crps_binomial(
    obs: "ArrayLike",
    n: "ArrayLike",
    prob: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the binomial distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{n, p}, y) = 2 \sum_{x = 0}^{n} f_{n,p}(x) (1\{y < x\}
        - F_{n,p}(x) + f_{n,p}(x)/2) (x - y),

    where :math:`f_{n, p}` and :math:`F_{n, p}` are the PDF and CDF of the binomial distribution
    with size parameter :math:`n = 0, 1, 2, ...` and probability parameter :math:`p \in [0, 1]`.

    Parameters
    ----------
    obs : array_like
        The observed values as an integer or array of integers.
    n: array_like
        Size parameter of the forecast binomial distribution as an integer or array of integers.
    prob : array_like
        Probability parameter of the forecast binomial distribution as a float or array of floats.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps:
        The CRPS between Binomial(n, prob) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_binomial(4, 10, 0.5)
    0.5955772399902344
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, n, prob)
    return crps.binomial(obs, n, prob, xp=xp)


def crps_exponential(
    obs: "ArrayLike",
    rate: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the exponential distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{\lambda}, y) = |y| - \frac{2F_{\lambda}(y)}{\lambda} + \frac{1}{2 \lambda},

    where :math:`F_{\lambda}` is exponential distribution function with rate parameter :math:`\lambda > 0`.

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
    crps:
        The CRPS between Exp(rate) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> import numpy as np
    >>> sr.crps_exponential(0.8, 3.0)
    0.360478635526275
    >>> sr.crps_exponential(np.array([0.8, 0.9]), np.array([3.0, 2.0]))
    array([0.36047864, 0.31529889])
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, rate)
    return crps.exponential(obs, rate, xp=xp)


def crps_exponentialM(
    obs: "ArrayLike",
    mass: "ArrayLike" = 0.0,
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the standard exponential distribution with a point mass at the boundary.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{M}, y) = |y| - 2 (1 - M) F(y) + \frac{(1 - M)**2}{2},

    .. math::
        \mathrm{CRPS}(F_{M, \mu, \sigma}, y) =
        \sigma \mathrm{CRPS} \left( F_{M}, \frac{y - \mu}{\sigma} \right),

    where :math:`F_{M, \mu, \sigma}` is standard exponential distribution function
    generalised using a location parameter :math:`\mu` and scale parameter :math:`\sigma < 0`
    and a point mass :math:`M \in [0, 1]` at :math:`\mu`, :math:`F_{M} = F_{M, 0, 1}`, and

    .. math::
        F(y) = 1 - \exp(-y)

    for :math:`y \geq 0`, and 0 otherwise.

    Parameters
    ----------
    obs : array_like
        The observed values.
    mass : array_like
        Mass parameter of the forecast exponential distribution.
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
    crps : array_like
        The CRPS between obs and ExpM(mass, location, scale).

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_exponentialM(0.4, 0.2, 0.0, 1.0)
    0.19251207365702294
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mass, location, scale)
    return crps.exponentialM(obs, mass, location, scale, xp=xp)


def crps_2pexponential(
    obs: "ArrayLike",
    scale1: "ArrayLike",
    scale2: "ArrayLike",
    location: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the two-piece exponential distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{\sigma_{1}, \sigma_{2}, \mu}, y) = |y - \mu| +
        \frac{2\sigma_{\pm}^{2}}{\sigma_{1} + \sigma_{2}} \exp \left( - \frac{|y - \mu|}{\sigma_{\pm}} \right) -
        \frac{2\sigma_{\pm}^{2}}{\sigma_{1} + \sigma_{2}} + \frac{\sigma_{1}^{3} + \sigma_{2}^{3}}{2(\sigma_{1} + \sigma_{2})^2},

    where :math:`F_{\sigma_{1}, \sigma_{2}, \mu}` is the two-piece exponential distribution function
    with scale parameters :math:`\sigma_{1}, \sigma_{2} > 0` and location parameter :math:`\mu`. The
    parameter :math:`\sigma_{\pm}` is equal to :math:`\sigma_{1}` if :math:`y < 0` and :math:`\sigma_{2}` if :math:`y \geq 0`.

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
    crps : array_like
        The CRPS between 2pExp(sigma1, sigma2, location) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_2pexponential(0.8, 3.0, 1.4, 0.0)
    array(1.18038524)
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, scale1, scale2, location)
    return crps.twopexponential(obs, scale1, scale2, location, xp=xp)


def crps_gamma(
    obs: "ArrayLike",
    shape: "ArrayLike",
    rate: "ArrayLike | None" = None,
    *,
    scale: "ArrayLike | None" = None,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the gamma distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{\alpha, \beta}, y) = y(2F_{\alpha, \beta}(y) - 1)
        - \frac{\alpha}{\beta} (2 F_{\alpha + 1, \beta}(y) - 1)
        - \frac{1}{\beta B(1/2, \alpha)},

    where :math:`F_{\alpha, \beta}` is gamma distribution function with shape
    parameter :math:`\alpha > 0` and rate parameter :math:`\beta > 0` (equivalently,
    with scale parameter :math:`1/\beta`).

    Parameters
    ----------
    obs : array_like
        The observed values.
    shape: array_like
        Shape parameter of the forecast gamma distribution.
    rate : array_like, optional
        Rate parameter of the forecast rate distribution.
        Either ``rate`` or ``scale`` must be provided.
    scale : array_like, optional
        Scale parameter of the forecast scale distribution, where ``scale = 1 / rate``.
        Either ``rate`` or ``scale`` must be provided.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps:
        The CRPS between obs and Gamma(shape, rate).

    References
    ----------
    .. [1] Michael Scheuerer. David Möller. "Probabilistic wind speed forecasting
        on a grid based on ensemble model output statistics."
        Ann. Appl. Stat. 9 (3) 1328 - 1349, September 2015.
        https://doi.org/10.1214/15-AOAS843

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_gamma(0.2, 1.1, 0.1)
    5.503536008961291

    Raises
    ------
    ValueError
        If both ``rate`` and ``scale`` are provided, or if neither is provided.
    """
    if (scale is None and rate is None) or (scale is not None and rate is not None):
        raise ValueError(
            "Either ``rate`` or ``scale`` must be provided, but not both or neither."
        )

    if rate is None:
        rate = 1.0 / scale

    resolve_backend_arg(backend)
    xp = get_namespace(obs, shape, rate, scale)
    return crps.gamma(obs, shape, rate, xp=xp)


def crps_csg0(
    obs: "ArrayLike",
    shape: "ArrayLike",
    rate: "ArrayLike | None" = None,
    *,
    scale: "ArrayLike | None" = None,
    shift: "ArrayLike" = 0.0,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the censored, shifted gamma distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}\bigl(F^0_{\alpha,\beta,\delta},\,y\bigr) =
        (y+\delta)\,\bigl(2F_{\alpha,\beta}(y+\delta)-1\bigr)
        - \frac{\alpha}{\beta\pi}\,B\!\Bigl(\tfrac12,\alpha+\tfrac12\Bigr)\,\bigl(1 - F_{2\alpha,\beta}(2\delta)\bigr)
        + \frac{\alpha}{\beta}\,\Bigl(1 + 2\,F_{\alpha,\beta}(\delta)\,F_{\alpha+1,\beta}(\delta) - F_{\alpha,\beta}(\delta)^2 - 2\,F_{\alpha+1,\beta}(y+\delta)\Bigr)
        - \delta\,\bigl(F_{\alpha,\beta}(\delta)\bigr)^{2},

    where :math:`F^0_{\alpha,\beta,\delta}` is the censored, shifted gamma distribution function with
    shape parameter :math:`\alpha > 0`, rate parameter :math:`\beta > 0` (equivalently, with scale parameter :math:`1/\beta`)
    and shift parameter :math:`\delta > 0`.

    Parameters
    ----------
    obs : array_like
        The observed values.
    shape : array_like
        Shape parameter of the forecast CSG distribution.
    rate : array_like, optional
        Rate parameter of the forecast CSG distribution.
        Either ``rate`` or ``scale`` must be provided.
    scale : array_like, optional
        Scale parameter of the forecast CSG distribution, where ``scale = 1 / rate``.
        Either ``rate`` or ``scale`` must be provided.
    shift : array_like
        Shift parameter of the forecast CSG distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between obs and CSG(shape, rate, shift).

    References
    ----------
    .. [1] Scheuerer, M., & Hamill, T. M. (2015).
        Statistical postprocessing of ensemble precipitation forecasts
        by fitting censored, shifted gamma distributions.
        Monthly Weather Review, 143(11), 4578-4596.
        https://doi.org/10.1175/MWR-D-15-0061.1

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_csg0(0.7, shape=0.5, rate=2.0, shift=0.3)
    0.5411044348806484

    Raises
    ------
    ValueError
        If both ``rate`` and ``scale`` are provided, or if neither is provided.
    """
    if (scale is None and rate is None) or (scale is not None and rate is not None):
        raise ValueError(
            "Either ``rate`` or ``scale`` must be provided, but not both or neither."
        )

    if rate is None:
        rate = 1.0 / scale

    resolve_backend_arg(backend)
    xp = get_namespace(obs, shape, rate, scale, shift)
    return crps.csg0(obs, shape, rate, shift, xp=xp)


def crps_gev(
    obs: "ArrayLike",
    shape: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the generalised extreme value (GEV) distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \text{CRPS}(F_{\xi, \mu, \sigma}, y) =
        \sigma \cdot \text{CRPS}(F_{\xi}, \frac{y - \mu}{\sigma})

    see Notes below for special cases.

    Parameters
    ----------
    obs : array_like
        The observed values.
    shape : array_like
        Shape parameter of the forecast GEV distribution.
    location : array_like, optional
        Location parameter of the forecast GEV distribution.
    scale : array_like, optional
        Scale parameter of the forecast GEV distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between obs and GEV(shape, location, scale).

    Notes
    -----

    Special cases are handled as follows:

    - For :math:`\xi = 0`:

    .. math::
        \text{CRPS}(F_{\xi}, y) = -y - 2\text{Ei}(\log F_{\xi}(y)) + C - \log 2

    - For :math:`\xi \neq 0`:

    .. math::
        \text{CRPS}(F_{\xi}, y) = y(2F_{\xi}(y) - 1) - 2G_{\xi}(y)
        - \frac{1 - (2 - 2^{\xi}) \Gamma(1 - \xi)}{\xi}

    where :math:`C` is the Euler-Mascheroni constant, :math:`\text{Ei}` is the exponential
    integral, and :math:`\Gamma` is the gamma function. The GEV cumulative distribution
    function :math:`F_{\xi}` and the auxiliary function :math:`G_{\xi}` are defined as:

    - For :math:`\xi = 0`:

    .. math::
        F_{\xi}(x) = \exp(-\exp(-x))

    - For :math:`\xi \neq 0`:

    .. math::
        F_{\xi}(x) =
        \begin{cases}
        0, & x \leq \frac{1}{\xi} \\
        \exp(-(1 + \xi x)^{-1/\xi}), & x > \frac{1}{\xi}
        \end{cases}

    .. math::
        G_{\xi}(x) =
        \begin{cases}
        0, & x \leq \frac{1}{\xi} \\
        \frac{F_{\xi}(x)}{\xi} + \frac{\Gamma_u(1-\xi, -\log F_{\xi}(x))}{\xi}, & x > \frac{1}{\xi}
        \end{cases}

    References
    ----------
    .. [1] Friederichs, P., & Thorarinsdottir, T. L. (2012).
        A comparison of parametric and non-parametric methods for
        forecasting extreme events. Environmetrics, 23(7), 595-611.
        https://doi.org/10.1002/env.2176


    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_gev(0.3, 0.1)
    0.2924712413052034
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, shape, location, scale)
    return crps.gev(obs, shape, location, scale, xp=xp)


def crps_gpd(
    obs: "ArrayLike",
    shape: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    mass: "ArrayLike" = 0.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the generalised pareto distribution (GPD).

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{M, \xi}, y) =
        |y| - \frac{2 (1 - M)}{1 - \xi} \left( 1 - (1 - F_{\xi}(y))^{1 - \xi} \right)
        + \frac{(1 - M)^{2}}{2 - \xi},

    .. math::
        \mathrm{CRPS}(F_{M, \xi, \mu, \sigma}, y) =
        \sigma \mathrm{CRPS} \left( F_{M, \xi}, \frac{y - \mu}{\sigma} \right),

    where :math:`F_{M, \xi, \mu, \sigma}` is the GPD distribution function with shape
    parameter :math:`\xi < 1`, location parameter :math:`\mu`, scale parameter :math:`\sigma > 0`,
    and point mass :math:`M \in [0, 1]` at the lower boundary. :math:`F_{M, \xi} = F_{M, \xi, 0, 1}`.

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
    mass : array_like
        Mass parameter at the lower boundary of the forecast GPD distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between obs and GPD(shape, location, scale, mass).

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_gpd(0.3, 0.9)
    0.6849331901197213
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, shape, location, scale, mass)
    return crps.gpd(obs, shape, location, scale, mass, xp=xp)


def crps_gtclogistic(
    obs: "ArrayLike",
    location: "ArrayLike",
    scale: "ArrayLike",
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    lmass: "ArrayLike" = 0.0,
    umass: "ArrayLike" = 0.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the generalised truncated and censored logistic distribution.

    .. math::
        \begin{aligned}
        \mathrm{CRPS}(F_{l, L}^{u, U}, y) = & \, |y - z| + uU^{2} - lL^{2} \\
        & - \left( \frac{1 - L - U}{F(u) - F(l)} \right) z
        \left( \frac{(1 - 2L) F(u) + (1 - 2U) F(l)}{1 - L - U} \right) \\
        & - \left( \frac{1 - L - U}{F(u) - F(l)} \right)
        \left( 2 \log F(-z) - 2G(u)U - 2 G(l)L \right) \\
        & - \left( \frac{1 - L - U}{F(u) - F(l)} \right)^{2} \left( H(u) - H(l) \right),
        \end{aligned}

    .. math::
        \begin{aligned}
        \mathrm{CRPS}(F_{l, L, \mu, \sigma}^{u, U}, y) = & \, \sigma
        \mathrm{CRPS}(F_{(l - \mu)/\sigma, L}^{(u - \mu)/\sigma, U}, \frac{y - \mu}{\sigma}),
        \end{aligned}

    .. math::
        G(x) = xF(x) + \log F(-x),

    ..math::
        H(x) = F(x) - xF(x)^{2} + (1 - 2F(x))\log F(-x),

    where :math:`F` is the CDF of the standard logistic distribution, :math:`F_{l, L, \mu, \sigma}^{u, U}`
    is the CDF of the logistic distribution truncated below at :math:`l` and above at :math:`u`,
    with point masses :math:`L, U > 0` at the lower and upper boundaries, respectively, and
    location and scale parameters :math:`\mu` and :math:`\sigma > 0`.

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
    lmass : array_like
        Point mass assigned to the lower boundary of the forecast distribution.
    umass : array_like
        Point mass assigned to the upper boundary of the forecast distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between gtcLogistic(location, scale, lower, upper, lmass, umass) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_gtclogistic(0.0, 0.1, 0.4, -1.0, 1.0, 0.1, 0.1)
    0.1658713056903939
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale, lower, upper, lmass, umass)
    return crps.gtclogistic(
        obs,
        location,
        scale,
        lower,
        upper,
        lmass,
        umass,
        xp=xp,
    )


def crps_tlogistic(
    obs: "ArrayLike",
    location: "ArrayLike",
    scale: "ArrayLike",
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the truncated logistic distribution.

    It is based on the formulation for the generalised truncated and censored logistic
    distribution with lmass and umass set to zero.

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
    crps : array_like
        The CRPS between tLogistic(location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_tlogistic(0.0, 0.1, 0.4, -1.0, 1.0)
    0.12714830546327846
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale, lower, upper)
    return crps.gtclogistic(obs, location, scale, lower, upper, 0.0, 0.0, xp=xp)


def crps_clogistic(
    obs: "ArrayLike",
    location: "ArrayLike",
    scale: "ArrayLike",
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the censored logistic distribution.

    It is based on the formulation for the generalised truncated and censored logistic distribution with
    lmass and umass set to the tail probabilities of the predictive distribution.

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
    crps : array_like
        The CRPS between cLogistic(location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_clogistic(0.0, 0.1, 0.4, -1.0, 1.0)
    0.15805632276434345
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale, lower, upper)
    lmass = stats._logis_cdf((lower - location) / scale, xp=xp)
    umass = 1 - stats._logis_cdf((upper - location) / scale, xp=xp)
    return crps.gtclogistic(
        obs,
        location,
        scale,
        lower,
        upper,
        lmass,
        umass,
        xp=xp,
    )


def crps_gtcnormal(
    obs: "ArrayLike",
    location: "ArrayLike",
    scale: "ArrayLike",
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    lmass: "ArrayLike" = 0.0,
    umass: "ArrayLike" = 0.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the generalised truncated and censored normal distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{l, L}^{u, U}, y) = |y - z| + uU^{2} - lL^{2}
        + \left( \frac{1 - L - U}{\Phi(u) - \Phi(l)} \right) z \left( 2 \Phi(z) - \frac{(1 - 2L) \Phi(u) + (1 - 2U) \Phi(l)}{1 - L - U} \right)
        + \left( \frac{1 - L - U}{\Phi(u) - \Phi(l)} \right) \left( 2 \phi(z) - 2 \phi(u)U - 2 \phi(l)L \right)
        - \left( \frac{1 - L - U}{\Phi(u) - \Phi(l)} \right)^{2} \left( \frac{1}{\sqrt{\pi}} \right) \left( \Phi(u \sqrt{2}) - \Phi(l \sqrt{2}) \right),

    .. math::
        \mathrm{CRPS}(F_{l, L, \mu, \sigma}^{u, U}, y) = \sigma \mathrm{CRPS}(F_{(l - \mu)/\sigma, L}^{(u - \mu)/\sigma, U}, \frac{y - \mu}{\sigma}),

    where :math:`\Phi:math:` and :math:`\phi` are respectively the CDF and PDF of the standard normal
    distribution, :math:`F_{l, L, \mu, \sigma}^{u, U}` is the CDF of the normal distribution
    truncated below at :math:`l` and above at :math:`u`, with point masses :math:`L, U > 0` at the
    lower and upper boundaries, respectively, and location and scale parameters :math:`\mu` and :math:`\sigma > 0`.
    :math:`F_{l, L}^{u, U} = F_{l, L, 0, 1}^{u, U}`.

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
    lmass : array_like
        Point mass assigned to the lower boundary of the forecast distribution.
    umass : array_like
        Point mass assigned to the upper boundary of the forecast distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between gtcNormal(location, scale, lower, upper, lmass, umass) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_gtcnormal(0.0, 0.1, 0.4, -1.0, 1.0, 0.1, 0.1)
    0.1351100832878575
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale, lower, upper, lmass, umass)
    return crps.gtcnormal(
        obs,
        location,
        scale,
        lower,
        upper,
        lmass,
        umass,
        xp=xp,
    )


def crps_tnormal(
    obs: "ArrayLike",
    location: "ArrayLike",
    scale: "ArrayLike",
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the truncated normal distribution.

    It is based on the formulation for the generalised truncated and censored normal distribution with
    distribution with lmass and umass set to zero.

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
    crps : array_like
        The CRPS between tNormal(location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_tnormal(0.0, 0.1, 0.4, -1.0, 1.0)
    0.10070146718008832
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale, lower, upper)
    return crps.gtcnormal(obs, location, scale, lower, upper, 0.0, 0.0, xp=xp)


def crps_cnormal(
    obs: "ArrayLike",
    location: "ArrayLike",
    scale: "ArrayLike",
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the censored normal distribution.

    It is based on the formulation for the generalised truncated and censored normal distribution with
    lmass and umass set to the tail probabilities of the predictive distribution.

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
    crps : array_like
        The CRPS between cNormal(location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_cnormal(0.0, 0.1, 0.4, -1.0, 1.0)
    0.10338851213123085
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale, lower, upper)
    lmass = stats._norm_cdf((lower - location) / scale, xp=xp)
    umass = 1 - stats._norm_cdf((upper - location) / scale, xp=xp)
    return crps.gtcnormal(
        obs,
        location,
        scale,
        lower,
        upper,
        lmass,
        umass,
        xp=xp,
    )


def crps_gtct(
    obs: "ArrayLike",
    df: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    lmass: "ArrayLike" = 0.0,
    umass: "ArrayLike" = 0.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the generalised truncated and censored t distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{l, L, \nu}^{u, U}, y) = |y - z| + uU^{2} - lL^{2} + \left( \frac{1 - L - U}{F_{\nu}(u) - F_{\nu}(l)} \right) z \left( 2 F_{\nu}(z) - \frac{(1 - 2L) F_{\nu}(u) + (1 - 2U) F_{\nu}(l)}{1 - L - U} \right) - \left( \frac{1 - L - U}{F_{\nu}(u) - F_{\nu}(l)} \right) \left( 2 G_{\nu}(z) - 2 G_{\nu}(u)U - 2 G_{\nu}(l)L \right) - \left( \frac{1 - L - U}{F_{\nu}(u) - F_{\nu}(l)} \right)^{2} \bar{B}_{\nu} \left( H_{\nu}(u) - H_{\nu}(l) \right),

    .. math::
        \mathrm{CRPS}(F_{l, L, \nu, \mu, \sigma}^{u, U}, y) = \sigma \mathrm{CRPS}(F_{(l - \mu)/\sigma, L, \nu}^{(u - \mu)/\sigma, U}, \frac{y - \mu}{\sigma}),

    .. math::
        G_{\nu}(x) = - \left( \frac{\nu + x^{2}}{\nu - 1} \right) f_{\nu}(x),

    .. math::
        H_{\nu}(x) = \frac{1}{2} + \frac{1}{2} \mathrm{sgn}(x) I \left( \frac{1}{2}, \nu - \frac{1}{2}, \frac{x^{2}}{\nu + x^{2}} \right),

    .. math::
        \bar{B}_{\nu} = \left( \frac{2 \sqrt{\nu}}{\nu - 1} \right) \frac{B(\frac{1}{2}, \nu - \frac{1}{2})}{B(\frac{1}{2}, \frac{\nu}{2})^{2}},

    where :math:`F_{\nu}` is the CDF of the standard t distribution with :math:`\nu > 1` degrees of freedom,
    distribution, :math:`F_{l, L, \nu, \mu, \sigma}^{u, U}` is the CDF of the t distribution
    truncated below at :math:`l` and above at :math:`u`, with point masses :math:`L, U > 0` at the lower and upper
    boundaries, respectively, and degrees of freedom, location and scale parameters :math:`\nu > 1`, :math:`\mu` and :math:`\sigma > 0`.
    :math:`F_{l, L, \nu}^{u, U} = F_{l, L, \nu, 0, 1}^{u, U}`.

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
    lmass : array_like
        Point mass assigned to the lower boundary of the forecast distribution.
    umass : array_like
        Point mass assigned to the upper boundary of the forecast distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between gtct(df, location, scale, lower, upper, lmass, umass) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_gtct(0.0, 2.0, 0.1, 0.4, -1.0, 1.0, 0.1, 0.1)
    0.13997789333289662
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, df, location, scale, lower, upper, lmass, umass)
    return crps.gtct(
        obs,
        df,
        location,
        scale,
        lower,
        upper,
        lmass,
        umass,
        xp=xp,
    )


def crps_tt(
    obs: "ArrayLike",
    df: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the truncated t distribution.

    It is based on the formulation for the generalised truncated and censored t distribution with
    lmass and umass set to zero.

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
    crps : array_like
        The CRPS between tt(df, location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_tt(0.0, 2.0, 0.1, 0.4, -1.0, 1.0)
    0.10323007471747117
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, df, location, scale, lower, upper)
    return crps.gtct(
        obs,
        df,
        location,
        scale,
        lower,
        upper,
        0.0,
        0.0,
        xp=xp,
    )


def crps_ct(
    obs: "ArrayLike",
    df: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    lower: "ArrayLike" = float("-inf"),
    upper: "ArrayLike" = float("inf"),
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the censored t distribution.

    It is based on the formulation for the generalised truncated and censored t distribution with
    lmass and umass set to the tail probabilities of the predictive distribution.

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
    crps : array_like
        The CRPS between ct(df, location, scale, lower, upper) and obs.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_ct(0.0, 2.0, 0.1, 0.4, -1.0, 1.0)
    0.12672580744453948
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, df, location, scale, lower, upper)
    lmass = stats._t_cdf((lower - location) / scale, df, xp=xp)
    umass = 1 - stats._t_cdf((upper - location) / scale, df, xp=xp)
    return crps.gtct(
        obs,
        df,
        location,
        scale,
        lower,
        upper,
        lmass,
        umass,
        xp=xp,
    )


def crps_hypergeometric(
    obs: "ArrayLike",
    m: "ArrayLike",
    n: "ArrayLike",
    k: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the hypergeometric distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{m, n, k}, y) = 2 \sum_{x = 0}^{k} f_{m,n,k}(x) (1\{y < x\}
        - F_{m,n,k}(x) + f_{m,n,k}(x)/2) (x - y),

    where :math:`f_{m, n, k}` and :math:`F_{m, n, k}` are the PDF and CDF of the hypergeometric
    distribution with population parameters :math:`m,n = 0, 1, 2, ...` and size parameter
    :math:`k = 0, ..., m + n`.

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
    crps:
        The CRPS between obs and Hypergeometric(m, n, k).

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_hypergeometric(5, 7, 13, 12)
    0.44697415547610597
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, m, n, k)
    return crps.hypergeometric(obs, m, n, k, xp=xp)


def crps_laplace(
    obs: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the laplace distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F, y) = |y - \mu|
        + \sigma \exp ( -| y - \mu| / \sigma) - \frac{3\sigma}{4},

    where :math:`\mu` and :math:`\sigma > 0` are the location and scale parameters
    of the Laplace distribution.

    Parameters
    ----------
    obs : array_like
        Observed values.
    location : array_like
        Location parameter of the forecast laplace distribution.
    scale : array_like
        Scale parameter of the forecast laplace distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps:
        The CRPS between obs and Laplace(location, scale).

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_laplace(0.3, 0.1, 0.2)
    0.12357588823428847
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, location, scale)
    return crps.laplace(obs, location, scale, xp=xp)


def crps_logistic(
    obs: "ArrayLike",
    mu: "ArrayLike",
    sigma: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the logistic distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(\mathcal{L}(\mu, \sigma), y) = \sigma \left\{ \omega - 2 \log F(\omega) - 1 \right\},

    where :math:`F(\omega)` is the CDF of the standard logistic distribution at the
    normalized prediction error :math:`\omega = \frac{y - \mu}{\sigma}`.

    Parameters
    ----------
    obs : array_like
        Observed values.
    mu: array_like
        Location parameter of the forecast logistic distribution.
    sigma: array_like
        Scale parameter of the forecast logistic distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS for the Logistic(mu, sigma) forecasts given the observations.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_logistic(0.0, 0.4, 0.1)
    0.3036299855835619
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mu, sigma)
    return crps.logistic(obs, mu, sigma, xp=xp)


def crps_loglaplace(
    obs: "ArrayLike",
    locationlog: "ArrayLike",
    scalelog: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the log-Laplace distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{\mu, \sigma}, y) = y (2 F_{\mu, \sigma}(y) - 1)
        + \exp(\mu) \left( \frac{\sigma}{4 - \sigma^{2}} + A(y) \right),

    where :math:`F_{\mu, \sigma}` is the CDF of the log-laplace distribution with location
    parameter :math:`\mu` and scale parameter :math:`\sigma \in (0, 1)`, and

    .. math::
        A(y) = \frac{1}{1 + \sigma} \left( 1 - (2 F_{\mu, \sigma}(y) - 1)^{1 + \sigma} \right),

    if :math:`y < \exp{\mu}`, and

    .. math::
        A(y) = \frac{-1}{1 - \sigma} \left( 1 - (2 (1 - F_{\mu, \sigma}(y)))^{1 - \sigma} \right),

    if :math:`y \ge \exp{\mu}`.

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
    crps : array_like
        The CRPS between obs and Loglaplace(locationlog, scalelog).

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_loglaplace(3.0, 0.1, 0.9)
    1.162020513653791
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, locationlog, scalelog)
    return crps.loglaplace(obs, locationlog, scalelog, xp=xp)


def crps_loglogistic(
    obs: "ArrayLike",
    mulog: "ArrayLike",
    sigmalog: "ArrayLike",
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the log-logistic distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \text{CRPS}(y, F_{\mu,\sigma}) = y \left( 2F_{\mu,\sigma}(y) - 1 \right)
        - 2 \exp(\mu) I\left(F_{\mu,\sigma}(y); 1 + \sigma, 1 - \sigma\right) \\
        + \exp(\mu)(1 - \sigma) B(1 + \sigma, 1 - \sigma)

    where \( F_{\mu,\sigma}(x) \) is the cumulative distribution function (CDF) of
    the log-logistic distribution, defined as:

    .. math::
        F_{\mu,\sigma}(x) =
        \begin{cases}
        0, & x \leq 0 \\
        \left( 1 + \exp\left(-\frac{\log x - \mu}{\sigma}\right) \right)^{-1}, & x > 0
        \end{cases}

    :math:`B` is the beta function, and :math:`I` is the regularised incomplete beta function.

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
    crps : array_like
        The CRPS between obs and Loglogis(mulog, sigmalog).

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_loglogistic(3.0, 0.1, 0.9)
    1.1329527730161177
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mulog, sigmalog)
    return crps.loglogistic(obs, mulog, sigmalog, xp=xp)


def crps_lognormal(
    obs: "ArrayLike",
    mulog: "ArrayLike",
    sigmalog: "ArrayLike",
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the lognormal distribution.

    It is based on the formulation introduced by [1]_:

    .. math::
        \mathrm{CRPS}(\mathrm{log}\mathcal{N}(\mu, \sigma), y) =
        y [2 \Phi(y) - 1] - 2 \mathrm{exp}(\mu + \frac{\sigma^2}{2})
        \left[ \Phi(\omega - \sigma) + \Phi(\frac{\sigma}{\sqrt{2}}) \right],

    where :math:`\Phi` is the CDF of the standard normal distribution and
    :math:`\omega = \frac{\mathrm{log}y - \mu}{\sigma}`.

    Note that mean and standard deviation are not the values for the distribution itself,
    but of the underlying normal distribution it is derived from.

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
    crps : array_like
        The CRPS between Lognormal(mu, sigma) and obs.

    References
    ----------
    .. [1] Baran, S. and Lerch, S. (2015), Log-normal distribution based
        Ensemble Model Output Statistics models for probabilistic wind-speed forecasting.
        Q.J.R. Meteorol. Soc., 141: 2289-2299. https://doi.org/10.1002/qj.2521

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_lognormal(0.1, 0.4, 0.0)
    1.3918246976412703
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mulog, sigmalog)
    return crps.lognormal(obs, mulog, sigmalog, xp=xp)


def crps_mixnorm(
    obs: "ArrayLike",
    m: "ArrayLike",
    s: "ArrayLike",
    w: "ArrayLike" = None,
    m_axis: "ArrayLike" = -1,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for a mixture of normal distributions.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F, y) = \sum_{i=1}^{M} w_{i} A(y - \mu_{i}, \sigma_{i}^{2}) - \frac{1}{2} \sum_{i=1}^{M} \sum_{j=1}^{M} w_{i} w_{j} A(\mu_{i} - \mu_{j}, \sigma_{i}^{2} + \sigma_{j}^{2}),

    where :math:`F(x) = \sum_{i=1}^{M} w_{i} \Phi \left( \frac{x - \mu_{i}}{\sigma_{i}} \right)`,
    and :math:`A(\mu, \sigma^{2}) = \mu (2 \Phi(\frac{\mu}{\sigma}) - 1) + 2\sigma \phi(\frac{\mu}{\sigma}).`

    Parameters
    ----------
    obs : array_like
        The observed values.
    m: array_like
        Means of the component normal distributions.
    s: array_like
        Standard deviations of the component normal distributions.
    w: array_like
        Non-negative weights assigned to each component.
    m_axis : int
        The axis corresponding to the mixture components. Default is the last axis.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between MixNormal(m, s) and obs.

    References
    ----------
    .. [1] Grimit, E.P., Gneiting, T., Berrocal, V.J. and Johnson, N.A. (2006),
        The continuous ranked probability score for circular variables and its
        application to mesoscale forecast ensemble verification.
        Q.J.R. Meteorol. Soc., 132: 2925-2942. https://doi.org/10.1256/qj.05.235

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_mixnorm(0.0, [0.1, -0.3, 1.0], [0.4, 2.1, 0.7], [0.1, 0.2, 0.7])
    0.46806866729387275
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, m, s, w)
    obs, m, s = map(xp.asarray, (obs, m, s))

    if w is None:
        M: int = m.shape[m_axis]
        w = xp.full(m.shape, 1 / M, dtype=xp.float_dtype(m), device=xp.device(m))
    else:
        w = xp.asarray(w)

    if m_axis != -1:
        m = xp.moveaxis(m, m_axis, -1)
        s = xp.moveaxis(s, m_axis, -1)
        w = xp.moveaxis(w, m_axis, -1)

    return crps.mixnorm(obs, m, s, w, xp=xp)


def crps_negbinom(
    obs: "ArrayLike",
    n: "ArrayLike",
    prob: "ArrayLike | None" = None,
    *,
    mu: "ArrayLike | None" = None,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the negative binomial distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{n, p}, y) = y (2 F_{n, p}(y) - 1) - \frac{n(1 - p)}{p^{2}} \left( p (2 F_{n+1, p}(y - 1) - 1) + _{2} F_{1} \left( n + 1, \frac{1}{2}; 2; -\frac{4(1 - p)}{p^{2}} \right) \right),

    where :math:`F_{n, p}` is the CDF of the negative binomial distribution with
    size parameter :math:`n > 0` and probability parameter :math:`p \in (0, 1]`. The mean
    of the negative binomial distribution is :math:`\mu = n (1 - p)/p`.

    Parameters
    ----------
    obs : array_like
        The observed values.
    n: array_like
        Size parameter of the forecast negative binomial distribution.
    prob : array_like
        Probability parameter of the forecast negative binomial distribution.
    mu: array_like
        Mean of the forecast negative binomial distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between NegBinomial(n, prob) and obs.

    References
    ----------
    .. [1] Wei, W., Held, L. (2014),
        Calibration tests for count data.
        TEST 23, 787-805. https://doi.org/10.1007/s11749-014-0380-8

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_negbinom(2, 5, 0.5)
    1.5533629909058577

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
    return crps.negbinom(obs, n, prob, xp=xp)


def crps_normal(
    obs: "ArrayLike",
    mu: "ArrayLike",
    sigma: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the normal distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(\mathcal{N}(\mu, \sigma), y) = \sigma \Bigl\{ \omega [2 \Phi(\omega) - 1] + 2 \phi(\omega) - \frac{1}{\sqrt{\pi}} \Bigr\}

    where :math:`\Phi(\omega)` and :math:`\phi(\omega)` are respectively the CDF and PDF of the standard normal
    distribution at the normalized prediction error :math:`\omega = \frac{y - \mu}{\sigma}`.

    Parameters
    ----------
    obs : array_like
        The observed values.
    mu: array_like
        Mean of the forecast normal distribution.
    sigma: array_like
        Standard deviation of the forecast normal distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between Normal(mu, sigma) and obs, with the broadcast shape
        of ``obs``, ``mu``, and ``sigma``. The score has the same units as ``obs``.

    References
    ----------
    .. [1] Gneiting, T., A. E. Raftery, A. H. Westveld, and T. Goldman (2005),
        Calibrated Probabilistic Forecasting Using Ensemble Model Output Statistics and Minimum CRPS Estimation.
        Mon. Wea. Rev., 133, 1098-1118, https://doi.org/10.1175/MWR2904.1.

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_normal(0.0, 0.1, 0.4)
    0.10339992515976162
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mu, sigma)
    return crps.normal(obs, mu, sigma, xp=xp)


def crps_2pnormal(
    obs: "ArrayLike",
    scale1: "ArrayLike",
    scale2: "ArrayLike",
    location: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the two-piece normal distribution.

    It is based on the following relationship given in [1]_:

    .. math::
        \mathrm{CRPS}(F_{\sigma_{1}, \sigma_{2}, \mu}, y) =
        \sigma_{1} \mathrm{CRPS} \left( F_{-\infty,0}^{0, \sigma_{2}/(\sigma_{1} + \sigma_{2})}, \frac{\min(0, y - \mu)}{\sigma_{1}} \right) +
        \sigma_{2} \mathrm{CRPS} \left( F_{0, \sigma_{1}/(\sigma_{1} + \sigma_{2})}^{\infty, 0}, \frac{\min(0, y - \mu)}{\sigma_{2}} \right),

    where :math:`F_{\sigma_{1}, \sigma_{2}, \mu}` is the two-piece normal distribution with
    scale1 and scale2 parameters :math:`\sigma_{1}, \sigma_{2} > 0` and location parameter :math:`\mu`,
    and :math:`F_{l, L}^{u, U}` is the CDF of the generalised truncated and censored normal distribution.

    Parameters
    ----------
    obs : array_like
        The observed values.
    scale1 : array_like
        Scale parameter of the lower half of the forecast two-piece normal distribution.
    scale2 : array_like
        Scale parameter of the upper half of the forecast two-piece normal distribution.
    mu: array_like
        Location parameter of the forecast two-piece normal distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between 2pNormal(scale1, scale2, mu) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_2pnormal(0.0, 0.4, 2.0, 0.1)
    0.7243199144002115
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, scale1, scale2, location)
    params = (scale1, scale2, location)
    obs, scale1, scale2, location = map(xp.asarray, (obs, *params))
    # gtcnormal converts Python bounds and masses to float64 on NumPy.
    # Keep the default precision for lower-precision inputs to avoid rounding the tails.
    zero, one, inf = 0.0, 1.0, float("inf")
    if all(x.dtype == xp.float32 for x in (obs, scale1, scale2, location)):
        zero, one, inf = (
            xp.asarray(v, dtype=xp.float32, device=xp.device(obs))
            for v in (zero, one, inf)
        )
    d = obs - location
    umass = scale2 / (scale1 + scale2)
    z = xp.minimum(xp.zeros_like(d), d) / scale1
    s1 = scale1 * crps.gtcnormal(z, zero, one, -inf, zero, zero, umass, xp=xp)
    lmass = scale1 / (scale1 + scale2)
    z = xp.maximum(xp.zeros_like(d), d) / scale2
    s2 = scale2 * crps.gtcnormal(z, zero, one, zero, inf, lmass, zero, xp=xp)
    score = s1 + s2

    # Python floats become float64 arrays on NumPy. Round only the final score
    # so that highly asymmetric scales do not round a mass to one prematurely.
    if (
        obs.dtype == xp.float32
        and score.dtype != obs.dtype
        and all(
            type(p) is float or getattr(p, "dtype", None) == obs.dtype for p in params
        )
    ):
        return xp.astype(score, obs.dtype)
    return score


def crps_poisson(
    obs: "ArrayLike",
    mean: "ArrayLike",
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the Poisson distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F_{\lambda}, y) = (y - \lambda) (2F_{\lambda}(y) - 1)
        + 2 \lambda f_{\lambda}(\lfloor y \rfloor )
        - \lambda \exp (-2 \lambda) (I_{0} (2 \lambda) + I_{1} (2 \lambda)),

    where :math:`F_{\lambda}` is Poisson distribution function with mean parameter :math:`\lambda > 0`,
    and :math:`I_{0}` and :math:`I_{1}` are modified Bessel functions of the first kind.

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
    crps : array_like
        The CRPS between Pois(mean) and obs.

    References
    ----------
    .. [1] Wei, W., Held, L. (2014),
        Calibration tests for count data.
        TEST 23, 787-805. https://doi.org/10.1007/s11749-014-0380-8

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_poisson(1, 2)
    0.4991650450203817
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, mean)
    return crps.poisson(obs, mean, xp=xp)


def crps_t(
    obs: "ArrayLike",
    df: "ArrayLike",
    location: "ArrayLike" = 0.0,
    scale: "ArrayLike" = 1.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the student's t distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(F, y) = \sigma \left\{ \omega (2 F_{\nu} (\omega) - 1)
        + 2 f_{\nu} \left( \frac{\nu + \omega^{2}}{\nu - 1} \right)
        - \frac{2 \sqrt{\nu}}{\nu - 1} \frac{B(\frac{1}{2},
        \nu - \frac{1}{2})}{B(\frac{1}{2}, \frac{\nu}{2}^{2})}  \right\},

    where :math:`\omega = (y - \mu)/\sigma`, where :math:`\nu > 1, \mu`, and :math:`\sigma > 0` are the
    degrees of freedom, location, and scale parameters respectively of the Student's t
    distribution, and :math:`f_{\nu}` and :math:`F_{\nu}` are the PDF and CDF of the standard Student's
    t distribution with :math:`\nu` degrees of freedom.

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
    crps : array_like
        The CRPS between t(df, location, scale) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_t(0.0, 0.1, 0.4, 0.1)
    0.07687151141732129
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, df, location, scale)
    return crps.t(obs, df, location, scale, xp=xp)


def crps_uniform(
    obs: "ArrayLike",
    min: "ArrayLike",
    max: "ArrayLike",
    lmass: "ArrayLike" = 0.0,
    umass: "ArrayLike" = 0.0,
    *,
    backend: "Backend" = None,
) -> "ArrayLike":
    r"""Compute the closed form of the CRPS for the uniform distribution.

    It is based on the following formulation from [1]_:

    .. math::
        \mathrm{CRPS}(\mathcal{U}_{L}^{U}(l, u), y) = (u - l) \left\{ | \frac{y - l}{u - l}
        - F \left( \frac{y - l}{u - l} \right) |
        + F \left( \frac{y - l}{u - l} \right)^{2} (1 - L - U)
        - F \left( \frac{y - l}{u - l} \right) (1 - 2L) + \frac{(1 - L - U)^{2}}{3} + (1 - L)U \right\}

    where :math:`\mathcal{U}_{L}^{U}(l, u)` is the uniform distribution with lower bound :math:`l`,
    upper bound :math:`u > l`, point mass :math:`L` on the lower bound, and point mass :math:`U` on the upper bound.
    We must have that :math:`L, U \ge 0, L + U < 1`.

    Parameters
    ----------
    obs : array_like
        The observed values.
    min: array_like
        Lower bound of the forecast uniform distribution.
    max: array_like
        Upper bound of the forecast uniform distribution.
    lmass : array_like
        Point mass on the lower bound of the forecast uniform distribution.
    umass : array_like
        Point mass on the upper bound of the forecast uniform distribution.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    crps : array_like
        The CRPS between U(min, max, lmass, umass) and obs.

    References
    ----------
    .. [1] Jordan, A., Krüger, F., & Lerch, S. (2019).
        Evaluating Probabilistic Forecasts with scoringRules.
        Journal of Statistical Software, 90(12), 1-37.
        https://doi.org/10.18637/jss.v090.i12

    Examples
    --------
    >>> import scoringrules as sr
    >>> sr.crps_uniform(0.4, 0.0, 1.0, 0.0, 0.0)
    0.09333333333333332
    """
    resolve_backend_arg(backend)
    xp = get_namespace(obs, min, max, lmass, umass)
    return crps.uniform(obs, min, max, lmass, umass, xp=xp)


__all__ = [
    "crps_ensemble",
    "scrps_ensemble",
    "twcrps_ensemble",
    "owcrps_ensemble",
    "vrcrps_ensemble",
    "crps_quantile",
    "crps_beta",
    "crps_binomial",
    "crps_exponential",
    "crps_exponentialM",
    "crps_2pexponential",
    "crps_gamma",
    "crps_csg0",
    "crps_gev",
    "crps_gpd",
    "crps_gtclogistic",
    "crps_tlogistic",
    "crps_clogistic",
    "crps_gtcnormal",
    "crps_tnormal",
    "crps_cnormal",
    "crps_gtct",
    "crps_tt",
    "crps_ct",
    "crps_hypergeometric",
    "crps_laplace",
    "crps_logistic",
    "crps_loglaplace",
    "crps_loglogistic",
    "crps_lognormal",
    "crps_mixnorm",
    "crps_negbinom",
    "crps_normal",
    "crps_2pnormal",
    "crps_poisson",
    "crps_t",
    "crps_uniform",
]
