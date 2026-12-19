import typing as tp

from array_api_compat import is_jax_array

from scoringrules._dispatch import (
    gufunc_inputs_supported,
    resolve_backend_arg,
    use_numba,
)
from scoringrules.backend import get_namespace
from scoringrules.core import variogram
from scoringrules.core.utils import (
    apply_nan_policy_ens_mv,
    asarray_like,
    estimator_check,
    multivariate_array_check,
    multivariate_weight_check,
    mv_weighted_score_weights,
)

if tp.TYPE_CHECKING:
    from scoringrules.core.typing import Array, Backend, NanPolicy


def _dimension_weights(w, obs, fct, *, xp):
    """``w`` as an array like ``fct`` (float dtype, device), or equal weights of
    shape ``(..., D, D)``."""
    if w is None:
        D = fct.shape[-1]
        return xp.ones(
            obs.shape + (D,), dtype=xp.float_dtype(fct), device=xp.device(fct)
        )
    return asarray_like(w, fct, xp=xp)


_VS_ESTIMATORS = ("nrg", "fair")


def vs_ensemble(
    obs: "Array",
    fct: "Array",
    w: "Array" = None,
    m_axis: int = -2,
    v_axis: int = -1,
    *,
    ens_w: "Array" = None,
    p: float = 0.5,
    estimator: str = "nrg",
    nan_policy: "NanPolicy" = "propagate",
    backend: "Backend" = None,
) -> "Array":
    r"""Compute the Variogram Score for a finite multivariate ensemble.

    For a :math:`D`-variate ensemble the Variogram Score [1]_ is defined as:

    .. math::
        \text{VS}_{p}(F_{ens}, \mathbf{y})= \sum_{i=1}^{d} \sum_{j=1}^{d} w_{i,j}
        \left( \frac{1}{M} \sum_{m=1}^{M} | x_{m,i} - x_{m,j} |^{p} - | y_{i} - y_{j} |^{p} \right)^{2},

    where :math:`\mathbf{X}` and :math:`\mathbf{X'}` are independently sampled ensembles from from :math:`F`.


    Parameters
    ----------
    obs : array_like
        The observed values, where the variables dimension is by default the last axis.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the second last axis and the variables dimension by the last axis.
    w : array_like
        The weights assigned to pairs of dimensions. Must be of shape (..., D, D), where
        D is the dimension, so that the weights are in the last two axes.
    m_axis : int
        The axis corresponding to the ensemble dimension. Defaults to -2.
    v_axis : int
        The axis corresponding to the variables dimension. Defaults to -1.
    ens_w : array_like
        Weights assigned to the ensemble members. Array with one less dimension than fct (without the v_axis dimension).
        Default is equal weighting. Weights are normalised so that they sum to one across the ensemble members.
    p : float
        The order of the Variogram Score. Typical values are 0.5, 1.0 or 2.0. Defaults to 0.5.
    estimator : str
        The variogram score estimator to be used.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        A NaN in any variable or ensemble weight invalidates the member.
        'propagate' lets NaNs propagate, 'omit' gives invalid members zero
        weight and renormalises the rest, and 'raise' errors on NaNs.
        Missing observations are not omitted.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    vs_ensemble : array_like
        The computed Variogram Score.

    References
    ----------
    .. [1] Scheuerer, M., and T. M. Hamill (2015),
        Variogram-Based Proper Scoring Rules for Probabilistic Forecasts of Multivariate Quantities.
        Mon. Wea. Rev., 143, 1321-1334, https://doi.org/10.1175/MWR-D-14-00269.1.

    Examples
    --------
    >>> import numpy as np
    >>> import scoringrules as sr
    >>> rng = np.random.default_rng(123)
    >>> obs = rng.normal(size=(3, 5))
    >>> fct = rng.normal(size=(3, 10, 5))
    >>> sr.vs_ensemble(obs, fct)
    array([ 8.65630139,  6.84693866, 19.52993307])
    """
    resolve_backend_arg(backend)
    numba = use_numba(("vs_ensemble", estimator), backend, obs, fct, aux=(w, ens_w, p))
    xp = get_namespace(obs, fct)
    obs, fct = multivariate_array_check(obs, fct, m_axis, v_axis, xp=xp)
    obs, fct, ens_w = apply_nan_policy_ens_mv(
        obs, fct, nan_policy, ens_w, m_axis=m_axis, v_axis=v_axis, xp=xp
    )
    w = _dimension_weights(w, obs, fct, xp=xp)
    if ens_w is not None:
        # The NaN policy already moved the ensemble axis last.
        ens_w = multivariate_weight_check(ens_w, fct, -2, -1, xp=xp)

    if numba:
        estimator_check(estimator, _VS_ESTIMATORS)
        if ens_w is None:
            return variogram.estimator_gufuncs[estimator](obs, fct, w, p)
        return variogram.estimator_gufuncs_w[estimator](obs, fct, w, ens_w, p)
    if ens_w is None:
        return variogram.vs(obs, fct, w, p, estimator=estimator, xp=xp)
    return variogram.vs_w(obs, fct, w, ens_w, p, estimator=estimator, xp=xp)


def twvs_ensemble(
    obs: "Array",
    fct: "Array",
    v_func: tp.Callable,
    w: "Array" = None,
    m_axis: int = -2,
    v_axis: int = -1,
    *,
    ens_w: "Array" = None,
    p: float = 0.5,
    estimator: str = "nrg",
    nan_policy: "NanPolicy" = "propagate",
    backend: "Backend" = None,
) -> "Array":
    r"""Compute the Threshold-Weighted Variogram Score (twVS) for a finite multivariate ensemble.

    Computation is performed using the ensemble representation of the twVS in [1]_,

    .. math::
        \mathrm{twVS}(F_{ens}, \mathbf{y}) = \sum_{i,j=1}^{D}(|v(\mathbf{y})_i - v(\mathbf{y})_{j}|^{p}
        - \frac{1}{M} \sum_{m=1}^{M}|v(\mathbf{x}_{m})_{i} - v(\mathbf{x}_{m})_{j}|^{p})^{2},

    where :math:`F_{ens}` is the ensemble forecast :math:`\mathbf{x}_{1}, \dots, \mathbf{x}_{M}` with
    :math:`M` members, and :math:`v` is the chaining function used to target particular outcomes.

    Parameters
    ----------
    obs : array_like
        The observed values, where the variables dimension is by default the last axis.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the second last axis and the variables dimension by the last axis.
    w : array_like
        The weights assigned to pairs of dimensions. Must be of shape (..., D, D), where
        D is the dimension, so that the weights are in the last two axes.
    v_func : callable, array_like -> array_like
        Chaining function used to emphasise particular outcomes.
    m_axis : int
        The axis corresponding to the ensemble dimension. Defaults to -2.
    v_axis : int
        The axis corresponding to the variables dimension. Defaults to -1.
    ens_w : array_like
        Weights assigned to the ensemble members. Array with one less dimension than fct (without the v_axis dimension).
        Default is equal weighting. Weights are normalised so that they sum to one across the ensemble members.
    p : float
        The order of the Variogram Score. Typical values are 0.5, 1.0 or 2.0. Defaults to 0.5.
    estimator : str
        The variogram score estimator to be used.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        A NaN in any variable or ensemble weight invalidates the member.
        'propagate' lets NaNs propagate, 'omit' gives invalid members zero
        weight and renormalises the rest, and 'raise' errors on NaNs.
        Missing observations are not omitted.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    twvs_ensemble : array_like
        The computed Threshold-Weighted Variogram Score.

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
    >>> obs = rng.normal(size=(3, 5))
    >>> fct = rng.normal(size=(3, 10, 5))
    >>> sr.twvs_ensemble(obs, fct, lambda x: np.maximum(x, -0.2))
    array([5.94996894, 4.72029765, 6.08947229])
    """
    # warns here, at the user's call; the score called below does not
    backend = resolve_backend_arg(backend)
    xp = get_namespace(obs, fct)

    def chain(x, axis):
        # An indicator may turn NaN into False, and a projection may drop
        # the affected variable. Retain missingness for the whole vector.
        mask = xp.isnan(xp.asarray(x))
        transformed = v_func(x)
        if not is_jax_array(mask) and not xp.any(mask):
            return transformed
        return xp.where(
            xp.any(mask, axis=axis, keepdims=True), float("nan"), transformed
        )

    ndim = xp.asarray(fct).ndim
    m = m_axis if m_axis >= 0 else ndim + m_axis
    v = v_axis if v_axis >= 0 else ndim + v_axis
    obs, fct = chain(obs, v - (m < v)), chain(fct, v)
    return vs_ensemble(
        obs,
        fct,
        w,
        m_axis,
        v_axis,
        ens_w=ens_w,
        p=p,
        estimator=estimator,
        nan_policy=nan_policy,
        backend=backend,
    )


def _outcome_weights(obs, fct, w_func, ens_w, nan_policy, *, xp):
    if nan_policy == "omit":
        # The zero placeholders may be outside the domain of w_func. Evaluate
        # it at the observation instead for members carrying no weight.
        fct = xp.where(ens_w[..., None] == 0, obs[..., None, :], fct)
    return mv_weighted_score_weights(obs, fct, w_func, xp=xp)


def owvs_ensemble(
    obs: "Array",
    fct: "Array",
    w_func: tp.Callable,
    w: "Array" = None,
    m_axis: int = -2,
    v_axis: int = -1,
    *,
    ens_w: "Array" = None,
    p: float = 0.5,
    nan_policy: "NanPolicy" = "propagate",
    backend: "Backend" = None,
) -> "Array":
    r"""Compute the Outcome-Weighted Variogram Score (owVS) for a finite multivariate ensemble.

    Computation is performed using the ensemble representation of the owVS in
    [Allen et al. (2022)](https://arxiv.org/abs/2202.12732):

    .. math::
        \begin{split}
            \mathrm{owVS}(F_{ens}, \mathbf{y}) = & \frac{1}{M \bar{w}} \sum_{m=1}^{M} \sum_{i,j=1}^{D}(|y_{i} - y_{j}|^{p}
                - |x_{m,i} - x_{m,j}|^{p})^{2} w(\mathbf{x}_{m}) w(\mathbf{y}) \\
                & - \frac{1}{2 M^{2} \bar{w}^{2}} \sum_{k,m=1}^{M} \sum_{i,j=1}^{D} \left( |x_{k,i}
                - x_{k,j}|^{p} - |x_{m,i} - x_{m,j}|^{p} \right)^{2} w(\mathbf{x}_{k}) w(\mathbf{x}_{m}) w(\mathbf{y}),
        \end{split}

    where :math:`F_{ens}` is the ensemble forecast :math:`\mathbf{x}_{1}, \dots, \mathbf{x}_{M}` with
    :math:`M` members, :math:`w` is the chosen weight function, and :math:`\bar{w} = \sum_{m=1}^{M}w(\mathbf{x}_{m})/M`.

    Parameters
    ----------
    obs : array_like
        The observed values, where the variables dimension is by default the last axis.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the second last axis and the variables dimension by the last axis.
    w_func : callable, array_like -> array_like
        Weight function used to emphasise particular outcomes.
    w : array_like
        The weights assigned to pairs of dimensions. Must be of shape (..., D, D), where
        D is the dimension, so that the weights are in the last two axes.
    m_axis : int
        The axis corresponding to the ensemble dimension. Defaults to -2.
    v_axis : int
        The axis corresponding to the variables dimension. Defaults to -1.
    ens_w : array_like
        Weights assigned to the ensemble members. Array with one less dimension than fct (without the v_axis dimension).
        Default is equal weighting. Weights are normalised so that they sum to one across the ensemble members.
    p : float
        The order of the Variogram Score. Typical values are 0.5, 1.0 or 2.0. Defaults to 0.5.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        A NaN in any variable or ensemble weight invalidates the member.
        'propagate' lets NaNs propagate, 'omit' gives invalid members zero
        weight and renormalises the rest, and 'raise' errors on NaNs.
        Missing observations are not omitted.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    owvs_ensemble : array_like
        The computed Outcome-Weighted Variogram Score.

    Examples
    --------
    >>> import numpy as np
    >>> import scoringrules as sr
    >>> rng = np.random.default_rng(123)
    >>> obs = rng.normal(size=(3, 5))
    >>> fct = rng.normal(size=(3, 10, 5))
    >>> sr.owvs_ensemble(obs, fct, lambda x: x.mean() + 1.0)
    array([ 9.86816636,  6.75532522, 19.59353723])
    """
    resolve_backend_arg(backend)
    numba = use_numba("owvs_ensemble", backend, obs, fct, aux=(w, ens_w, p))
    xp = get_namespace(obs, fct)
    obs, fct = multivariate_array_check(obs, fct, m_axis, v_axis, xp=xp)
    obs, fct, ens_w = apply_nan_policy_ens_mv(
        obs, fct, nan_policy, ens_w, m_axis=m_axis, v_axis=v_axis, xp=xp
    )
    obs_w, fct_w = _outcome_weights(obs, fct, w_func, ens_w, nan_policy, xp=xp)
    numba = numba and gufunc_inputs_supported(obs_w, fct_w)  # e.g. masked w_func output
    w = _dimension_weights(w, obs, fct, xp=xp)
    if ens_w is not None:
        ens_w = multivariate_weight_check(ens_w, fct, -2, -1, xp=xp)

    if numba:
        if ens_w is None:
            return variogram.estimator_gufuncs["ownrg"](obs, fct, w, obs_w, fct_w, p)
        return variogram.estimator_gufuncs_w["ownrg"](
            obs, fct, w, obs_w, fct_w, ens_w, p
        )
    if ens_w is None:
        return variogram.owvs(obs, fct, w, obs_w, fct_w, p=p, xp=xp)
    return variogram.owvs_w(obs, fct, w, obs_w, fct_w, ens_w, p=p, xp=xp)


def vrvs_ensemble(
    obs: "Array",
    fct: "Array",
    w_func: tp.Callable,
    w: "Array" = None,
    m_axis: int = -2,
    v_axis: int = -1,
    *,
    ens_w: "Array" = None,
    p: float = 0.5,
    nan_policy: "NanPolicy" = "propagate",
    backend: "Backend" = None,
) -> "Array":
    r"""Compute the Vertically Re-scaled Variogram Score (vrVS) for a finite multivariate ensemble.

    Computation is performed using the ensemble representation of the vrVS in
    [Allen et al. (2022)](https://arxiv.org/abs/2202.12732):

    .. math::
        \begin{split}
            \mathrm{vrVS}(F_{ens}, \mathbf{y}) = & \frac{1}{M} \sum_{m=1}^{M} \sum_{i,j=1}^{D}(|y_{i} - y_{j}|^{p}
                - |x_{m,i} - x_{m,j}|^{p})^{2} w(\mathbf{x}_{m}) w(\mathbf{y}) \\
                & - \frac{1}{2 M^{2}} \sum_{k,m=1}^{M} \sum_{i,j=1}^{D} \left( |x_{k,i} - x_{k,j}|^{p} - |x_{m,i}
                - x_{m,j}|^{p} \right)^{2} w(\mathbf{x}_{k}) w(\mathbf{x}_{m})) \\
                & + \left( \frac{1}{M} \sum_{m = 1}^{M} \sum_{i,j=1}^{D}(|x_{m,i} - x_{m,j}|^{p} w(\mathbf{x}_{m})
                - \sum_{i,j=1}^{D}(|y_{i} - y_{j}|^{p} w(\mathbf{y}) \right) \left( \frac{1}{M} \sum_{m = 1}^{M} w(\mathbf{x}_{m}) - w(\mathbf{y}) \right),
        \end{split}

    where :math:`F_{ens}` is the ensemble forecast :math:`\mathbf{x}_{1}, \dots, \mathbf{x}_{M}` with
    :math:`M` members, :math:`w` is the chosen weight function, and :math:`\bar{w} = \sum_{m=1}^{M}w(\mathbf{x}_{m})/M`.

    Parameters
    ----------
    obs : array_like
        The observed values, where the variables dimension is by default the last axis.
    fct : array_like
        The predicted forecast ensemble, where the ensemble dimension is by default
        represented by the second last axis and the variables dimension by the last axis.
    w_func : callable, array_like -> array_like
        Weight function used to emphasise particular outcomes.
    w : array_like
        The weights assigned to pairs of dimensions. Must be of shape (..., D, D), where
        D is the dimension, so that the weights are in the last two axes.
    m_axis : int
        The axis corresponding to the ensemble dimension. Defaults to -2.
    v_axis : int
        The axis corresponding to the variables dimension. Defaults to -1.
    ens_w : array_like
        Weights assigned to the ensemble members. Array with one less dimension than fct (without the v_axis dimension).
        Default is equal weighting. Weights are normalised so that they sum to one across the ensemble members.
    p : float
        The order of the Variogram Score. Typical values are 0.5, 1.0 or 2.0. Defaults to 0.5.
    nan_policy : {'propagate', 'omit', 'raise'}, default 'propagate'
        A NaN in any variable or ensemble weight invalidates the member.
        'propagate' lets NaNs propagate, 'omit' gives invalid members zero
        weight and renormalises the rest, and 'raise' errors on NaNs.
        Missing observations are not omitted.
    backend : str, optional
        Deprecated, removed in 1.0. The array framework is inferred from the inputs;
        use ``scoringrules.set_config`` or ``scoringrules.config_context`` to control
        numba.

    Returns
    -------
    vrvs_ensemble : array_like
        The computed Vertically Re-scaled Variogram Score.

    Examples
    --------
    >>> import numpy as np
    >>> import scoringrules as sr
    >>> rng = np.random.default_rng(123)
    >>> obs = rng.normal(size=(3, 5))
    >>> fct = rng.normal(size=(3, 10, 5))
    >>> sr.vrvs_ensemble(obs, fct, lambda x: x.max() + 1.0)
    array([46.48256493, 57.90759816, 92.37153472])
    """
    resolve_backend_arg(backend)
    numba = use_numba("vrvs_ensemble", backend, obs, fct, aux=(w, ens_w, p))
    xp = get_namespace(obs, fct)
    obs, fct = multivariate_array_check(obs, fct, m_axis, v_axis, xp=xp)
    obs, fct, ens_w = apply_nan_policy_ens_mv(
        obs, fct, nan_policy, ens_w, m_axis=m_axis, v_axis=v_axis, xp=xp
    )
    obs_w, fct_w = _outcome_weights(obs, fct, w_func, ens_w, nan_policy, xp=xp)
    numba = numba and gufunc_inputs_supported(obs_w, fct_w)  # e.g. masked w_func output
    w = _dimension_weights(w, obs, fct, xp=xp)
    if ens_w is not None:
        ens_w = multivariate_weight_check(ens_w, fct, -2, -1, xp=xp)

    if numba:
        if ens_w is None:
            return variogram.estimator_gufuncs["vrnrg"](obs, fct, w, obs_w, fct_w, p)
        return variogram.estimator_gufuncs_w["vrnrg"](
            obs, fct, w, obs_w, fct_w, ens_w, p
        )
    if ens_w is None:
        return variogram.vrvs(obs, fct, w, obs_w, fct_w, p=p, xp=xp)
    return variogram.vrvs_w(obs, fct, w, obs_w, fct_w, ens_w, p=p, xp=xp)
