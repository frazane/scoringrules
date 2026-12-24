"""An array-API namespace augmented with the special functions and helpers
scoringrules needs that the standard does not provide.

The wrapper delegates every standard array-API op to the framework namespace
inferred from the input arrays (via array-api-compat) and adds the missing
special functions and a few non-standard helpers (see ``extensions``)."""

import math

import numpy as np
from array_api_compat import array_namespace, is_array_api_obj, is_numpy_namespace
from array_api_compat import device as _device

# Elementwise math functions that the core may call on Python-scalar constants
# (e.g. ``xp.sqrt(2.0)``, ``xp.log(2)``). The array-API standard requires array
# arguments and torch's namespace rejects bare Python floats, whereas the old
# backend methods coerced them. We restore that leniency by wrapping these so a
# Python-scalar argument is evaluated in double precision and returned as a
# Python scalar (a no-op for arrays). A Python scalar is "weak" in numpy (NEP 50),
# jax and torch: it adopts the dtype of the array it is combined with, whereas a
# 0-d array of the framework's default dtype would upcast numpy float32 inputs
# to float64 and round constants like ``1/sqrt(2*pi)`` to float32 for torch
# float64 inputs.
_NUMPY_NAMES = {
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "asinh": "arcsinh",
    "acosh": "arccosh",
    "atanh": "arctanh",
}
_SCALAR_COERCE_FUNCS = frozenset(
    {
        "sqrt",
        "exp",
        "expm1",
        "log",
        "log1p",
        "log2",
        "log10",
        "abs",
        "floor",
        "ceil",
        "round",
        "trunc",
        "sign",
        "square",
        "reciprocal",
        "negative",
        "positive",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "isnan",
        "isinf",
        "isfinite",
    }
)


class ArrayAPINamespace:
    """A superset of an array-API namespace (bound to ``xp`` at call sites)."""

    def __init__(self, xp):
        self._xp = xp

    # --- standard ops: delegate everything else to the framework namespace ---
    def __getattr__(self, name):
        # Guard against infinite recursion if ``_xp`` is missing (e.g. a
        # partially-constructed instance): without it, ``self._xp`` would
        # re-enter __getattr__("_xp") forever.
        if name == "_xp":
            raise AttributeError("ArrayAPINamespace._xp is not set")
        attr = getattr(self._xp, name)
        if name in _SCALAR_COERCE_FUNCS and callable(attr):
            xp = self._xp
            keep_np_scalars = is_numpy_namespace(xp)

            def _scalar_tolerant(x, *args, **kwargs):
                # np.float64 subclasses float: on numpy, keep numpy scalars as
                # they are so 0-d results stay numpy scalars (with .shape/.dtype).
                if isinstance(x, (bool, int, float, complex)) and not (
                    keep_np_scalars and isinstance(x, np.generic)
                ):
                    if not args and not kwargs:
                        np_func = getattr(np, _NUMPY_NAMES.get(name, name))
                        return np_func(x).item()
                    x = xp.asarray(x)
                return attr(x, *args, **kwargs)

            return _scalar_tolerant
        return attr

    def asarray(self, obj, /, **kwargs):
        # Preserve identity for inputs that are already arrays of this namespace:
        # array-API ``torch.asarray`` drops ``requires_grad`` (and re-wrapping
        # loses autograd/device), so returning the input unchanged keeps
        # gradients flowing. Only coerce scalars/lists, or when dtype/copy/device
        # kwargs are explicitly requested.
        if is_array_api_obj(obj) and not kwargs:
            return obj
        return self._xp.asarray(obj, **kwargs)

    def device(self, x):
        """The device ``x`` lives on, for passing as ``device=`` to array-creation
        functions (``arange``/``zeros``/``ones``/``full``/``linspace``/...) so new
        arrays land next to the input instead of on the default (CPU) device.
        ``None`` for inputs without a device (e.g. traced jax arrays), which
        array creation treats as "default device"."""
        return _device(x)

    def float_dtype(self, x):
        """``x.dtype`` if it is real floating, else the framework's default real
        floating dtype. Use it as ``dtype=`` for created arrays that hold
        fractional values (weights, cdf levels, ...), so they follow the input's
        precision instead of silently defaulting to float32/float64."""
        if self._xp.isdtype(x.dtype, "real floating"):
            return x.dtype
        info = self._xp.__array_namespace_info__()
        return info.default_dtypes(device=self.device(x))["real floating"]

    def size(self, x):
        # The array-API standard does not expose a ``size`` free function and
        # array-api-compat's torch namespace lacks one; the element count is a
        # portable property of ``shape``.
        return math.prod(x.shape)

    # --- linear algebra (thin delegations so call sites stay mechanical) ---
    def norm(self, x, axis=None):
        # array-API standard spelling of the existing backends' linalg.norm
        # (equivalent for the L2/vector norm scoringrules uses).
        return self._xp.linalg.vector_norm(x, axis=axis)

    def inv(self, x):
        return self._xp.linalg.inv(x)

    def det(self, x):
        return self._xp.linalg.det(x)

    def cholesky(self, x):
        """Lower Cholesky factor, NaN (instead of an error) for matrices that are
        not positive definite."""
        from . import extensions

        return extensions.cholesky(self._xp, x)

    # --- non-standard helpers ---
    def gather(self, x, ind, axis):
        return self._xp.take_along_axis(x, ind, axis=axis)

    def apply_along_axis(self, func1d, x, axis):
        from . import extensions

        return extensions.apply_along_axis(self._xp, func1d, x, axis)

    def quantile(self, x, q, /, *, axis=None, keepdims=False):
        from . import extensions

        return extensions.quantile(self._xp, x, q, axis=axis, keepdims=keepdims)

    # --- special functions (native-first, scipy fallback) ---
    def erf(self, x):
        from . import extensions

        return extensions.erf(self._xp, x)

    def gamma(self, x):
        from . import extensions

        return extensions.gamma(self._xp, x)

    def gammaln(self, x):
        from . import extensions

        return extensions.gammaln(self._xp, x)

    def gammainc(self, x, y):
        from . import extensions

        return extensions.gammainc(self._xp, x, y)

    def gammalinc(self, x, y):
        from . import extensions

        return extensions.gammalinc(self._xp, x, y)

    def gammauinc(self, x, y):
        from . import extensions

        return extensions.gammauinc(self._xp, x, y)

    def beta(self, x, y):
        from . import extensions

        return extensions.beta(self._xp, x, y)

    def betainc(self, x, y, z):
        from . import extensions

        return extensions.betainc(self._xp, x, y, z)

    def mbessel0(self, x):
        from . import extensions

        return extensions.mbessel0(self._xp, x)

    def mbessel1(self, x):
        from . import extensions

        return extensions.mbessel1(self._xp, x)

    def hypergeometric(self, a, b, c, z):
        from . import extensions

        return extensions.hypergeometric(self._xp, a, b, c, z)

    def expi(self, x):
        from . import extensions

        return extensions.expi(self._xp, x)

    def comb(self, n, k):
        from . import extensions

        return extensions.comb(self._xp, n, k)

    def factorial(self, n):
        from . import extensions

        return extensions.factorial(self._xp, n)


_NUMPY_NS = ArrayAPINamespace(array_namespace(np.empty(0)))


def get_namespace(*arrays):
    """Return the augmented array-API namespace for ``arrays``.

    - all-scalar / list / ``None`` inputs (no recognised array) -> numpy;
    - arrays from one framework -> that framework's namespace;
    - arrays from different frameworks -> ``ValueError``.
    """
    candidates = [a for a in arrays if is_array_api_obj(a)]
    if not candidates:
        return _NUMPY_NS
    try:
        xp = array_namespace(*candidates)
    except TypeError as err:  # array-api-compat raises on multiple namespaces
        raise ValueError(
            "Inputs come from multiple array frameworks; convert all inputs to a "
            "single framework (e.g. all numpy, all jax, or all torch)."
        ) from err
    return ArrayAPINamespace(xp)
