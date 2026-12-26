import typing as tp

if tp.TYPE_CHECKING:
    from scoringrules.core.typing import Array, ArrayLike


def brier_score(obs: "ArrayLike", fct: "ArrayLike") -> "Array":
    """Compute the Brier Score for predicted probabilities of events."""
    return (fct - obs) ** 2


def rps_score(obs: "ArrayLike", fct: "ArrayLike", *, xp) -> "Array":
    """Compute the Ranked Probability Score for ordinal categorical forecasts."""
    return xp.sum(
        (xp.cumulative_sum(fct, axis=-1) - xp.cumulative_sum(obs, axis=-1)) ** 2,
        axis=-1,
    )


def log_score(obs: "ArrayLike", fct: "ArrayLike", *, xp) -> "Array":
    """Compute the Log Score for predicted probabilities of binary events."""
    # Avoid losing small probabilities in (1 + p) - 1 or 1 - p. Mask before
    # taking logs so the unused branch has a finite gradient at p = 0 and 1.
    log_p = xp.log(xp.where(obs == 1, fct, 1.0))
    log_q = xp.log1p(-xp.where(obs == 0, fct, 0.0))
    return xp.where(xp.isnan(obs), float("nan"), -log_p - log_q)


def rls_score(obs: "ArrayLike", fct: "ArrayLike", *, xp) -> "Array":
    """Compute the Ranked Logarithmic Score for ordinal categorical forecasts."""
    return xp.sum(
        log_score(
            xp.cumulative_sum(obs, axis=-1), xp.cumulative_sum(fct, axis=-1), xp=xp
        ),
        axis=-1,
    )
