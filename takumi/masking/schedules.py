from __future__ import annotations

import math
import typing


class MaskSchedule:
    """Maps a diffusion timestep to a masking probability in ``[0, 1]``.

    Subclasses implement ``rate(step, total)``, the raw curve, and may
    implement ``compute_slope`` with a closed form. Takumi masks with the
    schedule itself, ``schedule(step, total)``, which applies a floor:
    ``eps + (1 - eps) * rate`` for ``step > 0``, and exactly ``0`` at
    ``step = 0``, so ``t = 0`` always means clean data (a modality to
    condition on). The ELBO weights use the same floored curve. The floor
    keeps nearly-clean rows from masking almost nothing, which bounds their
    ELBO weight near ``1 / eps``; without it, the weights grow like
    ``1 / t`` and their variance is infinite. Instances are ordinary
    picklable objects, so a schedule can ride along to spawn-based
    DataLoader workers without the pickling problems that lambdas and
    local closures hit.

    Args:
        eps (float): Floor on the masking probability for ``t > 0``, in
            ``[0, 1)``. The default ``1e-3`` is MDLM's and LLaDA's; ``0``
            uses the raw curve.

    Raises:
        ValueError: If ``eps`` is outside ``[0, 1)``.

    Example:
        >>> class Quadratic(MaskSchedule):
        ...     def rate(self, step, total):
        ...         return (step / total) ** 2
        >>> Quadratic(eps=0)(5, 10)
        0.25
        >>> round(Quadratic(eps=0.1)(5, 10), 3)  # 0.1 + 0.9 * 0.25
        0.325
        >>> Quadratic(eps=0.1)(0, 10)  # t = 0 stays clean
        0.0
    """

    # A class-level default, so a subclass with its own __init__ that skips
    # super().__init__() still gets the default floor.
    eps = 1e-3

    def __init__(self, eps: float = 1e-3):
        if not (0.0 <= eps < 1.0):
            raise ValueError(f"eps must be in [0, 1), got {eps}")
        self.eps = float(eps)

    def rate(self, step: float, total: float) -> float:
        """The raw masking curve at ``step`` out of ``total``, before ``eps``.

        Subclasses implement this. Takumi never masks with it directly: it
        calls the schedule itself, which applies ``eps``.

        Args:
            step (float): Timestep in ``[0, total]``, on the same scale as
                ``total`` (not a fraction): ``0`` is clean, ``total`` fully
                noised.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: Probability in ``[0, 1]``. Built-in schedules give ``0``
            at ``step = 0`` and ``1`` at ``step = total``.

        Example:
            >>> LinearSchedule().rate(250, 1000)
            0.25
        """
        raise NotImplementedError

    def compute_slope(self, step: float, total: float) -> float:
        """The raw curve's slope ``p'(t)`` at ``t = step / total``.

        The derivative is with respect to the fraction ``t``, not the step,
        and of ``rate``, before ``eps``; the floored curve's slope is
        ``(1 - eps)`` times this, which ``continuous_elbo_weight`` applies.
        Together with ``rate`` this is all a schedule has to provide: the
        ELBO weights are generic formulas built from the two. The built-in
        schedules override it with closed forms; this default
        differentiates ``rate`` numerically, so a custom schedule needs no
        extra code.

        Args:
            step (float): Timestep in ``[0, total]``, on the same scale as
                ``total``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: ``dp/dt``; ``>= 0`` for a non-decreasing schedule.

        Example:
            >>> class Quadratic(MaskSchedule):
            ...     def rate(self, step, total):
            ...         return (step / total) ** 2
            >>> round(Quadratic().compute_slope(1, 2), 6)  # 2t at t = 0.5
            1.0
        """
        h = 1e-6 * total
        lo, hi = max(step - h, 0.0), min(step + h, total)
        rise = float(self.rate(hi, total) - self.rate(lo, total))
        return rise / ((hi - lo) / total)

    def continuous_elbo_weight(self, step: float, total: float) -> float:
        """Continuous-time ELBO weight ``p'(t) / p(t)``.

        With ``t`` drawn uniformly from ``(0, 1]``, the average of this
        weight times a row's summed masked-token cross-entropy estimates the
        negative ELBO (MDLM, Sahoo et al. 2024; MD4, Shi et al. 2024). It is
        the floored curve's slope over the floored curve,
        ``(1 - eps) * compute_slope / schedule(step, total)``, so schedules
        override ``rate`` and ``compute_slope``, not this.

        Args:
            step (float): Timestep in ``[0, total]``, on the same scale as
                ``total``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: Weight ``>= 0``; ``0`` at ``step = 0`` (the clean data)
            and wherever the rate is 0, since nothing is masked there.

        Example:
            >>> LinearSchedule(eps=0).continuous_elbo_weight(25, 100)  # 1 / t
            4.0
            >>> round(CosineSchedule(eps=0).continuous_elbo_weight(50, 100), 3)  # (pi/2) tan(pi/4)
            1.571
            >>> LinearSchedule(eps=0.5).continuous_elbo_weight(0, 100)  # clean data
            0.0
        """
        if step <= 0:
            return 0.0
        p = float(self(step, total))
        if p == 0.0:
            return 0.0
        slope = float(self.compute_slope(step, total))
        if math.isnan(slope) or slope < 0.0:
            raise ValueError(
                f"schedule slope at step {step}/{total} must be >= 0, got "
                f"{slope}; masking is absorbing, so the schedule may never go down"
            )
        return (1.0 - self.eps) * slope / p

    def inverse_rate(self, prob: float) -> float:
        """Inverse of the raw curve: ``t in [0, 1]`` where ``rate(t, 1) == prob``.

        Used by `exact_count_elbo_weight` to compute the probability that
        ``ceil(L * schedule(t, 1))`` equals a given count ``k``. Built-in
        schedules override this with closed forms; this default solves it by
        bisection, assuming a non-decreasing raw curve.

        Args:
            prob (float): Target raw probability in ``[0, 1]``.

        Returns:
            float: Timestep fraction ``t`` in ``[0, 1]``.

        Example:
            >>> round(CosineSchedule().inverse_rate(0.5), 6)  # 1/3
            0.333333
        """
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"prob must be in [0, 1], got {prob}")
        p0 = float(self.rate(0.0, 1.0))
        p1 = float(self.rate(1.0, 1.0))
        if p1 < p0:
            raise ValueError(
                "schedule must be non-decreasing to invert; got "
                f"rate(0, 1)={p0} > rate(1, 1)={p1}"
            )
        if prob <= p0:
            return 0.0
        if prob >= p1:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if float(self.rate(mid, 1.0)) < prob:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def exact_count_elbo_weight(self, count: int, total_eligible: int) -> float:
        """Exact any-order ELBO weight ``1 / (k * P(K = k))`` for exact-count masking.

        When a row has ``total_eligible = L`` eligible positions and masks
        ``K = ceil(L * schedule(t, 1))`` of them with ``t ~ U(0, 1]`` (as in
        `MaskGITMasker`), the exact any-order ELBO weights each masked token's
        cross-entropy by ``1 / (k * P(K = k))`` instead of the continuous
        Bernoulli weight ``p'(t) / p(t)`` (which diverges to infinity under
        ``ExactCount`` because ``K >= 1`` even as ``t -> 0``).

        Args:
            count (int): Number of masked positions ``k`` in the row.
            total_eligible (int): Number of eligible positions ``L`` in the row.

        Returns:
            float: Exact count-view ELBO weight, or ``0.0`` if ``count <= 0``,
            ``total_eligible <= 0``, or ``k`` has zero probability under this
            schedule.

        Raises:
            ValueError: If ``count > total_eligible``.

        Example:
            >>> LinearSchedule(eps=0).exact_count_elbo_weight(2, 10)  # L / k = 5
            5.0
            >>> round(CosineSchedule(eps=0).exact_count_elbo_weight(1, 10), 4)
            15.6817
        """
        if count <= 0 or total_eligible <= 0:
            return 0.0
        if count > total_eligible:
            raise ValueError(
                f"count ({count}) cannot exceed total_eligible ({total_eligible})"
            )

        def cdf(u: float) -> float:
            if u <= self.eps:
                return 0.0
            if u >= 1.0:
                return 1.0
            return self.inverse_rate((u - self.eps) / (1.0 - self.eps))

        prob = cdf(count / total_eligible) - cdf((count - 1) / total_eligible)
        if prob <= 0.0:
            return 0.0
        return 1.0 / (count * prob)

    def __call__(self, step: float, total: float) -> float:
        """Masking probability at ``step`` out of ``total``, floored by ``eps``.

        What takumi masks with: ``eps + (1 - eps) * rate(step, total)`` for
        ``step > 0``, exactly ``rate`` when ``eps`` is 0, and ``0`` at
        ``step = 0`` whatever ``eps`` is, so a modality at ``t = 0`` is
        clean. Training draws ``t`` from ``(0, 1]``, so it never lands on
        ``0`` and no weight changes.

        Args:
            step (float): Timestep in ``[0, total]``, on the same scale as
                ``total``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: ``0`` at ``step = 0``; in ``[eps, 1]`` after it for the
            built-in schedules.

        Example:
            >>> LinearSchedule(eps=0)(25, 100)
            0.25
            >>> round(LinearSchedule(eps=0.1)(1, 100), 3)  # never below eps after 0
            0.109
            >>> LinearSchedule(eps=0.1)(0, 100)  # t = 0 is clean
            0.0
        """
        if step <= 0:
            return 0.0
        return self.eps + (1.0 - self.eps) * self.rate(step, total)


class LinearSchedule(MaskSchedule):
    """``p(t) = t / T``.

    Takes ``eps``, a floor on the masking probability; see `MaskSchedule`.

    Example:
        >>> [LinearSchedule().rate(t, 4) for t in range(5)]
        [0.0, 0.25, 0.5, 0.75, 1.0]
    """

    def rate(self, step: float, total: float) -> float:
        """``step / total``; see `MaskSchedule.rate`.

        Args:
            step (float): Timestep in ``[0, total]``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: ``step / total``.

        Example:
            >>> LinearSchedule().rate(3, 4)
            0.75
        """
        return step / total

    def compute_slope(self, step: float, total: float) -> float:
        """``1`` everywhere; see `MaskSchedule.compute_slope`.

        A straight line rises at a constant rate, so its ELBO weight is
        ``1 / t``.

        Args:
            step (float): Timestep in ``[0, total]``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: ``1.0`` everywhere.

        Example:
            >>> LinearSchedule().compute_slope(25, 100)
            1.0
        """
        return 1.0

    def inverse_rate(self, prob: float) -> float:
        """``prob``; see `MaskSchedule.inverse_rate`."""
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"prob must be in [0, 1], got {prob}")
        return float(prob)


class CosineSchedule(MaskSchedule):
    """MaskGIT's ``gamma(r) = cos(r * pi / 2)``, with ``r = 1 - t / T``.

    MaskGIT counts ``r`` as decoding progress, so ``r = 0`` is fully
    masked; this module counts ``t`` as noise, so ``t = 0`` is unmasked.
    The mean rate over a uniform ``t`` is ``2 / pi``. Takes ``eps``, a
    floor on the masking probability; see `MaskSchedule`.

    Example:
        >>> [round(CosineSchedule().rate(t, 4), 3) for t in range(5)]
        [0.0, 0.383, 0.707, 0.924, 1.0]
    """

    def rate(self, step: float, total: float) -> float:
        """``sin((step / total) * pi / 2)`` = ``cos((1 - step / total) * pi / 2)``.

        Evaluating via ``sin`` avoids catastrophic cancellation near
        ``step = 0``, giving exact ``0.0`` at ``step = 0`` and exact ``1.0``
        at ``step = total``. See `MaskSchedule.rate`.

        Args:
            step (float): Timestep in ``[0, total]``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: Masking probability in ``[0, 1]``.

        Example:
            >>> round(CosineSchedule().rate(500, 1000), 3)
            0.707
            >>> CosineSchedule().rate(0, 1000), CosineSchedule().rate(1000, 1000)
            (0.0, 1.0)
        """
        return math.sin((step / total) * (math.pi / 2.0))

    def compute_slope(self, step: float, total: float) -> float:
        """Slope ``(pi / 2) * sin((1 - t) * pi / 2)``.

        See `MaskSchedule.compute_slope`. With ``u = (1 - t) * pi / 2``,
        ``p = cos(u)`` and ``du/dt = -pi / 2``, so the chain rule gives
        ``p' = -sin(u) * du/dt = (pi / 2) * sin(u)``.
        Dividing by ``p`` gives the ELBO weight ``(pi / 2) * tan(u)``.

        Args:
            step (float): Timestep in ``[0, total]``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: From ``pi / 2`` at ``t = 0`` down to ``0`` at ``t = 1``,
            where the curve flattens.

        Example:
            >>> round(CosineSchedule().compute_slope(50, 100), 3)
            1.111
        """
        return (math.pi / 2.0) * math.sin((1.0 - step / total) * (math.pi / 2.0))

    def inverse_rate(self, prob: float) -> float:
        """``(2 / pi) * asin(prob)``; see `MaskSchedule.inverse_rate`."""
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"prob must be in [0, 1], got {prob}")
        return (2.0 / math.pi) * math.asin(float(prob))


class SqrtSchedule(MaskSchedule):
    """``p(t) = sqrt(t / T)``.

    Takes ``eps``, a floor on the masking probability; see `MaskSchedule`.
    Its continuous ELBO weight's variance diverges as ``t -> 0`` even with
    the floor (slowly, like ``log(1 / t)``), because its slope is infinite
    at ``0``; with ``t ~ U(0, 1]`` that shows up as rare, very large row
    weights. Prefer linear or cosine when training on the ELBO.

    Example:
        >>> [SqrtSchedule().rate(t, 4) for t in (0, 1, 4)]
        [0.0, 0.5, 1.0]
    """

    def rate(self, step: float, total: float) -> float:
        """``sqrt(step / total)``; see `MaskSchedule.rate`.

        Args:
            step (float): Timestep in ``[0, total]``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: Masking probability in ``[0, 1]``.

        Example:
            >>> SqrtSchedule().rate(25, 100)
            0.5
        """
        return math.sqrt(step / total)

    def compute_slope(self, step: float, total: float) -> float:
        """``1 / (2 sqrt(t))``; see `MaskSchedule.compute_slope`.

        Dividing by ``p = sqrt(t)`` gives the ELBO weight ``1 / (2t)``.

        Args:
            step (float): Timestep in ``[0, total]``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: The slope; infinite at ``t = 0``, where the curve starts
            vertical.

        Example:
            >>> SqrtSchedule().compute_slope(25, 100)
            1.0
        """
        t = step / total
        return 1.0 / (2.0 * math.sqrt(t)) if t > 0 else math.inf

    def inverse_rate(self, prob: float) -> float:
        """``prob ** 2``; see `MaskSchedule.inverse_rate`."""
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"prob must be in [0, 1], got {prob}")
        return float(prob) ** 2


BUILTIN_SCHEDULES: typing.Dict[str, typing.Type[MaskSchedule]] = {
    "linear": LinearSchedule,
    "cosine": CosineSchedule,
    "sqrt": SqrtSchedule,
}


class CallableSchedule(MaskSchedule):
    """Adapts a bare ``(step, total) -> float`` callable to a MaskSchedule.

    `resolve_schedule` wraps a bare callable in this with the default
    floor; build one yourself to choose ``eps``. Its slope comes from
    `MaskSchedule.compute_slope`'s numerical default.

    Args:
        fn (Callable[[float, float], float]): The raw curve, ``0`` at
            ``step = 0`` and ``1`` at ``step = total``, non-decreasing.
        eps (float): Floor on the masking probability for ``t > 0``, in
            ``[0, 1)``; see `MaskSchedule`.

    Raises:
        ValueError: If ``eps`` is outside ``[0, 1)``.

    Example:
        >>> cubic = CallableSchedule(lambda step, total: (step / total) ** 3, eps=0)
        >>> cubic(0.5, 1.0)
        0.125
        >>> round(CallableSchedule(lambda step, total: (step / total) ** 3)(0.5, 1.0), 6)
        0.125875
    """

    def __init__(
        self,
        fn: typing.Callable[[float, float], float],
        eps: float = 1e-3,
    ):
        super().__init__(eps)
        self._fn = fn

    def rate(self, step: float, total: float) -> float:
        """Call the wrapped function; see `MaskSchedule.rate`.

        Args:
            step (float): Timestep in ``[0, total]``.
            total (float): Number of timesteps, ``> 0``.

        Returns:
            float: The function's result, coerced to ``float``.

        Example:
            >>> CallableSchedule(lambda step, total: 1).rate(0, 1)
            1.0
        """
        return float(self._fn(step, total))


def resolve_schedule(
    schedule: typing.Union[
        str, MaskSchedule, typing.Callable[[float, float], float]
    ],
) -> MaskSchedule:
    """Normalize a name / instance / callable into a `MaskSchedule`.

    Prefer built-in names or `MaskSchedule` subclasses when running under
    spawn-based DataLoader workers; a wrapped lambda is convenient but not
    picklable.

    Args:
        schedule (str | MaskSchedule | Callable[[float, float], float]): A
            built-in name (``"linear"``, ``"cosine"``, ``"sqrt"``), a
            schedule instance (returned as is), or a ``(step, total) ->
            float`` callable, wrapped in `CallableSchedule` with the
            default floor. Names and callables get ``eps = 1e-3``; pass an
            instance, such as ``CosineSchedule(eps=0)`` or
            ``CallableSchedule(fn, eps=0)``, to choose another.

    Returns:
        MaskSchedule: The resolved schedule.

    Raises:
        ValueError: If the name is unknown or the argument is none of the
            accepted kinds.

    Example:
        >>> type(resolve_schedule("cosine")).__name__
        'CosineSchedule'
        >>> resolve_schedule(lambda step, total: 0.5).rate(1, 2)
        0.5
    """
    if isinstance(schedule, str):
        try:
            return BUILTIN_SCHEDULES[schedule]()
        except KeyError:
            raise ValueError(
                f"unknown schedule {schedule!r}; choose one of "
                f"{sorted(BUILTIN_SCHEDULES)}, or pass a MaskSchedule "
                f"instance or a callable"
            ) from None
    if isinstance(schedule, MaskSchedule):
        return schedule
    if callable(schedule):
        return CallableSchedule(schedule)
    raise ValueError(
        "schedule must be a name, a MaskSchedule, or a callable; "
        f"got {type(schedule).__name__}"
    )
