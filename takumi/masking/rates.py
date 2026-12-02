from __future__ import annotations

import math
import typing

import numpy as np

from takumi.masking import backend
from takumi.masking.context import CallContext
from takumi.masking.schedules import MaskSchedule
from takumi.masking.schedules import resolve_schedule


def _checked_rate(schedule: MaskSchedule, step: float, total: float) -> float:
    """The masking probability ``schedule(step, total)``, required in ``[0, 1]``.

    Calls the schedule itself rather than its raw ``rate``, so its ``eps``
    floor applies to what gets masked.

    Args:
        schedule (MaskSchedule): The schedule to evaluate.
        step (float): Timestep in ``[0, total]``.
        total (float): Number of timesteps, ``> 0``.

    Returns:
        float: The floored masking probability.

    Raises:
        ValueError: If the schedule returns a rate outside ``[0, 1]``.

    Example:
        >>> from takumi.masking import LinearSchedule
        >>> _checked_rate(LinearSchedule(eps=0), 1, 4)
        0.25
        >>> round(_checked_rate(LinearSchedule(eps=0.1), 1, 4), 3)  # 0.1 + 0.9 * 0.25
        0.325
    """
    p = float(schedule(float(step), float(total)))
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"schedule returned rate outside [0, 1]: {p}")
    return p


class RateDraw(typing.NamedTuple):
    """One call's rate, with the timesteps behind it and their ELBO weights.

    This is what calling a `RatePolicy` returns. A policy's `RatePolicy.draw`
    returns one directly when it has a notion of time; otherwise it returns
    just the rate, and the call wraps it with no timesteps and unit weights.

    Attributes:
        rate (float | np.ndarray of float, shape (B,)): The selection rate,
            shared or per row.
        timesteps (np.ndarray of float, shape (B,) | None): Each row's
            timestep in ``[0, 1]``, or None for a policy without time.
        weights (np.ndarray of float, shape (B,) | None): Each row's ELBO
            loss weight. ``draw`` may leave it None, which calling the
            policy turns into ones.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import CallContext, LinearSchedule
        >>> ctx = CallContext(rng=np.random.default_rng(0), batch_size=2,
        ...                   timestep=np.array([0.25, 0.5]))
        >>> policy = ScheduleRate(LinearSchedule(eps=0))  # no floor: p(t) = t
        >>> rate, timesteps, weights = policy(ctx)
        >>> rate.tolist(), weights.round(6).tolist()
        ([0.25, 0.5], [4.0, 2.0])
    """

    rate: typing.Union[float, np.ndarray]
    timesteps: typing.Optional[np.ndarray]
    weights: typing.Optional[np.ndarray]


class RatePolicy:
    """Produces the per-call fraction of eligible positions to select.

    Subclasses implement `draw`, returning the rate: a float in ``[0, 1]``
    shared by the whole batch, or a ``(B,)`` array with one rate per row.
    A policy with a notion of time returns a `RateDraw` instead, adding
    each row's timestep and ELBO loss weight. Calling the policy runs
    ``draw`` and always returns a checked `RateDraw`, so subclasses leave
    ``__call__`` alone. The rate is the *only* thing that varies between the
    fixed, Beta, sampler, and schedule maskers — everything downstream
    (selection, corruption) is shared.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import CallContext
        >>> class Alternating(RatePolicy):
        ...     def draw(self, ctx):
        ...         return np.resize([0.1, 0.9], ctx.batch_size)
        >>> ctx = CallContext(rng=np.random.default_rng(0), batch_size=3)
        >>> result = Alternating()(ctx)
        >>> result.rate.tolist(), result.timesteps, result.weights.tolist()
        ([0.1, 0.9, 0.1], None, [1.0, 1.0, 1.0])
    """

    def __call__(self, ctx: CallContext) -> RateDraw:
        """Run `draw` and return a checked `RateDraw`; `Corruptor` calls this.

        A bare rate from ``draw`` is wrapped with no timesteps, and missing
        weights become ones, so a policy without time trains with plain
        MLM loss.

        Args:
            ctx (CallContext): The call's RNG and call-time options.

        Returns:
            RateDraw: ``(rate, timesteps, weights)``; per-row values have
            shape ``(B,)``.

        Raises:
            ValueError: If a per-row rate, the timesteps, or the weights do
                not have one value per row.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import CallContext, FixedRate
            >>> ctx = CallContext(rng=np.random.default_rng(0), batch_size=2)
            >>> draw = FixedRate(0.15)(ctx)
            >>> draw.rate, draw.timesteps, draw.weights.tolist()
            (0.15, None, [1.0, 1.0])
        """
        out = self.draw(ctx)
        if not isinstance(out, RateDraw):
            out = RateDraw(out, None, None)
        rows = (ctx.batch_size,)
        if out.weights is None:
            out = out._replace(weights=np.ones(rows))
        if np.ndim(out.rate) != 0 and np.shape(out.rate) != rows:
            raise ValueError(
                f"per-row rate must have shape {rows}, got "
                f"{np.shape(out.rate)}"
            )
        for name in ("timesteps", "weights"):
            values = getattr(out, name)
            if values is not None and np.shape(values) != rows:
                raise ValueError(
                    f"{name} must have shape {rows}, got {np.shape(values)}"
                )
        return out

    def draw(
        self, ctx: CallContext
    ) -> typing.Union[float, np.ndarray, RateDraw]:
        """This call's rate; subclasses implement this.

        Args:
            ctx (CallContext): The call's RNG and call-time options.

        Returns:
            float | np.ndarray of float, shape (B,) | RateDraw: The rate, or
            a `RateDraw` that adds timesteps and ELBO weights.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import CallContext, FixedRate
            >>> FixedRate(0.15).draw(CallContext(rng=np.random.default_rng(0)))
            0.15
        """
        raise NotImplementedError


class FixedRate(RatePolicy):
    """Constant rate on every call.

    Args:
        rate (float): The rate, in ``(0, 1)``.

    Raises:
        ValueError: If ``rate`` is outside ``(0, 1)``.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import Bernoulli, Corruptor, MaskOnly
        >>> corruptor = Corruptor(FixedRate(0.5), Bernoulli(), MaskOnly(3), [0])
        >>> result = corruptor(np.full((4, 1000), 7), seed=0)
        >>> round(float(result.masked.mean()), 1)
        0.5
    """

    def __init__(self, rate: float):
        if not (0.0 < rate < 1.0):
            raise ValueError(f"rate must be in (0, 1), got {rate}")
        self._rate = float(rate)

    def draw(self, ctx: CallContext) -> float:
        """Return the constant rate.

        Args:
            ctx (CallContext): Ignored.

        Returns:
            float: The rate given at construction.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import CallContext
            >>> FixedRate(0.3).draw(CallContext(rng=np.random.default_rng(0)))
            0.3
        """
        return self._rate


class BetaRate(RatePolicy):
    """Rate drawn per call from ``Beta(mean * conc, (1 - mean) * conc)``.

    The distribution has mean ``mean`` and tightens around it as
    ``concentration`` grows. One rate is drawn per call and shared by the
    whole batch.

    Its ELBO weights are always 1, so it trains with plain MLM loss. The
    ELBO needs every masking level, but a Beta rarely draws high ones, so
    their weights would have to be huge. For the masked-diffusion ELBO, use
    `UniformTimestepRate` or `ScheduleRate` instead.

    Args:
        mean (float): Mean rate, in ``(0, 1)``.
        concentration (float): Sharpness, ``> 0``; ``mean = 0.5`` with
            ``concentration = 2`` is uniform on ``[0, 1]``.

    Raises:
        ValueError: If ``mean`` is outside ``(0, 1)`` or ``concentration``
            is not positive.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import CallContext
        >>> policy = BetaRate(mean=0.15, concentration=50.0)
        >>> rng = np.random.default_rng(0)
        >>> draws = [policy(CallContext(rng=rng)).rate for _ in range(2000)]
        >>> round(float(np.mean(draws)), 2)
        0.15
    """

    def __init__(self, mean: float, concentration: float):
        if not (math.isfinite(mean) and 0.0 < mean < 1.0):
            raise ValueError(f"mean must be in (0, 1), got {mean}")
        if not (math.isfinite(concentration) and concentration > 0.0):
            raise ValueError(
                f"concentration must be finite and > 0, got {concentration}"
            )
        self._alpha = float(mean * concentration)
        self._beta = float((1.0 - mean) * concentration)

    def draw(self, ctx: CallContext) -> float:
        """Draw one rate from the Beta distribution.

        Args:
            ctx (CallContext): Supplies ``ctx.rng``.

        Returns:
            float: A rate in ``(0, 1)``.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import CallContext
            >>> rate = BetaRate(0.3, 10.0).draw(CallContext(rng=np.random.default_rng(0)))
            >>> 0.0 < rate < 1.0
            True
        """
        return float(ctx.rng.beta(self._alpha, self._beta))


class TimestepRatePolicy(RatePolicy):
    """Base class for rate policies with a notion of time: diffusion rates.

    A subclass's `draw` returns a `RateDraw` with each row's timestep and
    ELBO weight. `MultiCorruptor` uses this class to tell diffusion
    modalities from MLM ones: linked modalities whose rate policies are
    instances of it are corrupted as diffusion, and linked modalities whose
    policies are not are corrupted as MLM. `ScheduleRate` and
    `UniformTimestepRate` are the built-in subclasses.

    Example:
        >>> from takumi.masking import BetaRate
        >>> isinstance(ScheduleRate(), TimestepRatePolicy)
        True
        >>> isinstance(BetaRate(0.15, 4.0), TimestepRatePolicy)
        False
    """


class ScheduleRate(TimestepRatePolicy):
    """Rate read from a diffusion `MaskSchedule` at a caller-given timestep.

    The call passes ``timestep=`` in ``[0, 1]``, a scalar or one per row:
    ``0`` masks nothing, whatever the schedule's ``eps``, so it conditions
    on a clean sequence, and with the built-in schedules ``1`` masks every
    eligible position. Each row's ELBO
    weight is the schedule's ``continuous_elbo_weight``, ``p'(t) / p(t)``,
    which estimates the ELBO when ``t`` is drawn uniformly from ``(0, 1]``;
    `UniformTimestepRate` draws it for you.

    Args:
        schedule (str | MaskSchedule | Callable[[float, float], float]):
            The schedule, evaluated with ``total = 1``; see
            `resolve_schedule`.

    Raises:
        ValueError: If the schedule cannot be resolved.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import Bernoulli, Corruptor, MaskOnly
        >>> corruptor = Corruptor(ScheduleRate(), Bernoulli(), MaskOnly(3), [0])
        >>> tokens = np.full((2, 6), 7)
        >>> result = corruptor(tokens, seed=0, timestep=np.array([0.0, 1.0]))
        >>> result.masked.sum(axis=1).tolist()
        [0, 6]
    """

    def __init__(
        self,
        schedule: typing.Union[str, typing.Callable] = "cosine",
    ):
        self.schedule = resolve_schedule(schedule)

    def rate_at(self, timestep: float) -> float:
        """Rate the schedule prescribes at ``timestep``, range-checked.

        Args:
            timestep (float): Timestep in ``[0, 1]``.

        Returns:
            float: Rate in ``[0, 1]``.

        Raises:
            ValueError: If ``timestep`` is out of range, or the schedule
                returns a rate outside ``[0, 1]``.

        Example:
            >>> from takumi.masking import LinearSchedule
            >>> ScheduleRate(LinearSchedule(eps=0)).rate_at(0.25)
            0.25
            >>> round(ScheduleRate("linear").rate_at(0.25), 5)  # default eps = 1e-3
            0.25075
        """
        if not (0.0 <= timestep <= 1.0):
            raise ValueError(f"timestep must be in [0, 1], got {timestep}")
        return _checked_rate(self.schedule, timestep, 1.0)

    def draw(self, ctx: CallContext) -> RateDraw:
        """Rate at ``ctx.timestep``, with each row's timestep and ELBO weight.

        A scalar timestep gives one rate shared by every row; a ``(B,)``
        timestep gives one per row. The weights are the schedule's
        ``continuous_elbo_weight``, ``p'(t) / p(t)``.

        Args:
            ctx (CallContext): Supplies ``ctx.timestep``, a scalar or a
                ``(B,)`` array in ``[0, 1]``, and ``ctx.batch_size``.

        Returns:
            RateDraw: ``(rate, timesteps, weights)``, with ``timesteps`` in
            ``[0, 1]``.

        Raises:
            ValueError: If ``ctx.timestep`` is missing or outside ``[0, 1]``.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import CallContext, CosineSchedule, LinearSchedule
            >>> ctx = CallContext(rng=np.random.default_rng(0), batch_size=2,
            ...                   timestep=np.array([0.25, 0.75]))
            >>> ScheduleRate(LinearSchedule(eps=0))(ctx).rate.tolist()
            [0.25, 0.75]
            >>> ctx.timestep = np.array([0.5, 1.0])
            >>> cosine = ScheduleRate(CosineSchedule(eps=0))
            >>> cosine(ctx).weights.round(3).tolist()  # p'(t) / p(t)
            [1.571, 0.0]
        """
        if ctx.timestep is None:
            raise ValueError(
                "ScheduleRate needs a timestep; pass timestep=... to the "
                "corruptor call"
            )
        timesteps = np.asarray(backend.to_numpy(ctx.timestep), dtype=np.float64)
        if timesteps.ndim == 0:
            rate = self.rate_at(float(timesteps))
            timesteps = np.full(ctx.batch_size, float(timesteps))
        else:
            rates = [self.rate_at(t) for t in timesteps.ravel()]
            rate = np.array(rates).reshape(timesteps.shape)
        weights = [
            self.schedule.continuous_elbo_weight(t, 1.0)
            for t in timesteps.ravel()
        ]
        weights = np.array(weights).reshape(timesteps.shape)
        return RateDraw(rate, timesteps, weights)


class UniformTimestepRate(TimestepRatePolicy):
    """Per-row rate from a `MaskSchedule` at a fresh ``t ~ U(0, 1]``.

    MaskGIT's training recipe: every sequence gets its own noise level, so
    one batch spans the whole schedule. ``t = 0`` is excluded, so with the
    built-in schedules every row gets a positive rate. Ignores
    ``ctx.timestep``; use `ScheduleRate` to pin the noise level.

    Args:
        schedule (str | MaskSchedule | Callable[[float, float], float]):
            The schedule, evaluated with ``total = 1``; see
            `resolve_schedule`.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import Corruptor, ExactCount, MaskOnly
        >>> corruptor = Corruptor(UniformTimestepRate(), ExactCount(), MaskOnly(3), [0])
        >>> result = corruptor(np.full((4, 10), 7), seed=0)
        >>> result.masked.sum(axis=1).tolist()  # each row its own rate
        [6, 10, 10, 10]
    """

    def __init__(
        self,
        schedule: typing.Union[str, typing.Callable] = "cosine",
    ):
        self.schedule = resolve_schedule(schedule)

    def draw(self, ctx: CallContext) -> RateDraw:
        """Draw each row's ``t``; return its rate and continuous ELBO weight.

        Args:
            ctx (CallContext): Supplies ``ctx.rng`` and ``ctx.batch_size``.

        Returns:
            RateDraw: ``(rate, timesteps, weights)``: one rate per row, in
            ``(0, 1]`` for the built-in schedules; the drawn ``t`` in
            ``(0, 1]``; and the schedule's ``continuous_elbo_weight`` at each.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import CallContext, LinearSchedule
            >>> ctx = CallContext(rng=np.random.default_rng(0), batch_size=3)
            >>> rate, t, weights = UniformTimestepRate(LinearSchedule(eps=0))(ctx)
            >>> bool(np.allclose(rate, t)), bool(np.allclose(weights, 1 / t))
            (True, True)
        """
        t = 1.0 - ctx.rng.random(ctx.batch_size)
        rate = np.array([_checked_rate(self.schedule, x, 1.0) for x in t])
        weights = np.array(
            [self.schedule.continuous_elbo_weight(x, 1.0) for x in t]
        )
        return RateDraw(rate, t, weights)


class SampledRate(RatePolicy):
    """Rate drawn from an external sampler's ``sample(rng, index)``.

    The sampler may return a scalar or a tuple; only the first element (the
    masking rate) is consumed here. Unlike the legacy categorical masker,
    the 80/10/10 corruption split is *not* taken from the sampler — it lives
    in the corruption scheme. Pass ``index`` to the corruptor call to pin a
    specific candidate (e.g. for evaluation at a fixed rate).

    Args:
        sampler (Any): An object with a ``sample(rng, index)`` method, such
            as `MLMProbabilitySampler`.

    Raises:
        ValueError: If ``sampler`` has no ``sample`` method.

    Example:
        >>> from takumi.masking import MLMProbabilitySampler
        >>> sampler = MLMProbabilitySampler([0.15, 0.4], [0.8, 0.8], [0.1, 0.1])
        >>> policy = SampledRate(sampler)
        >>> import numpy as np
        >>> from takumi.masking import CallContext
        >>> policy(CallContext(rng=np.random.default_rng(0), index=1)).rate
        0.4
    """

    def __init__(self, sampler: typing.Any):
        if not hasattr(sampler, "sample"):
            raise ValueError("sampler must have a sample(rng, index) method")
        self.sampler = sampler

    def draw(self, ctx: CallContext) -> float:
        """Ask the sampler for this call's rate.

        Args:
            ctx (CallContext): Supplies ``ctx.rng`` and ``ctx.index``,
                forwarded to ``sampler.sample``. The sampler draws from the
                call's shared generator, so its pick is independent of the
                selection draws that follow.

        Returns:
            float: The sampler's rate (the first element if it returns a
            tuple).

        Raises:
            ValueError: If the sampler returns a rate outside ``[0, 1]``.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import CallContext
            >>> class Half:
            ...     def sample(self, rng=None, index=None):
            ...         return 0.5
            >>> SampledRate(Half()).draw(CallContext(rng=np.random.default_rng(0)))
            0.5
        """
        result = self.sampler.sample(rng=ctx.rng, index=ctx.index)
        rate = float(result[0] if isinstance(result, tuple) else result)
        if not (0.0 <= rate <= 1.0):
            raise ValueError(f"sampler returned rate outside [0, 1]: {rate}")
        return rate
