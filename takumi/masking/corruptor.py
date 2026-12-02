from __future__ import annotations

import typing

import numpy as np

from takumi.masking import backend
from takumi.masking.context import CallContext
from takumi.masking.rates import RateDraw
from takumi.masking.rates import RatePolicy
from takumi.masking.rates import TimestepRatePolicy
from takumi.masking.rates import UniformTimestepRate
from takumi.masking.schemes import CorruptionScheme
from takumi.masking.schemes import MaskOnly
from takumi.masking.schemes import SplitMasks
from takumi.masking.selectors import Bernoulli
from takumi.masking.selectors import ExactCount
from takumi.masking.selectors import Selector
from takumi.masking.selectors import coerce_focus
from takumi.masking.utils import build_excluded_mask
from takumi.masking.utils import labels_like


class MaskingResult(typing.NamedTuple):
    """Everything a corruption call produces.

    ``masked``, ``mutated``, and ``kept`` are boolean masks that partition
    the selected positions (mutually exclusive; their union is the full set
    of positions where ``labels != -100``). The five mask-and-token fields
    and ``weights`` share the input's shape and type; ``timesteps`` holds
    one float32 value per row, in the input's type.

    Attributes:
        sequences (np.ndarray | ArrayLike of int, shape (B, L)): The
            corrupted tokens.
        labels (np.ndarray | ArrayLike of int, shape (B, L)): The original
            token at every selected position, ``-100`` elsewhere. Unsigned
            inputs come back as int64 so ``-100`` fits.
        masked (np.ndarray | ArrayLike of bool, shape (B, L)): Replaced with
            the mask token.
        mutated (np.ndarray | ArrayLike of bool, shape (B, L)): Replaced
            with a random valid token.
        kept (np.ndarray | ArrayLike of bool, shape (B, L)): Selected but
            unchanged.
        timesteps (np.ndarray | ArrayLike of float32, shape (B,) | None):
            Each row's timestep in ``[0, 1]``; None for rates without time.
            Feed it to a time-conditioned model.
        weights (np.ndarray | ArrayLike of float32, shape (B, L)): Each
            token's ELBO loss weight, to multiply its cross-entropy by: its
            row's weight, repeated along the row, so it flattens like
            ``labels`` for `elbo_loss`. Ones for rates without time. A
            `TimestepRatePolicy` is only accepted where the weights are
            exact: with `MaskOnly` and either `Bernoulli` selection, as in
            MDLM (Sahoo et al., 2024), or, for `UniformTimestepRate`,
            `ExactCount`, as in MaskGIT.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import Bernoulli, FixedRate, MaskOnly
        >>> corruptor = Corruptor(FixedRate(0.5), Bernoulli(), MaskOnly(3), [0])
        >>> result = corruptor(np.full((2, 4), 7), seed=0)
        >>> selected = result.labels != -100
        >>> bool((selected == (result.masked | result.mutated | result.kept)).all())
        True
        >>> result.timesteps, result.weights.tolist()  # FixedRate has no time
        (None, [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    """

    sequences: typing.Union[np.ndarray, backend.ArrayLike]
    labels: typing.Union[np.ndarray, backend.ArrayLike]
    masked: typing.Union[np.ndarray, backend.ArrayLike]
    mutated: typing.Union[np.ndarray, backend.ArrayLike]
    kept: typing.Union[np.ndarray, backend.ArrayLike]
    timesteps: typing.Union[np.ndarray, backend.ArrayLike, None]
    weights: typing.Union[np.ndarray, backend.ArrayLike]


class Corruptor:
    """Composable corruptor for MLM, masked diffusion, and MaskGIT training.

    It is built from three orthogonal strategies, and a call is always the
    same pipeline, with each stage swappable:

    1. **rate** (`RatePolicy`) — the fraction of eligible positions to
       select, per call or per row (fixed / Beta / sampler / diffusion
       schedule).
    2. **select** (`Selector`) — which eligible positions to take given the
       rate (independent Bernoulli / focus-biased / contiguous spans /
       exact count).
    3. **corrupt** (`CorruptionScheme`) — what to do with them (80/10/10
       mixed / mask-only).

    Every legacy masker is one composition of these; see
    `takumi.masking.presets` for the named shortcuts.

    Calling the corruptor runs the whole pipeline. A caller that needs to
    act between selection and corruption runs the stages itself, on NumPy
    arrays: the ``rate`` policy, `eligible_mask`, the ``select`` strategy,
    then `corrupt_positions`, which can also force extra positions to the
    mask token, and `compute_weights` for the loss weights a call would return.

    The corruptor is tokenizer-agnostic: the caller supplies
    ``special_token_ids`` (never corrupted) here, and the substitution
    vocabulary / mask id live on the corruption scheme.

    Args:
        rate (RatePolicy): How much to select.
        select (Selector): Which positions to select.
        corrupt (CorruptionScheme): What to do with them.
        special_token_ids (Iterable[int]): Ids that must never be masked:
            a list, set, range, or array. Pass ``[]`` for none. Include every "do not corrupt" token (pad,
            bos/eos, unknown, the mask id itself, tokenizer glyphs).

    Raises:
        TypeError: If a strategy has the wrong base class.
        ValueError: If ``special_token_ids`` is None, or ``rate`` is a
            `TimestepRatePolicy` paired with a selector or scheme its ELBO
            weights do not cover (see `MaskingResult.weights`).

    Example:
        >>> import numpy as np
        >>> from takumi.masking import BetaRate, Bernoulli, Mixed
        >>> corruptor = Corruptor(
        ...     rate=BetaRate(mean=0.15, concentration=4.0),
        ...     select=Bernoulli(),
        ...     corrupt=Mixed(0.8, 0.1, mask_token_id=3, valid_token_ids=range(4, 100)),
        ...     special_token_ids=[0, 1, 2, 3],
        ... )
        >>> tokens = np.array([[1, 40, 41, 42, 43, 44, 45, 2]])
        >>> result = corruptor(tokens, seed=0)
        >>> result.sequences.shape, int(result.labels[0, 0])  # bos never selected
        ((1, 8), -100)
    """

    def __init__(
        self,
        rate: RatePolicy,
        select: Selector,
        corrupt: CorruptionScheme,
        special_token_ids: typing.Iterable[int],
    ):
        if not isinstance(rate, RatePolicy):
            raise TypeError("rate must be a RatePolicy")
        if not isinstance(select, Selector):
            raise TypeError("select must be a Selector")
        if not isinstance(corrupt, CorruptionScheme):
            raise TypeError("corrupt must be a CorruptionScheme")
        if special_token_ids is None:
            raise ValueError(
                "special_token_ids must be provided (use [] for none)"
            )
        # Fail at construction rather than train on wrong ELBO weights.
        _uses_exact_count_weights(rate, select, corrupt)
        self.rate = rate
        self.select = select
        self.corrupt = corrupt
        # fromiter, like excluded_ids in eligible_mask, so a set works too.
        self.special_token_ids = np.fromiter(special_token_ids, dtype=np.int64)

    def __call__(
        self,
        sequences: typing.Union[np.ndarray, backend.ArrayLike],
        seed: int | None = None,
        excluded_ids: typing.Iterable[int] | None = None,
        focus: typing.Union[np.ndarray, backend.ArrayLike, None] = None,
        timestep: typing.Union[
            int, float, np.ndarray, backend.ArrayLike, None
        ] = None,
        index: int | None = None,
    ) -> MaskingResult:
        """Corrupt a batch of token sequences.

        Args:
            sequences (np.ndarray | ArrayLike of int, shape (B, L)): Token
                ids: a NumPy array, a CPU torch/JAX tensor, or a nested
                list. A tensor comes back as one, anything else as NumPy;
                the input is never modified.
            seed (int | None): If given, makes the whole call bit-exact
                reproducible.
            excluded_ids (Iterable[int] | None): Overrides
                ``special_token_ids`` for this call.
            focus (np.ndarray | ArrayLike of bool, shape (B, L) | None):
                Positions to bias selection toward; honored per the
                selector. None disables it. Not allowed with a
                `TimestepRatePolicy` rate, whose ELBO weights assume
                unbiased selection.
            timestep (int | float | np.ndarray | ArrayLike of float, shape
                (B,) | None): Required by `ScheduleRate`, in ``[0, 1]``, as a
                scalar or one per row; ignored by other rates.
            index (int | None): Pins a candidate for `SampledRate`; ignored
                otherwise.

        Returns:
            MaskingResult: ``(sequences, labels, masked, mutated, kept,
            timesteps, weights)``. The first five are ``(B, L)`` and the
            input's type: ``labels`` holds the original token at every
            selected position and ``-100`` elsewhere; ``masked`` /
            ``mutated`` / ``kept`` partition the selected positions by
            outcome. ``timesteps`` is the ``(B,)`` per-row value from the
            rate policy's `RateDraw`; ``weights`` is ``(B, L)``, from
            `compute_weights`: each row's weight repeated along the row.

        Raises:
            TypeError: If the ``select`` strategy returns anything but a
                NumPy bool array.
            ValueError: If ``sequences`` is not 2-D; ``focus`` has the
                wrong shape or is given with a `TimestepRatePolicy` rate;
                the rate policy needs an argument that is missing; a
                strategy returns per-row values whose length is not ``B``
                or a selection whose shape is not ``(B, L)``; or the
                strategies were swapped after construction for a combination
                the ELBO weights do not cover.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import Bernoulli, FixedRate, MaskOnly
            >>> corruptor = Corruptor(FixedRate(0.5), Bernoulli(), MaskOnly(3), [0])
            >>> tokens = np.array([[0, 7, 8, 9, 10, 11]])
            >>> a = corruptor(tokens, seed=1)
            >>> b = corruptor(tokens, seed=1)
            >>> bool((a.sequences == b.sequences).all())  # same seed, same result
            True
            >>> bool(a.masked[0, 0])  # special id 0 is never selected
            False
        """
        # Only a framework tensor comes back as one; a nested list, like a
        # NumPy array, comes back as NumPy.
        as_tensor = isinstance(sequences, backend.ArrayLike)
        device = backend.device_of(sequences) if as_tensor else None
        arr = backend.to_numpy(sequences).copy()
        if arr.ndim != 2:
            raise ValueError(
                f"sequences must be 2-D (B, L), got shape {arr.shape}"
            )

        _reject_focus_for_diffusion(self.rate, focus)
        focus_arr = coerce_focus(focus, arr.shape)
        timestep_arr = None if timestep is None else backend.to_numpy(timestep)
        seed = int(seed) if seed is not None else None
        rng = np.random.default_rng(seed)
        ctx = CallContext(
            rng=rng,
            timestep=timestep_arr,
            index=index,
            batch_size=arr.shape[0],
        )

        # The policy checks that per-row values have one entry per row.
        draw = self.rate(ctx)
        eligible = self.eligible_mask(arr, excluded_ids)
        selected = self.select(rng, draw.rate, eligible, focus_arr)
        labels, split = self.corrupt_positions(rng, arr, selected)
        weights = self.compute_weights(draw, eligible, selected)
        return _to_result(
            arr,
            labels,
            split,
            draw.timesteps,
            weights,
            as_tensor,
            device=device,
        )

    def eligible_mask(
        self,
        sequences: np.ndarray,
        excluded_ids: typing.Iterable[int] | None = None,
    ) -> np.ndarray:
        """Positions the selector may choose: those not holding an excluded id.

        Args:
            sequences (np.ndarray of int, shape (B, L)): Token ids.
            excluded_ids (Iterable[int] | None): Overrides
                ``special_token_ids``, as in a call.

        Returns:
            np.ndarray of bool, shape (B, L): True where the token may be
            selected.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import Bernoulli, FixedRate, MaskOnly
            >>> corruptor = Corruptor(FixedRate(0.5), Bernoulli(), MaskOnly(3), [0, 1])
            >>> tokens = np.array([[1, 7, 8, 0]])
            >>> corruptor.eligible_mask(tokens).tolist()
            [[False, True, True, False]]
            >>> corruptor.eligible_mask(tokens, excluded_ids=[7]).tolist()
            [[True, False, True, True]]
        """
        excluded = (
            self.special_token_ids if excluded_ids is None else excluded_ids
        )
        return ~build_excluded_mask(sequences, excluded)

    def corrupt_positions(
        self,
        rng: np.random.Generator,
        sequences: np.ndarray,
        selected: np.ndarray,
        forced: np.ndarray | None = None,
    ) -> tuple[np.ndarray, SplitMasks]:
        """Corrupt ``sequences`` in place and return the labels and outcomes.

        The scheme corrupts the ``selected`` positions. ``forced`` positions
        always get the scheme's mask token instead, whether selected or not:
        they are never kept or swapped for another token. Both kinds get a
        label.

        ``forced`` should lie within the eligible positions; this method
        does not check, since it does not see them.

        Args:
            rng (np.random.Generator): The call's shared random generator.
            sequences (np.ndarray of int, shape (B, L)): Token ids, modified
                in place.
            selected (np.ndarray of bool, shape (B, L)): Positions for the
                scheme to corrupt.
            forced (np.ndarray of bool, shape (B, L) | None): Positions to
                set to the mask token. None forces nothing.

        Returns:
            tuple[np.ndarray, SplitMasks]: ``labels``, the original token at
            every selected or forced position and ``-100`` elsewhere
            (int64 for unsigned input), and the outcome masks, which
            partition those positions. Forced positions count as masked.

        Raises:
            TypeError: If ``forced`` is given and the scheme has no
                ``mask_token_id``.
            ValueError: If ``forced`` does not have the shape of
                ``sequences``.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import Bernoulli, FixedRate, Mixed
            >>> keep_all = Mixed(0.0, 0.0, mask_token_id=3, valid_token_ids=[4])
            >>> corruptor = Corruptor(FixedRate(0.5), Bernoulli(), keep_all, [0])
            >>> tokens = np.array([[7, 8, 9]])
            >>> selected = np.array([[True, False, False]])
            >>> forced = np.array([[False, False, True]])
            >>> rng = np.random.default_rng(0)
            >>> labels, split = corruptor.corrupt_positions(rng, tokens, selected, forced)
            >>> tokens.tolist(), labels.tolist()  # the scheme kept 7; 9 was forced
            ([[7, 8, 3]], [[7, -100, 9]])
            >>> split.kept.tolist(), split.masked.tolist()
            ([[True, False, False]], [[False, False, True]])
        """
        labels = labels_like(sequences)
        if forced is None:
            labels[~selected] = -100
            return labels, self.corrupt(rng, sequences, selected)

        mask_token_id = self.corrupt.mask_token_id
        if mask_token_id is None:
            raise TypeError(
                f"forcing positions needs a scheme with a mask_token_id; "
                f"{type(self.corrupt).__name__} has none"
            )
        forced = np.asarray(forced, dtype=bool)
        if forced.shape != sequences.shape:
            raise ValueError(
                f"forced shape {forced.shape} does not match sequences "
                f"shape {sequences.shape}"
            )
        labels[~(selected | forced)] = -100
        # The scheme never sees forced positions, so its masks stay disjoint
        # from them and the outcomes still partition the labelled positions.
        split = self.corrupt(rng, sequences, selected & ~forced)
        sequences[forced] = mask_token_id
        return labels, split._replace(masked=split.masked | forced)

    def compute_weights(
        self,
        draw: RateDraw,
        eligible: np.ndarray,
        selected: np.ndarray,
    ) -> np.ndarray:
        """Each token's ELBO loss weight, from the stages of one call.

        This is what a call returns as ``MaskingResult.weights``, for a
        caller running the stages itself. Use it rather than
        ``draw.weights``: with `ExactCount` (`MaskGITMasker`) the weight is
        the exact any-order count-view weight ``1 / (k * P(K = k))``, since
        the policy's ``p'(t) / p(t)`` diverges under it. Every token in a
        row shares the row's weight, repeated along the row so the weights
        flatten like ``labels`` for `elbo_loss`.

        The strategies are checked again here, so one swapped onto the
        corruptor after construction cannot slip past `__init__`'s check.

        Args:
            draw (RateDraw): What calling the ``rate`` policy returned.
            eligible (np.ndarray of bool, shape (B, L)): From
                `eligible_mask`.
            selected (np.ndarray of bool, shape (B, L)): What the ``select``
                strategy returned, before any forced positions.

        Returns:
            np.ndarray of float32, shape (B, L): The weights.

        Raises:
            ValueError: If ``rate`` is a `TimestepRatePolicy` and the
                strategies are a combination its ELBO weights do not cover.

        Example:
            >>> import numpy as np
            >>> from takumi.masking import CallContext, MaskGITMasker
            >>> masker = MaskGITMasker(mask_token_id=3, special_token_ids=[0])
            >>> tokens = np.full((2, 10), 7)
            >>> rng = np.random.default_rng(0)
            >>> draw = masker.rate(CallContext(rng=rng, batch_size=2))
            >>> eligible = masker.eligible_mask(tokens)
            >>> selected = masker.select(rng, draw.rate, eligible, None)
            >>> weights = masker.compute_weights(draw, eligible, selected)
            >>> bool((weights == masker(tokens, seed=0).weights).all())  # same stages
            True
            >>> bool(np.allclose(weights[:, 0], draw.weights))  # not p'(t) / p(t)
            False
        """
        rate = self.rate
        if _uses_exact_count_weights(rate, self.select, self.corrupt):
            # True only for UniformTimestepRate; the assert narrows the type.
            assert isinstance(rate, UniformTimestepRate)
            schedule = rate.schedule
            row_weights = np.array(
                [
                    schedule.exact_count_elbo_weight(int(k), int(n))
                    for k, n in zip(selected.sum(axis=1), eligible.sum(axis=1))
                ],
                dtype=np.float32,
            )
        else:
            row_weights = np.asarray(draw.weights, dtype=np.float32)
        return np.repeat(row_weights[:, None], eligible.shape[1], axis=1)


def _uses_exact_count_weights(
    rate: RatePolicy,
    select: Selector,
    corrupt: CorruptionScheme,
) -> bool:
    """Check that a corruptor's ELBO weights are exact for its strategies.

    A rate without time trains with unit MLM weights, so any selector and
    scheme go. A `TimestepRatePolicy` has exact weights only when masked
    tokens stay masked (`MaskOnly`) and positions are chosen without bias:
    by `Bernoulli`, whose weights the policy's `RateDraw` carries, or by
    `ExactCount` with `UniformTimestepRate`, which takes the exact-count
    weight instead. Any other pairing would train on wrong weights without
    notice, so it raises.

    Args:
        rate (RatePolicy): The rate policy.
        select (Selector): The selector.
        corrupt (CorruptionScheme): The corruption scheme.

    Returns:
        bool: True when the weights come from
        `MaskSchedule.exact_count_elbo_weight` rather than the policy's
        `RateDraw`.

    Raises:
        ValueError: If ``rate`` is a `TimestepRatePolicy` and ``corrupt`` is
            not `MaskOnly`, or ``select`` is neither `Bernoulli` nor, with
            `UniformTimestepRate`, `ExactCount`.

    Example:
        >>> _uses_exact_count_weights(UniformTimestepRate(), ExactCount(), MaskOnly(3))
        True
        >>> _uses_exact_count_weights(UniformTimestepRate(), Bernoulli(), MaskOnly(3))
        False
    """
    if not isinstance(rate, TimestepRatePolicy):
        return False
    rate_name = type(rate).__name__
    if not isinstance(corrupt, MaskOnly):
        raise ValueError(
            f"{rate_name} needs MaskOnly corruption: its ELBO weights assume "
            f"masked tokens stay masked, got {type(corrupt).__name__}"
        )
    if isinstance(select, Bernoulli):
        return False
    if isinstance(select, ExactCount) and isinstance(rate, UniformTimestepRate):
        return True
    raise ValueError(
        f"{rate_name} has exact ELBO weights only with Bernoulli selection, "
        f"or ExactCount with UniformTimestepRate; got {type(select).__name__}"
    )


def _reject_focus_for_diffusion(
    rate: RatePolicy,
    focus: typing.Any,
    modality: str | None = None,
) -> None:
    """Raise if ``focus`` is given with a rate that has ELBO weights.

    A `TimestepRatePolicy` is only paired with selectors that ignore
    ``focus``, so passing one would be dropped without notice, and biasing
    the selection is exactly what its ELBO weights cannot account for.

    Args:
        rate (RatePolicy): The rate policy.
        focus (Any): The caller's focus argument; None always passes.
        modality (str | None): Modality name for the message, when called
            from `MultiCorruptor`.

    Raises:
        ValueError: If ``focus`` is not None and ``rate`` is a
            `TimestepRatePolicy`.
    """
    if focus is None or not isinstance(rate, TimestepRatePolicy):
        return
    where = "" if modality is None else f"modality {modality!r}: "
    raise ValueError(
        f"{where}focus biasing breaks the ELBO weights of "
        f"{type(rate).__name__}; pass focus only with MLM rates"
    )


def _to_result(
    sequences: np.ndarray,
    labels: np.ndarray,
    split: SplitMasks,
    timesteps: np.ndarray | None,
    weights: np.ndarray,
    as_tensor: bool,
    device: typing.Any = None,
) -> MaskingResult:
    """Bundle a call's NumPy outputs into a `MaskingResult`.

    Casts ``timesteps`` and ``weights`` to float32 and, if ``as_tensor``,
    converts every field to the active backend's tensor type on ``device``.

    Args:
        sequences (np.ndarray of int, shape (B, L)): The corrupted tokens.
        labels (np.ndarray of int, shape (B, L)): ``-100`` where unlabelled.
        split (SplitMasks): The outcome masks.
        timesteps (np.ndarray of float, shape (B,) | None): Each row's
            timestep, or None.
        weights (np.ndarray of float, shape (B, L)): Each token's loss
            weight.
        as_tensor (bool): Return tensors instead of NumPy arrays.
        device (Any): Target device when ``as_tensor`` is True.

    Returns:
        MaskingResult: The bundled fields.

    Example:
        >>> import numpy as np
        >>> none = np.zeros((1, 2), dtype=bool)
        >>> split = SplitMasks(masked=none, mutated=none, kept=none)
        >>> tokens = np.array([[5, 6]])
        >>> result = _to_result(tokens, tokens, split, None, np.ones((1, 2)), False)
        >>> result.weights.dtype.name, result.timesteps
        ('float32', None)
    """

    def convert(field: np.ndarray):
        return backend.to_tensor(field, device=device) if as_tensor else field

    return MaskingResult(
        convert(sequences),
        convert(labels),
        convert(split.masked),
        convert(split.mutated),
        convert(split.kept),
        None
        if timesteps is None
        else convert(np.asarray(timesteps, dtype=np.float32)),
        convert(np.asarray(weights, dtype=np.float32)),
    )
