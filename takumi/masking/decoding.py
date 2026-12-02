"""Inference-side counterpart to `MaskGITMasker`: iterative re-masking."""

from __future__ import annotations

import math
import typing

import numpy as np

from takumi.masking import backend
from takumi.masking.schedules import resolve_schedule


def _lowest(scores: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mark the ``counts[b]`` lowest scores in each row ``b``.

    Args:
        scores (np.ndarray of float, shape (B, L)): Scores to rank; use
            ``inf`` for positions that must not be picked.
        counts (np.ndarray of int, shape (B,)): How many to mark per row.

    Returns:
        np.ndarray of bool, shape (B, L): True at the lowest-scoring
        positions; ties go to the earlier position.

    Example:
        >>> import numpy as np
        >>> scores = np.array([[0.5, 0.1, np.inf, 0.3]])
        >>> _lowest(scores, np.array([2])).tolist()
        [[False, True, False, True]]
    """
    ranks = scores.argsort(axis=1, kind="stable").argsort(axis=1)
    return ranks < counts[:, None]


class MaskGITDecoder:
    """One step of MaskGIT's iterative parallel decoding.

    Generation starts from sequences whose unknown positions hold the mask
    token and runs ``total_steps`` steps. Each step the model predicts every
    position; the caller samples a token per position and passes those
    tokens with their probabilities. The step commits the samples, then
    re-masks the least confident of the positions that were unknown, so
    that the masked fraction follows the schedule. Known positions are
    never re-masked, and the last step re-masks nothing.

    Confidence is ``log(prob)`` plus Gumbel noise scaled by
    ``temperature * (1 - progress)``, so early steps pick which tokens to
    keep more randomly and later ones more greedily.

    `backend.sample` turns ``(B, L, V)`` logits into the ``sampled`` /
    ``probs`` pair on the model's device. Pass it ``rng=decoder.rng`` so
    token sampling draws from the decoder's stream too, making the whole run
    a function of ``seed``. Each step draws fresh noise from that stream;
    call `reset` to start the next run from a chosen seed.

    Plain MaskGIT never revisits a committed token, so an early mistake
    stays. ``remask_prob`` turns on ReMDM-style remasking: on steps whose
    progress ``(step + 1) / total_steps`` falls inside ``remask_window``,
    each token committed on an earlier step is sent back to the mask with
    probability ``remask_prob`` and re-predicted later. Pass
    ``current_probs`` (from `backend.token_probs`) to re-mask the tokens the
    model now trusts least instead of random ones. Remasked tokens cost
    extra predictions, so raise ``total_steps`` when turning it on. The last
    step never remasks.

    Args:
        mask_token_id (int): Id that marks unknown positions.
        total_steps (int): Number of decoding steps, ``> 0``.
        schedule (str | MaskSchedule | Callable[[float, float], float]):
            Masking schedule; use the one the model was trained with (see
            `MaskGITMasker`).
        temperature (float): Scale of the confidence noise, ``>= 0``. 4.5 is
            MaskGIT's ImageNet setting; 0 keeps exactly the most confident
            samples.
        remask_prob (float): Per-step probability, in ``[0, 1]``, that a
            committed token is re-masked. ``0`` (the default) is plain
            MaskGIT.
        remask_window (tuple[float, float]): ``(start, end)`` progress range,
            ``0 <= start <= end <= 1``, in which remasking applies.
        seed (int | None): Seed for the random stream, ``>= 0``. ``None``
            draws one from the OS.

    Attributes:
        seed (int): The seed the current stream started from, also when
            ``None`` was passed, so ``reset(decoder.seed)`` replays a run.
        rng (np.random.Generator): The run's random stream. Not safe to
            share across threads, and a pickled or forked copy repeats it.

    Raises:
        ValueError: If ``total_steps`` is not positive, ``temperature`` is
            negative, ``remask_prob`` is outside ``[0, 1]``, or
            ``remask_window`` is not an ordered range within ``[0, 1]``.

    Example:
        >>> import numpy as np
        >>> from takumi.masking import backend
        >>> decoder = MaskGITDecoder(mask_token_id=3, total_steps=4, seed=0)
        >>> tokens = np.full((2, 8), 3)  # start fully masked
        >>> model_rng = np.random.default_rng(1)
        >>> for step in range(4):
        ...     logits = model_rng.normal(size=(2, 8, 16))  # stand-in for model(tokens)
        ...     sampled, probs = backend.sample(logits, mask_token_id=3, rng=decoder.rng)
        ...     tokens = decoder(tokens, sampled, probs, step, num_unknown=8)
        ...     print(step, int((tokens == 3).sum()))  # floor(8 * cos(...)) per row
        0 14
        1 10
        2 6
        3 0

        With remasking between 25% and 75% of the way through:

        >>> decoder = MaskGITDecoder(3, total_steps=8, remask_prob=0.3, seed=0)
        >>> tokens = np.full((2, 8), 3)
        >>> generated = tokens == 3  # positions being generated
        >>> for step in range(8):
        ...     logits = model_rng.normal(size=(2, 8, 16))
        ...     sampled, probs = backend.sample(logits, mask_token_id=3, rng=decoder.rng)
        ...     current = backend.token_probs(logits, tokens)
        ...     tokens = decoder(tokens, sampled, probs, step, num_unknown=8,
        ...                      generated=generated, current_probs=current)
        >>> int((tokens == 3).sum())
        0
    """

    def __init__(
        self,
        mask_token_id: int,
        total_steps: int,
        schedule: typing.Union[str, typing.Callable] = "cosine",
        temperature: float = 4.5,
        remask_prob: float = 0.0,
        remask_window: typing.Tuple[float, float] = (0.25, 0.75),
        seed: int | None = None,
    ):
        if (
            isinstance(total_steps, bool)
            or not isinstance(total_steps, (int, np.integer))
            or total_steps <= 0
        ):
            raise ValueError(
                f"total_steps must be a positive integer, got {total_steps}"
            )
        if not (math.isfinite(temperature) and temperature >= 0.0):
            raise ValueError(
                f"temperature must be finite and >= 0, got {temperature}"
            )
        if not (math.isfinite(remask_prob) and 0.0 <= remask_prob <= 1.0):
            raise ValueError(
                f"remask_prob must be in [0, 1], got {remask_prob}"
            )
        start, end = remask_window
        if not (
            math.isfinite(start)
            and math.isfinite(end)
            and 0.0 <= start <= end <= 1.0
        ):
            raise ValueError(
                f"remask_window must satisfy 0 <= start <= end <= 1, got "
                f"{remask_window}"
            )
        self.mask_token_id = int(mask_token_id)
        self.total_steps = int(total_steps)
        self.schedule = resolve_schedule(schedule)
        self.temperature = float(temperature)
        self.remask_prob = float(remask_prob)
        self.remask_window = (float(start), float(end))
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        """Restart the random stream, as if the decoder were built anew.

        Call before each run to start it from a chosen seed. With no seed it
        draws a fresh one rather than replaying the last run, so a forgotten
        seed gives new noise, never repeated noise.

        Args:
            seed (int | None): Seed for the new stream, ``>= 0``. ``None``
                draws one from the OS; it is kept as ``self.seed`` either
                way, so ``reset(decoder.seed)`` replays the run.

        Returns:
            None

        Raises:
            ValueError: If ``seed`` is negative.

        Example:
            >>> import numpy as np
            >>> decoder = MaskGITDecoder(mask_token_id=3, total_steps=2)
            >>> tokens = np.full((1, 6), 3)
            >>> probs = np.full((1, 6), 0.5)  # all tied: the noise decides
            >>> first = decoder(tokens, tokens + 10, probs, 0, 6)
            >>> decoder.reset(decoder.seed)
            >>> again = decoder(tokens, tokens + 10, probs, 0, 6)
            >>> bool((first == again).all())
            True
        """
        self.seed = np.random.SeedSequence(seed).entropy
        self.rng = np.random.default_rng(self.seed)

    def __call__(
        self,
        sequences: typing.Union[np.ndarray, backend.ArrayLike],
        sampled: typing.Union[np.ndarray, backend.ArrayLike],
        probs: typing.Union[np.ndarray, backend.ArrayLike],
        step: int,
        num_unknown: typing.Union[int, np.ndarray, backend.ArrayLike],
        generated: typing.Union[np.ndarray, backend.ArrayLike, None] = None,
        current_probs: typing.Union[
            np.ndarray, backend.ArrayLike, None
        ] = None,
    ) -> typing.Union[np.ndarray, backend.ArrayLike]:
        """Advance decoding by one step, drawing noise from ``self.rng``.

        Args:
            sequences (np.ndarray | ArrayLike of int, shape (B, L)): Current
                tokens, with the mask token at unknown positions.
            sampled (np.ndarray | ArrayLike of int, shape (B, L)): Tokens
                sampled from the model's output.
            probs (np.ndarray | ArrayLike of float, shape (B, L)):
                Probability the model gave each sampled token.
            step (int): Index of this step, in ``[0, total_steps)``.
            num_unknown (int | np.ndarray | ArrayLike of int, shape (B,)):
                Unknown positions per row before step 0. The schedule is a
                fraction of this.
            generated (np.ndarray | ArrayLike of bool, shape (B, L) | None):
                Positions that were unknown before step 0, the only ones
                remasking may touch; prompt and conditioning tokens stay put.
                Required when ``remask_prob > 0``.
            current_probs (np.ndarray | ArrayLike of float, shape (B, L) |
                None): Probability the model gives the token currently at
                each position (see `backend.token_probs`). If given,
                remasking picks the least confident committed tokens;
                otherwise random ones.

        Returns:
            np.ndarray | ArrayLike of int, shape (B, L): The tokens to feed
            the next step, as the type of ``sequences``.

        Raises:
            ValueError: If ``step`` is outside ``[0, total_steps)``, or
                ``remask_prob > 0`` and ``generated`` is missing.

        Example:
            >>> import numpy as np
            >>> decoder = MaskGITDecoder(mask_token_id=3, total_steps=2, temperature=0.0)
            >>> tokens = np.array([[42, 3, 3, 3, 3, 3]])  # 42 is known
            >>> sampled = np.array([[0, 12, 13, 14, 15, 16]])
            >>> probs = np.array([[0.0, 0.9, 0.1, 0.8, 0.2, 0.7]])
            >>> decoder(tokens, sampled, probs, step=0, num_unknown=5).tolist()
            [[42, 12, 3, 14, 3, 3]]
        """
        if (
            isinstance(step, bool)
            or not isinstance(step, (int, np.integer))
            or not (0 <= step < self.total_steps)
        ):
            raise ValueError(
                f"step must be an integer in [0, {self.total_steps}), got {step}"
            )
        if self.remask_prob > 0.0 and generated is None:
            raise ValueError(
                "remask_prob > 0 needs generated=..., the positions that "
                "were unknown before step 0"
            )
        input_is_np = isinstance(sequences, np.ndarray)
        device = None if input_is_np else backend.device_of(sequences)
        arr = backend.to_numpy(sequences)
        if arr.ndim != 2:
            raise ValueError(
                f"sequences must be 2-D (B, L), got shape {arr.shape}"
            )
        sampled_arr = backend.to_numpy(sampled)
        if sampled_arr.shape != arr.shape:
            raise ValueError(
                f"sampled shape {sampled_arr.shape} does not match sequences "
                f"shape {arr.shape}"
            )
        probs_arr = backend.to_numpy(probs).astype(np.float64)
        if probs_arr.shape != arr.shape:
            raise ValueError(
                f"probs shape {probs_arr.shape} does not match sequences "
                f"shape {arr.shape}"
            )
        num_unknown_arr = np.asarray(
            backend.to_numpy(num_unknown), dtype=np.float64
        )
        if num_unknown_arr.ndim not in (0, 1) or (
            num_unknown_arr.ndim == 1
            and num_unknown_arr.shape != (arr.shape[0],)
        ):
            raise ValueError(
                f"num_unknown must be a scalar or have shape ({arr.shape[0]},), "
                f"got shape {num_unknown_arr.shape}"
            )
        unknown = arr == self.mask_token_id
        out = np.where(unknown, sampled_arr, arr)

        if step < self.total_steps - 1:
            progress = (step + 1) / self.total_steps
            ratio = float(self.schedule(1.0 - progress, 1.0))
            mask_len = np.floor(num_unknown_arr * ratio)
            # When at least 2 positions are unknown, re-mask at least 1 for
            # the next step while keeping at least 1 of this step's samples;
            # when <= 1 remain, commit it (mask_len = 0).
            remaining = unknown.sum(axis=1)
            mask_len = np.maximum(
                0, np.minimum(remaining - 1, np.maximum(1, mask_len))
            )

            with np.errstate(divide="ignore", invalid="ignore"):
                confidence = np.log(probs_arr)
            noise = self.temperature * (1.0 - progress)
            confidence = confidence + noise * self.rng.gumbel(size=arr.shape)
            confidence = np.where(np.isnan(confidence), -np.inf, confidence)
            confidence = np.where(unknown, confidence, np.inf)
            out[_lowest(confidence, mask_len) & unknown] = self.mask_token_id

            start, end = self.remask_window
            if self.remask_prob > 0.0 and start <= progress <= end:
                # Only tokens committed on earlier steps; this step's samples
                # were just chosen by confidence above.
                gen_arr = backend.to_numpy(generated).astype(bool)
                if gen_arr.shape != arr.shape:
                    raise ValueError(
                        f"generated shape {gen_arr.shape} does not match "
                        f"sequences shape {arr.shape}"
                    )
                committed = gen_arr & ~unknown
                if current_probs is None:
                    scores = self.rng.random(arr.shape)
                else:
                    scores = backend.to_numpy(current_probs).astype(np.float64)
                    if scores.shape != arr.shape:
                        raise ValueError(
                            f"current_probs shape {scores.shape} does not "
                            f"match sequences shape {arr.shape}"
                        )
                    scores = np.where(np.isnan(scores), -np.inf, scores)
                counts = self.rng.binomial(
                    committed.sum(axis=1), self.remask_prob
                )
                scores = np.where(committed, scores, np.inf)
                out[_lowest(scores, counts) & committed] = self.mask_token_id

        return out if input_is_np else backend.to_tensor(out, device=device)
