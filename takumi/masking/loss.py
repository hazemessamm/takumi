"""Masked-diffusion training loss from per-token losses and ELBO weights."""

from __future__ import annotations

import typing

from takumi.masking import backend


def elbo_loss(
    token_loss: backend.ArrayLike,
    labels: backend.ArrayLike,
    weights: backend.ArrayLike,
    special_tokens_mask: typing.Optional[backend.ArrayLike],
    *,
    attention_mask: typing.Optional[backend.ArrayLike] = None,
) -> backend.ArrayLike:
    """Masked-diffusion training loss: the NELBO per eligible token.

    Multiplies each eligible labelled position's loss (``labels != -100``)
    by its ELBO weight, sums, and divides by the number of eligible
    (non-padding, non-special) tokens. The weight scales the masked tokens'
    loss up to an estimate for the whole sequence, so dividing by the
    eligible-token count gives the NELBO per token, an upper bound on the
    per-token negative log-likelihood (MDLM, Sahoo et al., 2024). Use it
    with the maskers whose results carry timesteps (diffusion, MaskGIT).

    Every input is flattened, so each may be ``(B*L,)``, the layout of
    ``F.cross_entropy(logits.view(-1, V), labels.view(-1),
    reduction="none")``, or ``(B, L)``, like ``MaskingResult.weights``.

    Not for MLM: its weights are 1 and its loss is the mean over the
    selected tokens, ``F.cross_entropy(..., ignore_index=-100)``. Dividing
    by every eligible token, as here, would scale that by the masking
    fraction.

    ``special_tokens_mask`` is required so special tokens that can never be
    masked (BOS, EOS, SEP, CLS, PAD) are never counted in the denominator:
    counting them divides the content-token NELBO by too large a token
    count and underestimates the NLL upper bound. Pass ``None`` explicitly
    when the batch contains no special tokens, or pass a 1/0 mask (1 at
    special tokens, 0 elsewhere — matching HuggingFace's
    ``special_tokens_mask`` or ``~corruptor.eligible_mask(tokens)``). On
    padded batches whose padding is not already flagged in
    ``special_tokens_mask``, also pass ``attention_mask=``.

    ``labels``, ``weights``, ``special_tokens_mask``, and ``attention_mask``
    may sit on another device than ``token_loss``; they are moved to it.

    Every input is a torch tensor or JAX array, matching the backend.

    Args:
        token_loss (Tensor of float, shape (B*L,) or (B, L)): Loss at each
            position, e.g. ``F.cross_entropy(logits.view(-1, V),
            labels.view(-1), ignore_index=-100, reduction="none")``. Values
            at unlabelled positions are ignored.
        labels (Tensor of int, shape (B*L,) or (B, L)): ``-100`` where a
            position takes no loss, e.g. ``MaskingResult.labels``.
        weights (Tensor of float, shape (B*L,) or (B, L)): Each position's
            ELBO weight, e.g. ``MaskingResult.weights``.
        special_tokens_mask (Tensor, shape (B*L,) or (B, L) | None):
            Nonzero (1) at special tokens (BOS, EOS, SEP, PAD, etc.) and 0
            everywhere else; required. Positions marked 1 take no loss and
            are excluded from the denominator. Pass ``None`` only when there
            are no special tokens.
        attention_mask (Tensor, shape (B*L,) or (B, L) | None): Nonzero at
            non-padding tokens; positions outside it take no loss and are
            not counted. None treats every position as non-padding.

    Returns:
        Tensor: The float32 scalar loss, on ``token_loss``'s device and
        differentiable with respect to it. 0 when there are no eligible
        tokens.

    Raises:
        ValueError: If ``token_loss``, ``weights``, ``special_tokens_mask``,
            or ``attention_mask`` does not hold one entry per position, such
            as a ``reduction="mean"`` scalar or a ``(B,)`` weight vector.

    Example:
        >>> t = backend.to_tensor
        >>> labels = t([5, -100, 6, 7, -100, -100])  # B = 2, L = 3
        >>> ce = t([2.0] * 6)  # stand-in per-token cross-entropy
        >>> weights = t([[1.0] * 3, [4.0] * 3])  # (B, L), per token
        >>> loss = elbo_loss(ce, labels, weights, special_tokens_mask=None)
        >>> float(backend.to_numpy(loss))  # (1 * (2 + 2) + 4 * 2) / 6 tokens
        2.0
        >>> specials = t([0, 1, 0, 0, 0, 1])  # 1 at BOS/EOS/PAD
        >>> masked = elbo_loss(ce, labels, weights, special_tokens_mask=specials)
        >>> float(backend.to_numpy(masked))  # 12 / 4 non-special tokens
        3.0
        >>> mask = t([1, 1, 1, 1, 0, 0])  # row 2 ends in padding
        >>> padded = elbo_loss(ce, labels, weights, special_tokens_mask=None,
        ...                    attention_mask=mask)
        >>> float(backend.to_numpy(padded))  # 12 / 4 real tokens
        3.0
    """
    weighted, tokens = backend.loss_sums(
        token_loss,
        labels,
        weights,
        attention_mask=attention_mask,
        special_tokens_mask=special_tokens_mask,
    )
    # No tokens means nothing was summed either: return 0, not 0 / 0.
    return weighted / (tokens + (tokens == 0))
