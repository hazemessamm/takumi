"""JAX backend: conversions plus on-device token sampling."""

from __future__ import annotations

import math
import typing

import jax
import numpy as np


def device_of(x: typing.Any) -> typing.Optional[jax.Device]:
    """Return the single device a JAX array lives on, or None.

    Args:
        x (Any): Array or tensor.

    Returns:
        jax.Device | None: ``x.device`` when ``x`` is a single-device
        ``jax.Array``, else None.
    """
    if isinstance(x, jax.Array):
        dev = getattr(x, "device", None)
        if isinstance(dev, jax.Device):
            return dev
    return None


def to_tensor(
    x: np.ndarray | jax.numpy.ndarray,
    *,
    device: typing.Any = None,
) -> jax.numpy.ndarray:
    """Wrap an array as a JAX array.

    Args:
        x (np.ndarray | jax.Array, any shape): Data to wrap. A JAX array is
            returned unchanged unless ``device`` moves it.
        device (jax.Device | None): Optional target device.

    Returns:
        jax.Array: Same shape and values as ``x``, on ``device`` (or the
        default device).

    Example:
        >>> import numpy as np
        >>> a = to_tensor(np.array([[1, 2], [3, 4]]))
        >>> a.shape
        (2, 2)
    """
    arr = x if isinstance(x, jax.Array) else jax.numpy.asarray(x)
    if device is not None:
        arr = jax.device_put(arr, device)
    return arr


def cast(x: np.ndarray | jax.numpy.ndarray, dtype):
    """Cast a JAX array or NumPy array to ``dtype``.

    Args:
        x (jax.Array | np.ndarray): Input array.
        dtype (str | dtype): Target dtype.

    Returns:
        jax.Array | np.ndarray: Cast array in the input's type.
    """
    if isinstance(x, np.ndarray):
        return x.astype(dtype)
    return to_tensor(x).astype(dtype)


def to_numpy(x: np.ndarray | jax.numpy.ndarray) -> np.ndarray:
    """Copy a JAX array to the host as a NumPy array.

    Args:
        x (jax.Array | np.ndarray, any shape): Array on any device. A NumPy
            array is returned unchanged.

    Returns:
        np.ndarray: Same shape and values as ``x``.

    Example:
        >>> import jax.numpy as jnp
        >>> to_numpy(jnp.array([[1, 2], [3, 4]])).tolist()
        [[1, 2], [3, 4]]
    """
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def framework():
    """Name of this backend's framework.

    Returns:
        str: Always ``"jax"``.

    Example:
        >>> framework()
        'jax'
    """
    return "jax"


def sample(
    logits: np.ndarray | jax.numpy.ndarray,
    mask_token_id: typing.Optional[int] = None,
    temperature: float = 1.0,
    rng: typing.Union[np.random.Generator, int, None] = None,
) -> typing.Tuple[jax.numpy.ndarray, jax.numpy.ndarray]:
    """Sample one token per position from logits, on the logits' device.

    Produces the ``sampled`` / ``probs`` pair `MaskGITDecoder` consumes, so
    the ``(B, L, V)`` logits never leave the device.

    Args:
        logits (jax.Array | np.ndarray of float, shape (B, L, V)): Model
            output scores; any leading shape works, ``V`` must be last.
        mask_token_id (int | None): If given, this id is never sampled. An
            id ``>= V`` (a mask token the output layer does not predict)
            needs no blocking and is ignored.
        temperature (float): Sampling temperature, ``>= 0``. ``0`` takes the
            argmax; higher values flatten the distribution.
        rng (np.random.Generator | int | None): Generator the PRNG key's
            seed is drawn from, or a seed to build one. Pass
            ``decoder.rng`` so sampling shares the decoder's stream. ``None``
            draws a fresh key, so repeated calls differ.

    Returns:
        tuple[jax.Array, jax.Array]: ``(sampled, probs)``, both of shape
        ``(B, L)``. ``sampled`` holds integer token ids; ``probs`` holds the
        float32 probability of each sampled token under the untempered
        softmax, so it stays meaningful as a confidence at any temperature.

    Raises:
        ValueError: If ``temperature`` is negative.

    Example:
        >>> import jax.numpy as jnp
        >>> logits = jnp.array([[[0.0, 5.0, 1.0], [9.0, 0.0, 0.0]]])
        >>> sampled, probs = sample(logits, temperature=0.0)
        >>> sampled.tolist()
        [[1, 0]]
        >>> sampled, _ = sample(logits, mask_token_id=0, temperature=0.0)
        >>> sampled.tolist()
        [[1, 1]]
    """
    if not (math.isfinite(temperature) and temperature >= 0.0):
        raise ValueError(
            f"temperature must be finite and >= 0, got {temperature}"
        )
    logits = to_tensor(logits).astype(jax.numpy.float32)
    vocab = logits.shape[-1]
    if mask_token_id is not None:
        if mask_token_id < 0:
            raise ValueError(
                f"mask_token_id must be >= 0, got {mask_token_id}"
            )
        if mask_token_id < vocab:
            if vocab == 1:
                raise ValueError(
                    "cannot block the only token in a size-1 vocabulary"
                )
            logits = logits.at[..., mask_token_id].set(-jax.numpy.inf)

    if temperature == 0.0:
        sampled = jax.numpy.argmax(logits, axis=-1)
    else:
        # A 64-bit key from two 32-bit draws: without x64, jax.random.key
        # keeps only the low 32 bits of an int seed, so fold in the rest.
        low, high = np.random.default_rng(rng).integers(
            0, 2**32, size=2, dtype=np.uint32
        )
        key = jax.random.fold_in(jax.random.key(int(low)), int(high))
        max_val = jax.numpy.max(logits, axis=-1, keepdims=True)
        shift = jax.numpy.where(jax.numpy.isfinite(max_val), max_val, 0.0)
        sampled = jax.random.categorical(
            key, (logits - shift) / temperature, axis=-1
        )

    probs = jax.nn.softmax(logits, axis=-1)
    probs = jax.numpy.take_along_axis(probs, sampled[..., None], axis=-1)
    return sampled, probs[..., 0]


def token_probs(
    logits: np.ndarray | jax.numpy.ndarray,
    tokens: np.ndarray | jax.numpy.ndarray,
) -> jax.numpy.ndarray:
    """Probability the model gives each given token, on the logits' device.

    Feeds `MaskGITDecoder`'s ``current_probs``: how much the model still
    trusts each token already in the sequence.

    Args:
        logits (jax.Array | np.ndarray of float, shape (B, L, V)): Model
            output scores.
        tokens (jax.Array | np.ndarray of int, shape (B, L)): Token at each
            position.

    Returns:
        jax.Array of float32, shape (B, L): Softmax probability of each
        token. Positions holding an id outside ``[0, V)``, such as a mask id
        the output layer does not predict, get 0.

    Example:
        >>> import jax.numpy as jnp
        >>> logits = jnp.array([[[0.0, 0.0], [0.0, 9.0]]])
        >>> probs = token_probs(logits, jnp.array([[0, 1]]))
        >>> [round(p, 3) for p in probs[0].tolist()]
        [0.5, 1.0]
        >>> token_probs(logits, jnp.array([[2, 2]])).tolist()  # 2 >= V
        [[0.0, 0.0]]
    """
    logits = to_tensor(logits).astype(jax.numpy.float32)
    tokens = to_tensor(tokens).astype(jax.numpy.int32)
    vocab = logits.shape[-1]
    probs = jax.nn.softmax(logits, axis=-1)
    valid = (tokens >= 0) & (tokens < vocab)
    safe = jax.numpy.clip(tokens, 0, vocab - 1)
    picked = jax.numpy.take_along_axis(probs, safe[..., None], axis=-1)
    return jax.numpy.where(valid, picked[..., 0], 0.0)


def loss_sums(
    token_loss: jax.numpy.ndarray,
    labels: jax.numpy.ndarray,
    weights: jax.numpy.ndarray,
    attention_mask: typing.Optional[jax.numpy.ndarray] = None,
    special_tokens_mask: typing.Optional[jax.numpy.ndarray] = None,
) -> typing.Tuple[jax.numpy.ndarray, jax.numpy.ndarray]:
    """Weighted loss and eligible-token count for `elbo_loss`, on the loss's device.

    Flattens every input and sums in float32, so a bfloat16 loss works as
    it comes. Safe to trace under ``jax.jit`` and ``jax.grad``.

    Args:
        token_loss (jax.Array of float, shape (B*L,) or (B, L)): Loss at
            each position.
        labels (jax.Array of int, shape (B*L,) or (B, L)): ``-100`` where a
            position takes no loss.
        weights (jax.Array of float, shape (B*L,) or (B, L)): Each
            position's loss weight.
        attention_mask (jax.Array, shape (B*L,) or (B, L) | None): Nonzero
            at non-padding tokens; positions outside it take no loss and are
            not counted. None treats every position as non-padding.
        special_tokens_mask (jax.Array, shape (B*L,) or (B, L) | None):
            Nonzero (1) at special tokens (BOS, EOS, PAD, etc.) and 0
            everywhere else; special positions take no loss and are not
            counted. None treats no position as special.

    Returns:
        tuple[jax.Array, jax.Array]: Two scalars: the weighted loss summed
        over the eligible labelled positions, and the number of eligible
        tokens.

    Raises:
        ValueError: If ``token_loss``, ``weights``, ``attention_mask``, or
            ``special_tokens_mask`` does not match the number of positions in
            ``labels``.

    Example:
        >>> import jax.numpy as jnp
        >>> loss = jnp.array([1.0, 2.0, 3.0, 4.0])
        >>> labels = jnp.array([5, -100, 5, 5])
        >>> weights = jnp.array([[2.0, 2.0], [1.0, 1.0]])  # (B, L)
        >>> [s.item() for s in loss_sums(loss, labels, weights)]
        [9.0, 4]
    """
    loss = to_tensor(token_loss).reshape(-1).astype(jax.numpy.float32)
    labels = to_tensor(labels).reshape(-1)
    if loss.shape != labels.shape:
        raise ValueError(
            "token_loss must hold one loss per position; use reduction='none'"
        )
    weights = to_tensor(weights).reshape(-1).astype(jax.numpy.float32)
    if weights.shape != loss.shape:
        raise ValueError(
            f"weights must hold one weight per position ({loss.shape[0]}), "
            f"got {weights.shape[0]}"
        )
    selected = labels != -100
    eligible: typing.Optional[jax.numpy.ndarray] = None
    if attention_mask is not None:
        real = to_tensor(attention_mask).reshape(-1).astype(bool)
        if real.shape != loss.shape:
            raise ValueError(
                f"attention_mask must hold one entry per position "
                f"({loss.shape[0]}), got {real.shape[0]}"
            )
        eligible = real
    if special_tokens_mask is not None:
        non_special = ~to_tensor(special_tokens_mask).reshape(-1).astype(bool)
        if non_special.shape != loss.shape:
            raise ValueError(
                f"special_tokens_mask must hold one entry per position "
                f"({loss.shape[0]}), got {non_special.shape[0]}"
            )
        eligible = non_special if eligible is None else (eligible & non_special)
    if eligible is None:
        tokens = jax.numpy.asarray(loss.size)
    else:
        selected = selected & eligible
        tokens = eligible.sum()
    safe_loss = jax.numpy.where(selected, loss, 0.0)
    safe_weights = jax.numpy.where(selected, weights, 0.0)
    return (safe_loss * safe_weights).sum(), tokens


ArrayLike = jax.numpy.ndarray
