"""PyTorch backend: conversions plus on-device token sampling."""

from __future__ import annotations

import math
import typing

import numpy as np
import torch


def device_of(x: typing.Any) -> typing.Optional[torch.device]:
    """Return the device of a torch tensor, or None for non-tensors.

    Args:
        x (Any): Array or tensor.

    Returns:
        torch.device | None: ``x.device`` when ``x`` is a ``torch.Tensor``.
    """
    return x.device if isinstance(x, torch.Tensor) else None


def to_tensor(
    x: np.ndarray | torch.Tensor,
    *,
    device: typing.Any = None,
) -> torch.Tensor:
    """Wrap an array as a torch tensor, sharing memory where possible.

    Args:
        x (np.ndarray | torch.Tensor, any shape): Data to wrap. A tensor is
            returned unchanged unless ``device`` moves it.
        device (torch.device | str | None): Optional target device.

    Returns:
        torch.Tensor: Same shape and values as ``x``, on ``device`` (or CPU
        when ``x`` is a NumPy array and ``device`` is None).

    Example:
        >>> import numpy as np
        >>> t = to_tensor(np.array([[1, 2], [3, 4]]))
        >>> type(t).__name__, tuple(t.shape)
        ('Tensor', (2, 2))
    """
    tensor = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    if device is not None and tensor.device != torch.device(device):
        tensor = tensor.to(device)
    return tensor


def cast(x: np.ndarray | torch.Tensor, dtype: typing.Union[str, torch.dtype]):
    """Cast a tensor or NumPy array to ``dtype``.

    Args:
        x (torch.Tensor | np.ndarray): Input array or tensor.
        dtype (str | torch.dtype): Target dtype name (e.g. ``"float32"``) or
            ``torch.dtype``.

    Returns:
        torch.Tensor | np.ndarray: Cast array in the input's type.
    """
    if isinstance(x, np.ndarray):
        return x.astype(dtype)
    target = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    return to_tensor(x).to(target)


def to_numpy(x: np.ndarray | torch.Tensor | typing.Sequence) -> np.ndarray:
    """Copy a tensor to the CPU and view it as a NumPy array.

    Detaches tensors with gradients and upcasts bfloat16 to float32 so NumPy
    conversion always succeeds.

    Args:
        x (torch.Tensor | np.ndarray | Sequence, any shape): Tensor on any
            device. A NumPy array is returned unchanged; anything else goes
            through ``np.asarray``.

    Returns:
        np.ndarray: Same shape and values as ``x``.

    Example:
        >>> import torch
        >>> to_numpy(torch.tensor([[1, 2], [3, 4]])).tolist()
        [[1, 2], [3, 4]]
        >>> to_numpy([[1, 2]]).shape
        (1, 2)
    """
    if isinstance(x, torch.Tensor):
        t = x.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        return t.numpy()
    return np.asarray(x)


def framework():
    """Name of this backend's framework.

    Returns:
        str: Always ``"torch"``.

    Example:
        >>> framework()
        'torch'
    """
    return "torch"


def sample(
    logits: np.ndarray | torch.Tensor,
    mask_token_id: typing.Optional[int] = None,
    temperature: float = 1.0,
    rng: typing.Union[np.random.Generator, int, None] = None,
) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """Sample one token per position from logits, on the logits' device.

    Produces the ``sampled`` / ``probs`` pair `MaskGITDecoder` consumes, so
    the ``(B, L, V)`` logits never leave the device.

    Args:
        logits (torch.Tensor | np.ndarray of float, shape (B, L, V)): Model
            output scores; any leading shape works, ``V`` must be last.
        mask_token_id (int | None): If given, this id is never sampled. An
            id ``>= V`` (a mask token the output layer does not predict)
            needs no blocking and is ignored.
        temperature (float): Sampling temperature, ``>= 0``. ``0`` takes the
            argmax; higher values flatten the distribution.
        rng (np.random.Generator | int | None): Generator the torch seed
            is drawn from, or a seed to build one. Pass ``decoder.rng`` so
            sampling shares the decoder's stream. ``None`` uses torch's
            global RNG.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(sampled, probs)``, both of
        shape ``(B, L)`` on the logits' device. ``sampled`` holds int64 token
        ids; ``probs`` holds the float32 probability of each sampled token
        under the untempered softmax, so it stays meaningful as a confidence
        at any temperature.

    Raises:
        ValueError: If ``temperature`` is negative.

    Example:
        >>> import torch
        >>> logits = torch.tensor([[[0.0, 5.0, 1.0], [9.0, 0.0, 0.0]]])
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
    logits = to_tensor(logits).float()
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
            logits = logits.clone()
            logits[..., mask_token_id] = float("-inf")

    if temperature == 0.0:
        sampled = logits.argmax(dim=-1)
    else:
        generator = None
        if rng is not None:
            # torch's CPU generator keeps only the low 32 bits of this seed;
            # CUDA's Philox keeps all 64.
            generator = torch.Generator(device=logits.device)
            generator.manual_seed(
                int(np.random.default_rng(rng).integers(2**63))
            )
        # Shift by finite row max before dividing by temperature so small
        # temperatures never overflow float32 into inf / NaN.
        max_val = logits.amax(dim=-1, keepdim=True)
        shift = torch.where(torch.isfinite(max_val), max_val, 0.0)
        tempered = torch.softmax((logits - shift) / temperature, dim=-1)
        flat = tempered.reshape(-1, tempered.shape[-1])
        sampled = torch.multinomial(flat, 1, generator=generator)
        sampled = sampled.reshape(logits.shape[:-1])

    probs = torch.softmax(logits, dim=-1)
    probs = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
    return sampled, probs


def token_probs(
    logits: np.ndarray | torch.Tensor,
    tokens: np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Probability the model gives each given token, on the logits' device.

    Feeds `MaskGITDecoder`'s ``current_probs``: how much the model still
    trusts each token already in the sequence.

    Args:
        logits (torch.Tensor | np.ndarray of float, shape (B, L, V)): Model
            output scores.
        tokens (torch.Tensor | np.ndarray of int, shape (B, L)): Token at
            each position.

    Returns:
        torch.Tensor of float32, shape (B, L): Softmax probability of each
        token. Positions holding an id outside ``[0, V)``, such as a mask id
        the output layer does not predict, get 0.

    Example:
        >>> import torch
        >>> logits = torch.tensor([[[0.0, 0.0], [0.0, 9.0]]])
        >>> probs = token_probs(logits, torch.tensor([[0, 1]]))
        >>> [round(p, 3) for p in probs[0].tolist()]
        [0.5, 1.0]
        >>> token_probs(logits, torch.tensor([[2, 2]])).tolist()  # 2 >= V
        [[0.0, 0.0]]
    """
    logits = to_tensor(logits).float()
    tokens = to_tensor(tokens).to(device=logits.device, dtype=torch.long)
    vocab = logits.shape[-1]
    probs = torch.softmax(logits, dim=-1)
    valid = (tokens >= 0) & (tokens < vocab)
    safe = tokens.clamp(min=0, max=vocab - 1)
    picked = probs.gather(-1, safe.unsqueeze(-1))
    return torch.where(valid, picked.squeeze(-1), 0.0)


def loss_sums(
    token_loss: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    attention_mask: typing.Optional[torch.Tensor] = None,
    special_tokens_mask: typing.Optional[torch.Tensor] = None,
) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """Weighted loss and eligible-token count for `elbo_loss`, on the loss's device.

    Flattens every input, moves it to the loss's device and sums in
    float32, so CPU-side corruption outputs and a bfloat16 loss work as
    they come.

    Args:
        token_loss (torch.Tensor of float, shape (B*L,) or (B, L)): Loss at
            each position.
        labels (torch.Tensor of int, shape (B*L,) or (B, L)): ``-100`` where
            a position takes no loss.
        weights (torch.Tensor of float, shape (B*L,) or (B, L)): Each
            position's loss weight.
        attention_mask (torch.Tensor, shape (B*L,) or (B, L) | None):
            Nonzero at non-padding tokens; positions outside it take no loss
            and are not counted. None treats every position as non-padding.
        special_tokens_mask (torch.Tensor, shape (B*L,) or (B, L) | None):
            Nonzero (1) at special tokens (BOS, EOS, PAD, etc.) and 0
            everywhere else; special positions take no loss and are not
            counted. None treats no position as special.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Two scalars: the weighted loss
        summed over the eligible labelled positions, and the number of
        eligible tokens.

    Raises:
        ValueError: If ``token_loss``, ``weights``, ``attention_mask``, or
            ``special_tokens_mask`` does not match the number of positions in
            ``labels``.

    Example:
        >>> import torch
        >>> loss = torch.tensor([1.0, 2.0, 3.0, 4.0])
        >>> labels = torch.tensor([5, -100, 5, 5])
        >>> weights = torch.tensor([[2.0, 2.0], [1.0, 1.0]])  # (B, L)
        >>> [s.item() for s in loss_sums(loss, labels, weights)]
        [9.0, 4]
    """
    loss = to_tensor(token_loss).reshape(-1).float()
    device = loss.device
    labels = to_tensor(labels, device=device).reshape(-1)
    if loss.shape != labels.shape:
        raise ValueError(
            "token_loss must hold one loss per position; use reduction='none'"
        )
    weights = to_tensor(weights, device=device).reshape(-1).to(torch.float32)
    if weights.shape != loss.shape:
        raise ValueError(
            f"weights must hold one weight per position ({loss.shape[0]}), "
            f"got {weights.shape[0]}"
        )
    selected = labels != -100
    eligible: typing.Optional[torch.Tensor] = None
    if attention_mask is not None:
        real = to_tensor(attention_mask, device=device).reshape(-1).bool()
        if real.shape != loss.shape:
            raise ValueError(
                f"attention_mask must hold one entry per position "
                f"({loss.shape[0]}), got {real.shape[0]}"
            )
        eligible = real
    if special_tokens_mask is not None:
        non_special = ~to_tensor(
            special_tokens_mask, device=device
        ).reshape(-1).bool()
        if non_special.shape != loss.shape:
            raise ValueError(
                f"special_tokens_mask must hold one entry per position "
                f"({loss.shape[0]}), got {non_special.shape[0]}"
            )
        eligible = non_special if eligible is None else (eligible & non_special)
    if eligible is None:
        tokens = torch.tensor(loss.numel(), device=device)
    else:
        selected = selected & eligible
        tokens = eligible.sum()
    safe_loss = torch.where(selected, loss, 0.0)
    safe_weights = torch.where(selected, weights, 0.0)
    return (safe_loss * safe_weights).sum(), tokens


ArrayLike = torch.Tensor
