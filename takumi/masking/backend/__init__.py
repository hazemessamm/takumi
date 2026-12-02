"""Tensor-framework backend for ``takumi.masking``, chosen once at import.

``TAKUMI_MASKING_BACKEND`` (``"torch"``, the default, or ``"jax"``) picks the
module bound to ``backend``. Both modules expose the same interface:

- ``to_tensor(x, *, device=None)`` / ``to_numpy(x)`` — convert between NumPy
  and the framework's array type.
- ``device_of(x)`` — the device a framework array lives on, or ``None``.
- ``cast(x, dtype)`` — cast a framework array or NumPy array to ``dtype``.
- ``framework()`` — the backend's name, ``"torch"`` or ``"jax"``.
- ``sample(logits, mask_token_id, temperature, rng)`` — on-device sampling
  of one token per position, for `MaskGITDecoder`.
- ``token_probs(logits, tokens)`` — on-device probability of the tokens
  already in a sequence, for `MaskGITDecoder`'s confidence remasking.
- ``loss_sums(token_loss, labels, weights, attention_mask, special_tokens_mask)``
  — the weighted loss and eligible-token count `elbo_loss` divides, on the
  loss's device.
- ``ArrayLike`` — the framework's array type.

Example:
    >>> from takumi.masking import backend
    >>> backend.framework() in ("torch", "jax")
    True
"""

import logging
import os

logger = logging.getLogger(__name__)

_BACKEND = os.environ.get("TAKUMI_MASKING_BACKEND", "torch")

# The framework is a hard requirement of `takumi.masking` only — `takumi.packing`
# is numpy-only and never reaches this module. Translate the bare
# ModuleNotFoundError into a message that says which extra to install.
if _BACKEND == "torch":
    try:
        from takumi.masking.backend import torch_backend as backend
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "torch":
            raise
        raise ImportError(
            "takumi.masking needs PyTorch for the default 'torch' backend. "
            "Install it with `pip install takumi[torch]`, or set "
            "TAKUMI_MASKING_BACKEND=jax before importing to use JAX instead. "
            "takumi.packing requires neither."
        ) from exc

    logger.debug("Using PyTorch backend for takumi.masking.")
elif _BACKEND in ("JAX", "jax"):
    try:
        from takumi.masking.backend import jax_backend as backend
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] != "jax":
            raise
        raise ImportError(
            "TAKUMI_MASKING_BACKEND=jax needs JAX. Install it with "
            "`pip install jax`. takumi.packing requires neither backend."
        ) from exc

    logger.debug("Using JAX backend for takumi.masking.")
else:
    raise ValueError(f"Unsupported TAKUMI_MASKING_BACKEND: {_BACKEND!r}")
