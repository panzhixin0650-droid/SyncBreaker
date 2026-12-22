"""Non-reentrant activation checkpointing for 24–32 GB GPUs (e.g., Huawei Cloud ModelArts V100-32GB).

Recomputes pure leaf blocks during backward without changing weights, PGD updates,
random draws, or dtypes. Mutable reference-attention controllers and CAF attention
collectors are intentionally excluded so their forward hooks run exactly once.
"""
from collections import Counter
from functools import wraps
import torch
from torch.utils.checkpoint import checkpoint
from diffusers.models.attention import FeedForward
from diffusers.models.attention_processor import Attention
from hallo.models.resnet import ResnetBlock3D
from .attention import CAFAttentionProcessor


def _needs_gradient(value):
    if isinstance(value, torch.Tensor):
        return value.requires_grad
    if isinstance(value, dict):
        return any(_needs_gradient(x) for x in value.values())
    if isinstance(value, (tuple, list)):
        return any(_needs_gradient(x) for x in value)
    return False


def _wrapped(forward):
    @wraps(forward)
    def call(*args, **kwargs):
        if torch.is_grad_enabled() and _needs_gradient((args, kwargs)):
            return checkpoint(
                forward,
                *args,
                use_reentrant=False,
                preserve_rng_state=True,
                **kwargs,
            )
        return forward(*args, **kwargs)
    return call


def install_pure_block_checkpoints(unet):
    counts = Counter()
    for _name, module in list(unet.named_modules()):
        pure = isinstance(module, (FeedForward, ResnetBlock3D))
        if isinstance(module, Attention):
            pure = not isinstance(module.processor, CAFAttentionProcessor)
        if pure and not getattr(module, "_huawei_checkpoint_installed", False):
            module.forward = _wrapped(module.forward)
            module._huawei_checkpoint_installed = True
            counts[type(module).__name__] += 1
    if not counts:
        raise RuntimeError("No pure blocks found for activation checkpointing")
    return dict(counts)
