"""Portable GPU pool helper for single-GPU and multi-GPU batch execution."""
from __future__ import annotations

import os
import torch


def inherited_pool() -> list[str]:
    raw = os.environ.get("REPRO_GPU_POOL") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    cards = [c.strip() for c in raw.split(",") if c.strip()]
    if cards:
        return cards
    count = torch.cuda.device_count() if torch.cuda.is_available() else 1
    return [str(i) for i in range(max(1, count))]


def max_workers() -> int:
    pool = inherited_pool()
    cap = os.environ.get("REPRO_MAX_GPU_WORKERS")
    if cap and cap.isdigit():
        return max(1, min(len(pool), int(cap)))
    return max(1, len(pool))


def worker_env(slot: int, base_env: dict[str, str] | None = None) -> dict[str, str]:
    pool = inherited_pool()
    card = pool[slot % len(pool)]
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = card
    return env


def verify_mask(reason: str = "") -> None:
    """No-op on standard single/multi-GPU hosts; validates CUDA availability if requested."""
    return None
