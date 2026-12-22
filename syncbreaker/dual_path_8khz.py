"""Expansion 1: Dual-Path EOT 31 dB audio protection against 8 kHz narrowband resampling."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import subprocess
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio

try:
    from .audio_guard import Guard, dispersion, envelope, unit
    from .wave_front import VocalReplica
except ImportError:
    from audio_guard import Guard, dispersion, envelope, unit
    from wave_front import VocalReplica


def resample_8k_diff(wave: torch.Tensor) -> torch.Tensor:
    y = torchaudio.functional.resample(wave, 16000, 8000, lowpass_filter_width=16)
    return torchaudio.functional.resample(y, 8000, 16000, lowpass_filter_width=16)[..., : wave.shape[-1]]


def ffmpeg_8k(src_wav: str | Path, dst_wav: str | Path) -> None:
    dst = Path(dst_wav)
    tmp8 = str(dst) + f".{os.getpid()}.8k.wav"
    tmp16 = str(dst) + f".{os.getpid()}.16k.wav"
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src_wav), "-ar", "8000", "-ac", "1", tmp8], check=True)
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", tmp8, "-ar", "16000", "-ac", "1", tmp16], check=True)
        os.replace(tmp16, dst)
    finally:
        for p in (tmp8, tmp16):
            if os.path.exists(p):
                os.remove(p)


def protect_dual_8khz(
    g: Guard,
    sep: VocalReplica,
    wave: np.ndarray | torch.Tensor,
    mode: str = "dual_eq_31",
    snr_db: float = 31.0,
    beta: float = 6.0,
    steps: int = 100,
    native_from: int = 50,
) -> np.ndarray:
    if mode not in ("dual_eq_31", "dual_sm_31", "single8k_31"):
        raise ValueError(f"Unsupported mode: {mode}")
    x = torch.as_tensor(wave, device=g.device, dtype=torch.float32).detach().reshape(1, -1)
    if x.shape[1] != 51200 or not torch.isfinite(x).all():
        raise ValueError("Expected mono 16 kHz waveform with 51200 samples (3.2 s).")
    peak = x.abs().amax(1, keepdim=True)
    if float(peak.min()) < 1e-6:
        raise ValueError("Silent input waveform.")
    eps = peak * 10 ** (-30.01 / 20)
    radius = x.square().mean(1, keepdim=True).sqrt() * 10 ** (-snr_db / 20)
    env = envelope(x, 0.28)
    proj = lambda u: g.extract(u)[2]
    with torch.no_grad():
        teacher = (g.logits(x) / 2.0).softmax(-1)
        center = proj(torch.zeros_like(x[:1])).mean(1)
        orig16 = dispersion(proj(x)).clamp_min(1e-6)
        orig8 = dispersion(proj(resample_8k_diff(x))).clamp_min(1e-6)
        nat16 = dispersion(proj(sep(x))).clamp_min(1e-6)
        nat8 = dispersion(proj(sep(resample_8k_diff(x)))).clamp_min(1e-6)
    d = torch.zeros_like(x)
    m = torch.zeros_like(x)
    for i in range(steps):
        a = (x + d).detach().requires_grad_(True)

        def branch(w, scale):
            q = proj(w)
            loss = (dispersion(q) + 0.085 * (q.mean(1) - center).square().mean(-1)) / scale
            return unit(torch.autograd.grad(loss.sum(), a)[0]), loss.detach()

        if mode == "single8k_31":
            g8, l8 = branch(resample_8k_diff(a), orig8)
            if i >= native_from:
                gv8, _ = branch(sep(resample_8k_diff(a)), nat8)
                g8 = unit(0.5 * g8 + 0.5 * gv8)
            grad = g8
        else:
            g16, l16 = branch(a, orig16)
            g8, l8 = branch(resample_8k_diff(a), orig8)
            if i >= native_from:
                gv16, lv16 = branch(sep(a), nat16)
                gv8, lv8 = branch(sep(resample_8k_diff(a)), nat8)
                g16, l16 = unit(0.5 * g16 + 0.5 * gv16), 0.5 * (l16 + lv16)
                g8, l8 = unit(0.5 * g8 + 0.5 * gv8), 0.5 * (l8 + lv8)
            if mode == "dual_sm_31":
                w = torch.softmax(beta * torch.stack([l16, l8], dim=1), dim=1)
                grad = unit(w[:, 0:1] * g16 + w[:, 1:2] * g8)
            else:
                grad = unit(0.5 * g16 + 0.5 * g8)
        kl = F.kl_div((g.logits(a) / 2.0).log_softmax(-1), teacher, reduction="none").sum(-1).mean(-1)
        guide = unit(torch.autograd.grad(kl.sum(), a)[0])
        alpha = (kl.detach() / 0.02).clamp(0, 1)[:, None]
        grad = grad + alpha * (0.28 - (grad * guide).mean(-1, keepdim=True).clamp_max(0.0)) * guide
        with torch.no_grad():
            m = 0.6 * m + grad
            direction = m.sign() * m.abs().clamp_min(1e-16).pow(0.65) * env
            lr = eps * 0.045 * (0.1 + 0.90 * 0.5 * (1 + math.cos(math.pi * i / steps)))
            d = (d - lr * unit(direction)).clamp(-eps * env, eps * env)
            d = d * (radius / d.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)).clamp_max(1.0)
            lim = peak.clamp_min(1.0)
            d = (x + d).clamp(-lim, lim) - x
    return (x + d).detach()[0].cpu().numpy().astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Dual-Path EOT 8 kHz narrowband-resampling robust audio guard")
    ap.add_argument("--audio", required=True, help="Input 16 kHz mono 3.2 s WAV file")
    ap.add_argument("--output", required=True, help="Output protected 16 kHz WAV file")
    ap.add_argument("--models-dir", default="assets/pretrained_models")
    ap.add_argument("--mode", default="dual_eq_31", choices=["dual_eq_31", "dual_sm_31", "single8k_31"])
    ap.add_argument("--emit-8k", action="store_true", help="Also emit ffmpeg 16k->8k->16k simulated test WAV")
    args = ap.parse_args()
    w, sr = sf.read(args.audio, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != 16000 or len(w) != 51200:
        raise ValueError("Input WAV must be 16 kHz mono with 51200 samples (3.2 s).")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = Guard(args.models_dir, device=device)
    sep = VocalReplica(args.models_dir, device=device)
    adv = protect_dual_8khz(g, sep, w, mode=args.mode)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, adv, 16000, subtype="FLOAT")
    if args.emit_8k:
        ffmpeg_8k(out, out.with_name(out.stem + "_8k.wav"))


if __name__ == "__main__":
    main()
