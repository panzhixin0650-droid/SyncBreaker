"""Public-Hallo branch-aligned two-stage proactive portrait protection (SyncBreaker-Aligned).

Key findings addressed relative to the baseline HalloVictim MIS wrapper:
1. Execution-branch alignment: unmodified upstream Hallo (scripts/inference.py) builds
   denoising_unet via from_pretrained_2d (leaving training=True) and enables gradient
   checkpointing, which executes the `self.training and self.gradient_checkpointing`
   branch in DownBlock3D/UpBlock3D (concatenating 2 motion frames and passing motion_scale).
   Calling `.eval()` silently took the opposite branch.
2. Input-fidelity control: per-step Polyak projection onto {I-PSNR >= psnr_min,
   I-SSIM >= ssim_min} paired with square-root power-momentum updates avoids flat-skin
   SSIM collapse while staying strictly inside L_inf <= 16/255.
3. Proactive two-stage objective (portrait-only, zero clean-video access):
   - Stage 1 (steps < stage1_end): full-clip 4-window epsilon-MIS + 2-slot persistent
     DDIM hinged portrait-latent divergence (CFG=3.5) + VAE latent shift.
   - Stage 2 (steps >= stage1_end): full-clip 4-window epsilon-MIS polish + soft VAE
     floor guard.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as _torch_ckpt


@contextmanager
def public_hallo_branch(victim: Any):
    """Temporarily align victim.net.denoising_unet with unmodified public Hallo inference.

    Uses a passthrough checkpoint shim inside the context so torch.autograd.grad works
    with exact mathematical equivalence to reentrant gradient checkpointing, then restores
    the previous checkpoint function and UNet training mode on exit.
    """
    unet = victim.net.denoising_unet
    was_training = unet.training
    prev_gc = [
        (mod, getattr(mod, "gradient_checkpointing"))
        for mod in unet.modules()
        if hasattr(mod, "gradient_checkpointing")
    ]
    prev_ckpt = _torch_ckpt.checkpoint

    def _passthrough(function, *args, **kwargs):
        kwargs.pop("use_reentrant", None)
        return function(*args, **kwargs)

    _torch_ckpt.checkpoint = _passthrough
    try:
        unet.train()
        unet.enable_gradient_checkpointing()
        yield
    finally:
        _torch_ckpt.checkpoint = prev_ckpt
        for mod, flag in prev_gc:
            setattr(mod, "gradient_checkpointing", flag)
        unet.train(was_training)


def _gaussian_window(device: torch.device) -> torch.Tensor:
    coords = torch.arange(11, dtype=torch.float32, device=device) - 5.0
    g = torch.exp(-(coords ** 2) / (2.0 * (1.5 ** 2)))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous()


def differentiable_ssim(x: torch.Tensor, y: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Gaussian-weighted SSIM matching skimage's default 11x11 sigma=1.5 window."""
    c1, c2 = 1e-4, 9e-4
    conv = lambda t: F.conv2d(t, window, groups=3)
    mx, my = conv(x), conv(y)
    sx = conv(x * x) - mx * mx
    sy = conv(y * y) - my * my
    sxy = conv(x * y) - mx * my
    num = (2.0 * mx * my + c1) * (2.0 * sxy + c2)
    den = (mx * mx + my * my + c1) * (sx + sy + c2)
    return (num / den).mean()


class FidelityProjector:
    """Polyak projection onto {MSE <= mse_max, SSIM >= ssim_min}."""

    def __init__(self, x0: torch.Tensor, psnr_min: float = 30.2, ssim_min: float = 0.725):
        self.x0 = x0
        self.window = _gaussian_window(x0.device)
        self.mse_max = 10.0 ** (-float(psnr_min) / 10.0)
        self.ssim_min = float(ssim_min)

    def stats(self, delta: torch.Tensor) -> tuple[float, float]:
        mse = float(delta.square().mean())
        ssim = float(differentiable_ssim(self.x0 + delta, self.x0, self.window))
        return mse, ssim

    def project(self, delta: torch.Tensor, inner_steps: int = 10) -> torch.Tensor:
        for _ in range(int(inner_steps)):
            with torch.enable_grad():
                v = delta.detach().requires_grad_(True)
                mse = v.square().mean()
                ss = differentiable_ssim(self.x0 + v, self.x0, self.window)
                f1 = F.relu(mse / self.mse_max - 1.0)
                f2 = F.relu((self.ssim_min - ss) / (1.0 - self.ssim_min))
                if float(f1) <= 1e-4 and float(f2) <= 1e-4:
                    break
                f = f1 + f2
                grad = torch.autograd.grad(f, v)[0]
            step = 1.1 * float(f) / (float(grad.square().sum()) + 1e-20)
            delta = delta - step * grad
        return delta.detach()


class ConditionalRefHelper:
    """Conditional-half ReferenceNet pass matching upstream [c, u, c] tiling."""

    def __init__(self, victim: Any, face: dict, frames: int):
        self.victim = victim
        self.frames = frames
        with torch.no_grad():
            victim.reset_controls(False)
            self.cond = victim.prepare_condition(face, frames, False)
            self.full = victim.prepare_condition(face, frames, True)
            u, c = self.full["encoder_hidden_states"].chunk(2)
        self.ehs_ref = torch.cat([c, u, c], dim=0)

    def write(self, lat3: torch.Tensor) -> None:
        v = self.victim
        v.clear_reference()
        v.net.reference_unet(
            lat3.to(v.dtype),
            torch.zeros(3, device=v.device, dtype=torch.long),
            encoder_hidden_states=self.ehs_ref,
            return_dict=False,
        )
        v.reader.update(v.writer, dtype=v.dtype)


def x0_from_v(v_pred: torch.Tensor, z: torch.Tensor, alpha_bar: torch.Tensor) -> torch.Tensor:
    return alpha_bar.sqrt() * z.float() - (1.0 - alpha_bar).sqrt() * v_pred.float()


def run_mis_aligned(
    victim: Any,
    image: torch.Tensor,
    audio_features: torch.Tensor,
    face: dict,
    cfg: dict,
    seed: int,
) -> tuple[torch.Tensor, dict]:
    """Run proactive portrait-only two-stage SyncBreaker-Aligned optimization.

    Parameters
    ----------
    victim:
        Loaded HalloVictim instance.
    image:
        Clean portrait tensor in [0, 1], shape (1, 3, 512, 512) or (3, 512, 512).
    audio_features:
        Audio neighbourhood features tensor, shape (1, T, 5, 12, 768).
    face:
        Preprocessed face conditioning dictionary from ImageProcessor.
    cfg:
        Image optimizer hyperparameter dictionary (see configs/aligned_g6c.json).
    seed:
        Deterministic RNG seed for timestep/chunk/noise sampling.
    """
    dev = victim.device
    x0 = image.to(dev, torch.float32).reshape(1, 3, 512, 512)
    feats = audio_features.to(dev)
    rng = torch.Generator("cpu").manual_seed(int(seed))

    steps = int(cfg.get("steps", 100))
    eps = float(cfg.get("eps", 16.0 / 255.0))
    stage1_end = int(cfg.get("stage1_end", 48))
    temporal_mean_div = bool(cfg.get("temporal_mean_div", False))
    w_div = float(cfg.get("w_div", 0.85))
    div_tau = float(cfg.get("div_tau", 1.15))
    cfg_w = float(cfg.get("cfg_w", 3.5))
    w_lip = float(cfg.get("w_lip", 0.0))
    w_lip_s1 = float(cfg.get("w_lip_s1", 0.0))
    lip_mis_boost = float(cfg.get("lip_mis_boost", 0.0))
    w_vae1 = float(cfg.get("w_vae1", 0.45))
    vae_tau = float(cfg.get("vae_tau", 1.50))
    w_vae2 = float(cfg.get("w_vae2", 0.30))
    vae_floor = float(cfg.get("vae_floor", 1.35))
    psnr_min = float(cfg.get("psnr_min", cfg.get("psnr", 30.2)))
    ssim_min = float(cfg.get("ssim_min", cfg.get("ssim", 0.725)))
    polyak_inner = int(cfg.get("polyak_inner_steps", 10))
    mom_beta = float(cfg.get("momentum", 0.6))
    power_p = float(cfg.get("power_p", 0.5))
    lr_max = float(cfg.get("lr_max", 1.5 / 255.0))
    lr_min_ratio = float(cfg.get("lr_min_ratio", 0.15))
    n_slots = int(cfg.get("ddim_slots", 2))
    ddim_steps = int(cfg.get("ddim_steps", 40))
    mis_intervals = cfg.get("mis_intervals", [[0, 100], [100, 200], [200, 300], [300, 400]])

    lip_m = face["lip_mask"][0].reshape(1, 1, 1, 64, 64).to(dev, torch.float32)
    lip_sum = lip_m.sum().clamp_min(1.0)
    lip_mis_w = 1.0 + lip_mis_boost * lip_m
    lip_mis_w = lip_mis_w / lip_mis_w.mean()

    fid = FidelityProjector(x0, psnr_min=psnr_min, ssim_min=ssim_min)
    with torch.no_grad():
        z_clean = victim.encode_image(x0)

    ac = victim.scheduler.alphas_cumprod.to(dev)
    ts = [int(round(1000 - k * 1000 / ddim_steps)) - 1 for k in range(ddim_steps)]
    nch = max(1, feats.shape[1] // 16)

    def new_slot(chunk: int, i0: int) -> dict:
        st = chunk * 16 + int(torch.randint(0, 16 - 4 + 1, (1,), generator=rng))
        noise = torch.randn((1, 4, 4, 64, 64), generator=rng).to(dev)
        a = ac[ts[i0]]
        z = a.sqrt() * z_clean.unsqueeze(2).expand(-1, -1, 4, -1, -1) + (1.0 - a).sqrt() * noise
        return {"chunk": chunk, "start": st, "i": i0, "z": z, "motion": None}

    slots = [new_slot(0, (j * ddim_steps) // n_slots) for j in range(n_slots)]
    delta = torch.zeros_like(x0)
    mom = torch.zeros_like(x0)
    grad_scale = 1024.0
    t0 = time.monotonic()

    with public_hallo_branch(victim):
        cond4 = ConditionalRefHelper(victim, face, frames=4)
        for step in range(steps):
            x = (x0 + delta).clamp(0.0, 1.0).detach().requires_grad_(True)
            lat = victim.encode_image(x)
            leaf = lat.detach().requires_grad_(True)

            g_mis = torch.zeros_like(leaf)
            g_lip = torch.zeros_like(leaf)
            victim.collector.clear()
            victim.reset_controls(False)
            cond4.write(leaf.repeat(3, 1, 1, 1))
            for idx, (lo, hi) in enumerate(mis_intervals):
                ch_m = int(torch.randint(0, nch, (1,), generator=rng))
                st_m = ch_m * 16 + int(torch.randint(0, 16 - 4 + 1, (1,), generator=rng))
                with torch.no_grad():
                    tok_m = victim.project_audio(feats[:, st_m : st_m + 4])
                tm = int(torch.randint(lo, hi, (1,), generator=rng))
                am = ac[tm]
                ttm = torch.tensor([tm], device=dev)
                nm = torch.randn((1, 4, 4, 64, 64), generator=rng).to(dev)
                zm = am.sqrt() * leaf.unsqueeze(2).expand(-1, -1, 4, -1, -1) + (1.0 - am).sqrt() * nm
                vm = victim.denoise(zm, ttm, tok_m, cond4.cond).float()
                eps_hat = am.sqrt() * vm + (1.0 - am).sqrt() * zm.float()
                lm = (lip_mis_w * (eps_hat - nm).square()).mean()
                if w_lip > 0.0:
                    x0_m = x0_from_v(vm, zm, am)
                    l_lv = ((x0_m - x0_m.mean(dim=2, keepdim=True)).square() * lip_m).sum() / (16.0 * lip_sum)
                    gm = torch.autograd.grad(lm * grad_scale, leaf, retain_graph=True)[0] / grad_scale
                    gl = torch.autograd.grad(
                        l_lv * grad_scale, leaf, retain_graph=(idx + 1 < len(mis_intervals))
                    )[0] / grad_scale
                    if torch.isfinite(gl).all():
                        g_lip += gl
                else:
                    gm = torch.autograd.grad(
                        lm * grad_scale, leaf, retain_graph=(idx + 1 < len(mis_intervals))
                    )[0] / grad_scale
                if torch.isfinite(gm).all():
                    g_mis += gm
                del vm, lm
            victim.clear_reference()

            g_div = torch.zeros_like(leaf)
            g_lip_s1 = torch.zeros_like(leaf)
            if step < stage1_end and (w_div > 0.0 or w_lip_s1 > 0.0):
                for j, sl in enumerate(slots):
                    i = sl["i"]
                    t = ts[i]
                    a = ac[t]
                    z = sl["z"]
                    tt = torch.tensor([t], device=dev)
                    mot = leaf.expand(2, -1, -1, -1) if sl["motion"] is None else sl["motion"].to(dev)
                    with torch.no_grad():
                        tok = victim.project_audio(feats[:, sl["start"] : sl["start"] + 4])
                        victim.reset_controls(True)
                        victim.write_reference(torch.cat([leaf.detach(), mot.detach()]), cond4.full, True)
                        un = victim.denoise(
                            torch.cat([z, z]).detach(),
                            tt,
                            torch.cat([torch.zeros_like(tok), tok]),
                            cond4.full,
                        ).chunk(2)[0].float()
                        victim.clear_reference()
                    victim.reset_controls(False)
                    cond4.write(torch.cat([leaf, mot]))
                    vc = victim.denoise(z, tt, tok, cond4.cond).float()
                    vg = un + cfg_w * (vc - un)
                    x0h = x0_from_v(vg, z, a)
                    x0_mean = x0h.mean(dim=2)
                    if temporal_mean_div:
                        e_target = (x0_mean - z_clean).square().mean()
                        l_div = F.relu(div_tau - e_target)
                    else:
                        e_frame = (x0h - z_clean.unsqueeze(2).expand_as(x0h)).square().mean(dim=(1, 3, 4))
                        l_div = F.relu(div_tau - e_frame).mean()
                    l_l1 = ((x0h - x0_mean.unsqueeze(2)).square() * lip_m).sum() / (16.0 * lip_sum)
                    need_div = w_div > 0.0 and float(l_div.detach()) > 1e-6
                    need_l1 = w_lip_s1 > 0.0
                    if need_div:
                        gd = torch.autograd.grad(l_div * grad_scale, leaf, retain_graph=need_l1)[0] / grad_scale
                        if torch.isfinite(gd).all():
                            g_div += gd
                    if need_l1:
                        gl1 = torch.autograd.grad(l_l1 * grad_scale, leaf)[0] / grad_scale
                        if torch.isfinite(gl1).all():
                            g_lip_s1 += gl1
                    with torch.no_grad():
                        vgd = vg.detach()
                        x0d = x0_from_v(vgd, z, a)
                        sl["i"] += 1
                        if sl["i"] >= ddim_steps:
                            ch = (sl["chunk"] + 1) % nch
                            mo = x0d[0, :, -2:].permute(1, 0, 2, 3).float() if ch > 0 else None
                            sl.update(new_slot(ch, 0))
                            sl["motion"] = mo
                        else:
                            a2 = ac[ts[sl["i"]]]
                            e_eps = a.sqrt() * vgd + (1.0 - a).sqrt() * z
                            sl["z"] = a2.sqrt() * x0d + (1.0 - a2).sqrt() * e_eps
                    victim.clear_reference()
                    del vc, vg, x0h, l_div, l_l1

            v_err = F.mse_loss(leaf, z_clean)
            target_tau = vae_tau if step < stage1_end else vae_floor
            w_v = w_vae1 if step < stage1_end else w_vae2
            g_vae = torch.zeros_like(leaf)
            if w_v > 0.0 and float(v_err.detach()) < target_tau:
                gv = torch.autograd.grad(F.relu(target_tau - v_err), leaf)[0]
                if torch.isfinite(gv).all():
                    g_vae = gv

            gsum = torch.zeros_like(leaf)
            if float(g_mis.norm()) > 1e-12:
                gsum += g_mis / g_mis.norm()
            if w_lip > 0.0 and float(g_lip.norm()) > 1e-12:
                gsum += w_lip * (g_lip / g_lip.norm())
            if float(g_div.norm()) > 1e-12:
                gsum += w_div * (g_div / g_div.norm())
            if w_lip_s1 > 0.0 and float(g_lip_s1.norm()) > 1e-12:
                gsum += w_lip_s1 * (g_lip_s1 / g_lip_s1.norm())
            if w_v > 0.0 and float(g_vae.norm()) > 1e-12:
                gsum += w_v * (g_vae / g_vae.norm())

            g = torch.autograd.grad(lat, x, grad_outputs=gsum)[0]
            with torch.no_grad():
                g = g / (g.abs().mean() + 1e-20)
                lr = lr_max * (lr_min_ratio + (1.0 - lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                mom = mom_beta * mom + g
                d = -mom.sign() * mom.abs().pow(power_p)
                d = d / (d.square().mean().sqrt() + 1e-20)
                delta = fid.project((delta + lr * d).clamp(-eps, eps), polyak_inner)
                delta = (x0 + delta.clamp(-eps, eps)).clamp(0.0, 1.0) - x0

    adv = (x0 + delta).clamp(0.0, 1.0).detach()
    mse, ssim = fid.stats(adv - x0)
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    with torch.no_grad():
        vae_final = float(F.mse_loss(victim.encode_image(adv), z_clean))
    meta = {
        "seconds": round(time.monotonic() - t0, 1),
        "i_psnr": psnr,
        "i_ssim": ssim,
        "i_linf": float((adv - x0).abs().max()),
        "vae_mse": vae_final,
        "steps": steps,
        "proactive_portrait_only": True,
    }
    return adv, meta
