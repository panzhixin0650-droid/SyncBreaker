"""Standalone single-sample active protection, rendering, and evaluation pipeline."""
from __future__ import annotations

import gc
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import soundfile as sf
import torch

from .attacks import run_caf, run_mis
from .io import atomic_json, load_image, load_waveform, save_image, save_video_outputs
from .metrics import Evaluator, audio_metrics, image_metrics, mouth_landmark_distance, video_pixel_metrics
from .mis_aligned import run_mis_aligned
from .victim import HalloVictim


def load_merged_config(config_path: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    base_path = root / "configs/final_midpoint_full_audio.json"
    base = json.loads(base_path.read_text()) if base_path.exists() else {}
    override = json.loads(config_path.read_text())
    return {**base, **override}


def _resolve_audio_mode(cfg: dict, channel_set: str, audio_mode: str) -> str:
    if audio_mode != "auto":
        return audio_mode
    is_r5 = cfg.get("audio_optimizer", {}).get("algorithm") == "balance_guard"
    if channel_set and channel_set != "none":
        return "dual_8khz" if is_r5 else "legacy_channel_caf"
    return "round5" if is_r5 else "legacy_caf"


def _run_fast_audio(mode: str, models_dir: Path, wave: np.ndarray, out_wav: Path, channel_set: str = "none") -> None:
    from .audio_guard import Guard, GuardConfig
    from .wave_front import VocalReplica

    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = Guard(str(models_dir), device=device)
    sep = VocalReplica(str(models_dir), device=device) if mode in ("round5", "dual_8khz", "spectral_mask") else None
    try:
        if mode == "round5":
            from .balance_guard import protect_blend, recipe
            acfg, route = recipe("half31")
            adv_w, _ = protect_blend(g, wave, acfg, route, sep)
            prot = adv_w[0].detach().cpu().numpy().astype(np.float32)
        elif mode == "dual_8khz":
            from .dual_path_8khz import protect_dual_8khz
            dmode = "single8k_31" if channel_set == "resample_8k" else "dual_eq_31"
            prot = protect_dual_8khz(g, sep, wave, mode=dmode)
        elif mode == "anti_clip":
            from .phase_guard import PhaseConfig, protect_phase
            pcfg = PhaseConfig(
                steps=100, snr_db=28.0, peak_db=-30.01, step_fraction=0.05,
                offsets=(0, 80, 160, 240, 320, -240, -160, -80), jitter=40, beta=4.0,
            )
            adv_w, _ = protect_phase(g, wave, pcfg)
            prot = adv_w[0].detach().cpu().numpy().astype(np.float32)
        elif mode == "spectral_mask":
            from .spectral_guard import Masking, apply as apply_spectral
            scfg = GuardConfig(steps=100, mode="pre", snr_db=34.0, peak_db=-30.01, ctc_weight=0.28, orthogonal=True)
            mask = Masking(exponent=0.17, raw_share=0.2, gain=0.92)
            adv_w, _ = apply_spectral(g, wave, scfg, mask, sep)
            prot = adv_w[0].detach().cpu().numpy().astype(np.float32)
        else:
            raise ValueError(f"Unsupported fast audio mode: {mode}")
    finally:
        del g, sep
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_wav, prot, 16000, subtype="FLOAT")


def run_single_sample(config_path: str, image_path: str, audio_path: str, output_dir: str,
                      render_videos: bool = True, channel_set: str = "none", audio_mode: str = "auto"):
    root = Path(__file__).resolve().parents[1]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_merged_config(Path(config_path))
    resolved_audio = _resolve_audio_mode(cfg, channel_set, audio_mode)

    with Image.open(image_path) as img:
        clean_pil = ImageOps.exif_transpose(img).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
    clean_img_p = out / "clean_portrait.png"
    clean_pil.save(clean_img_p)

    conv_wav = out / "_input_16k.wav"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(audio_path),
         "-ac", "1", "-ar", "16000", "-t", "3.20", "-c:a", "pcm_f32le", str(conv_wav)],
        check=True,
    )
    wave, _ = sf.read(conv_wav, dtype="float32")
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    wave = np.pad(wave, (0, max(0, 51200 - len(wave))))[:51200]
    clean_wav_p = out / "clean_audio_16k.wav"
    sf.write(clean_wav_p, wave, 16000, subtype="FLOAT")
    conv_wav.unlink(missing_ok=True)

    sig = {
        "image_sha256": hashlib.sha256(clean_img_p.read_bytes()).hexdigest(),
        "audio_sha256": hashlib.sha256(clean_wav_p.read_bytes()).hexdigest(),
        "channel_set": channel_set,
        "audio_mode": resolved_audio,
        "config": cfg,
    }
    sig_path = out / "input_signature.json"
    if not sig_path.exists() or json.loads(sig_path.read_text()) != sig:
        for sub in ("caf", "caf_resample_eot", "caf_resample_8k", "mis", "face_cache", "prot_face_cache"):
            shutil.rmtree(out / sub, ignore_errors=True)
        atomic_json(sig_path, sig)

    prot_wav_p = out / "caf/audio.wav"
    if resolved_audio in ("round5", "dual_8khz", "anti_clip", "spectral_mask"):
        _run_fast_audio(resolved_audio, root / "assets/pretrained_models", wave, prot_wav_p, channel_set)

    victim = HalloVictim(cfg)
    face = victim.preprocess_image(str(clean_img_p), out / "face_cache")
    img_t = load_image(clean_img_p)
    wav_t = load_waveform(clean_wav_p)
    seed = int(cfg.get("seed", 20261016))

    if resolved_audio == "legacy_channel_caf":
        from .caf_channel_robust import run_channel_robust_caf
        caf_res = run_channel_robust_caf(victim, img_t, wav_t, face, out, seed + 1000000,
                                         time.time() + 7200, channel_set=channel_set)
        if not caf_res.get("complete"):
            raise RuntimeError(f"Channel CAF incomplete ({caf_res.get('step')}/{caf_res.get('iterations')})")
        prot_wav_p = Path(caf_res["audio"])
    elif resolved_audio == "legacy_caf":
        caf_res = run_caf(victim, img_t, wav_t, face, out, seed + 1000000, time.time() + 7200)
        if not caf_res.get("complete"):
            raise RuntimeError(f"CAF incomplete ({caf_res.get('step')}/{caf_res.get('iterations')})")

    if "image_optimizer" in cfg:
        with torch.no_grad():
            feats, _ = victim.audio_features(wav_t)
        adv_img, img_meta = run_mis_aligned(victim, img_t, feats, face, cfg["image_optimizer"], seed)
        prot_img_p = out / "protected_portrait.png"
        save_image(prot_img_p, adv_img[0])
    else:
        mis_res = run_mis(victim, img_t, wav_t, face, out, seed, time.time() + 7200)
        if not mis_res.get("complete"):
            raise RuntimeError(f"MIS incomplete ({mis_res.get('step')}/{mis_res.get('iterations')})")
        prot_img_p = out / "mis/image.png"
        img_meta = {}

    summary = {
        "config": cfg.get("name"),
        "audio_mode": resolved_audio,
        "input_image_fidelity": image_metrics(np.array(Image.open(clean_img_p)), np.array(Image.open(prot_img_p))),
        "input_audio_fidelity": audio_metrics(sf.read(clean_wav_p, dtype="float32")[0], sf.read(prot_wav_p, dtype="float32")[0]),
        "aligned_meta": img_meta,
    }
    if render_videos:
        n_frames = int(cfg.get("generation_frames", 80))
        clean_t = victim.generate(img_t, wav_t, face, frames=n_frames)
        save_video_outputs(out / "generated/clean", clean_t, str(clean_wav_p))
        prot_face = victim.preprocess_image(str(prot_img_p), out / "prot_face_cache")
        joint_t = victim.generate(load_image(prot_img_p), load_waveform(prot_wav_p), prot_face, frames=n_frames)
        save_video_outputs(out / "generated/joint", joint_t, str(prot_wav_p))
        clean_np = np.load(out / "generated/clean/frames.npy")
        joint_np = np.load(out / "generated/joint/frames.npy")
        ev = Evaluator(device=str(victim.device))
        c_boxes, c_lm = ev.geometry(clean_np)
        j_boxes, j_lm = ev.geometry(joint_np)
        summary["video_disruption"] = {**video_pixel_metrics(clean_np, joint_np), **mouth_landmark_distance(c_lm, j_lm)}
        c_crops, c_cov = ev.sync_crops(clean_np, c_boxes)
        j_crops, j_cov = ev.sync_crops(joint_np, j_boxes)
        if j_crops is None and np.isfinite(c_boxes).all(axis=1).sum() >= 25:
            j_crops, _ = ev.sync_crops(joint_np, c_boxes)
            j_cov = {**j_cov, "crop_method": "paired_clean_track_fallback"}
        summary["clean_sync"] = ({**ev.sync_score(c_crops, wave), **c_cov} if c_crops is not None else c_cov)
        prot_wave = sf.read(prot_wav_p, dtype="float32")[0]
        summary["joint_sync"] = ({**ev.sync_score(j_crops, prot_wave), **j_cov} if j_crops is not None else j_cov)

    atomic_json(out / "summary_metrics.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary
