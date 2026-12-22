"""Extract spectrum energy data + CAF spatial attention heatmaps on paper_figure5."""
import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "runtime"
FIG5 = ROOT / "figure5-factorial-20261123"
BONUS = ROOT / "bonus-home-20261123"
OUT = ROOT / "mech-visuals-20261125"
OUT.mkdir(parents=True, exist_ok=True)


def extract_spectra():
    cases = {
        "paper": "paper_figure5",
        "hdtf": "hdtf_DebFischer2_021",
        "celeb": "celeb_062954",
    }
    summary = {}
    for key, sid in cases.items():
        inp = BONUS / "formal/inputs" / sid
        clean, sr = sf.read(inp / "clean.wav", dtype="float32")
        caf, _ = sf.read(inp / "caf.wav", dtype="float32")
        caf_res, _ = sf.read(inp / "baseline.wav", dtype="float32")
        dual, _ = sf.read(BONUS / "optimization" / sid / "dual/audio.wav", dtype="float32")
        dual_res, _ = sf.read(inp / "dual.wav", dtype="float32")
        # Resample clean through the exact same ffmpeg 16k->8k->16k path to isolate perturbation after channel
        import subprocess, tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav") as t1, tempfile.NamedTemporaryFile(suffix=".wav") as t2:
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(inp / "clean.wav"), "-ar", "8000", t1.name], check=True)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", t1.name, "-ar", "16000", "-c:a", "pcm_f32le", t2.name], check=True)
            clean_res, _ = sf.read(t2.name, dtype="float32")
        n = min(len(clean), len(clean_res), len(caf_res), len(dual_res))
        deltas = {
            "caf_direct": caf[:n] - clean[:n],
            "caf_resampled": caf_res[:n] - clean_res[:n],
            "dual_direct": dual[:n] - clean[:n],
            "dual_resampled": dual_res[:n] - clean_res[:n],
        }
        freqs = np.fft.rfftfreq(n, d=1.0 / sr)
        high = freqs >= 4000.0
        low = (freqs >= 50.0) & (freqs < 4000.0)
        stats = {}
        curves = {}
        for name, d in deltas.items():
            power = np.abs(np.fft.rfft(d)) ** 2
            total_e = float(power.sum()) + 1e-18
            high_ratio = float(power[high].sum() / total_e)
            low_ratio = float(power[low].sum() / total_e)
            # Smooth into 160 bins (50 Hz each from 0 to 8000 Hz)
            bins = np.linspace(0, 8000, 161)
            binned = [float(power[(freqs >= bins[i]) & (freqs < bins[i + 1])].mean()) for i in range(160)]
            stats[name] = {"high_4k_ratio": high_ratio, "low_4k_ratio": low_ratio, "rms": float(np.sqrt(np.mean(d**2)))}
            curves[name] = binned
        summary[key] = {"sample": sid, "stats": stats, "bins_hz": list(np.linspace(25, 7975, 160)), "curves": curves}
    (OUT / "spectra.json").write_text(json.dumps(summary, indent=2))


def extract_attention():
    os.chdir(ROOT / "paper-alignment/upstream")
    from hallo.datasets.image_processor import ImageProcessor
    from syncbreaker.io import load_image, load_waveform
    from syncbreaker.victim import HalloVictim

    config = json.loads((RT / "configs/final_midpoint_full_audio.json").read_text())
    clean_png = FIG5 / "formal/inputs/paper_figure5/clean.png"
    inp = BONUS / "formal/inputs/paper_figure5"
    wavs = {
        "clean": inp / "clean.wav",
        "caf_direct": inp / "caf.wav",
        "caf_resampled": inp / "baseline.wav",
        "dual_resampled": inp / "dual.wav",
    }
    cache = OUT / "face-cache"
    cache.mkdir(exist_ok=True)
    proc = ImageProcessor((512, 512), str(RT / "assets/pretrained_models/face_analysis"))
    _, region, emb, full, mask, lips = proc.preprocess(str(clean_png), str(cache), 1.2)
    face = dict(face_region=region, face_emb=torch.tensor(np.asarray(emb), dtype=torch.float32),
                full_mask=full, face_mask=mask, lip_mask=lips)
    del proc
    victim = HalloVictim(config)
    img = load_image(clean_png)
    frames = 4
    with torch.no_grad():
        latent = victim.encode_image(img.reshape(1, 3, 512, 512))
        static_latent = latent.unsqueeze(2).expand(-1, -1, frames, -1, -1)
        cond = victim.prepare_condition(face, frames, False)
        victim.write_reference(latent.repeat(3, 1, 1, 1), cond)

        stages = [
            (850, "down_0_lip"),
            (550, "mid_0_lip"),
            (250, "up_2_lip"),
            (50, "up_3_lip"),
        ]
        rng = torch.Generator(device="cpu").manual_seed(42)
        noises = {t: torch.randn(static_latent.shape, generator=rng, dtype=torch.float32).to(victim.device) for t, _ in stages}
        maps_out = {}
        meta_out = {}
        for wname, wpath in wavs.items():
            feats, _ = victim.audio_features(load_waveform(wpath))
            meta_out[wname] = {}
            for t, target in stages:
                ts = torch.tensor([t], device=victim.device, dtype=torch.long)
                noisy = victim.scheduler.add_noise(static_latent, noises[t], ts)
                chunk_maps = []
                for start in (8, 24, 40, 56):
                    tokens = victim.project_audio(feats[:, start : start + frames])
                    victim.collector.begin([target], spatial_size=128)
                    _ = victim.denoise(noisy, ts, tokens, cond)
                    chunk_maps.append(
                        torch.stack([m["energy"] for m in victim.collector.spatial_maps if m["alias"] == target]).mean(0)
                    )
                    victim.collector.clear()
                stack = torch.stack(chunk_maps).mean(0)
                mean_var = float(stack.mean())
                maps_out[f"{wname}_t{t}_{target}"] = stack.numpy()
                meta_out[wname][f"t{t}_{target}"] = {"mean_spatial_variance": mean_var, "max": float(stack.max())}
        np.savez_compressed(OUT / "attention_maps.npz", **maps_out)
        (OUT / "attention_meta.json").write_text(json.dumps(meta_out, indent=2))


if __name__ == "__main__":
    if not (OUT / "spectra.json").exists():
        extract_spectra()
    extract_attention()
    print("MECH_OK")
