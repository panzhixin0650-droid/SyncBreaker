"""3-phase online inference: Round 5 16/16 audio + clean-audio-guided branch-aligned portrait MIS + Hallo."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageOps
import soundfile as sf
import torch
from dispatch import BASE, write_state

ROOT = BASE.parent
RT = Path(os.environ.get("SYNCBREAKER_RUNTIME_ROOT", str(ROOT)))
MODELS = RT / "assets/pretrained_models"
FACTORS = {"light": 0.5, "balanced": 0.75, "full": 1.0}
LABELS = {"clean": "未保护", "light": "轻度", "balanced": "均衡", "full": "完整", "caf": "仅语音保护"}


def reject(folder: Path, message: str) -> None:
    write_state(folder, "rejected", problems=[message])
    raise ValueError(message)


def _decode_inputs(folder: Path, output: Path):
    try:
        with Image.open(folder / "image") as img:
            if max(img.size) > 8192:
                reject(folder, "图片最长边须在 8192 像素以内。")
            base = ImageOps.exif_transpose(img).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        audio_src, rate = folder / "audio.wav", 0
        try:
            with sf.SoundFile(audio_src) as r:
                if r.samplerate == 16000 and len(r) >= 51200:
                    wave, rate = r.read(51200, dtype="float32", always_2d=True).mean(axis=1), 16000
        except (OSError, RuntimeError):
            rate = 0
        if rate != 16000:
            conv = folder / "converted_16k.wav"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(audio_src),
                 "-ac", "1", "-ar", "16000", "-t", "3.25", "-c:a", "pcm_f32le", str(conv)],
                check=True,
            )
            with sf.SoundFile(conv) as r:
                rate = r.samplerate
                wave = r.read(51200, dtype="float32", always_2d=True).mean(axis=1)
    except (OSError, RuntimeError, subprocess.SubprocessError):
        reject(folder, "无法解码图片或音频文件（支持 WAV、MP3、M4A、FLAC）。")
    if rate != 16000 or len(wave) != 51200 or not np.isfinite(wave).all() or abs(wave).max() < 0.01:
        reject(folder, "请选择至少 3.2 秒、含清晰人声的语音文件。")
    tmp_img = output / "clean.tmp.png"
    base.save(tmp_img)
    tmp_img.replace(output / "clean.png")
    sf.write(folder / "original.wav", wave, rate, subtype="FLOAT")
    tmp_wav = output / "clean.tmp.wav"
    sf.write(tmp_wav, wave, rate, subtype="PCM_16")
    tmp_wav.replace(output / "clean.wav")
    return base, wave, rate


def optimize(folder: Path, output: Path, arms: list) -> None:
    from hallo.datasets.image_processor import ImageProcessor
    from syncbreaker.audio_guard import Guard
    from syncbreaker.balance_guard import protect_blend, recipe
    from syncbreaker.io import load_image, load_waveform, save_image
    from syncbreaker.mis_aligned import run_mis_aligned
    from syncbreaker.single_sample import load_merged_config
    from syncbreaker.victim import HalloVictim
    from syncbreaker.wave_front import VocalReplica

    write_state(folder, "running", stage="校验人像与语音")
    base, wave, rate = _decode_inputs(folder, output)
    cache = folder / "face-cache"
    cache.mkdir(exist_ok=True)
    proc = ImageProcessor((512, 512), str(MODELS / "face_analysis"))
    try:
        _, region, emb, full, mask, lips = proc.preprocess(str(output / "clean.png"), str(cache), 1.2)
        if emb is None or not np.isfinite(emb).all():
            raise ValueError("no face")
    except Exception:
        reject(folder, "未能定位人脸，请换一张清晰、正面的人像。")
    del proc
    face = dict(face_region=region, face_emb=torch.tensor(np.asarray(emb), dtype=torch.float32),
                full_mask=full, face_mask=mask, lip_mask=lips)

    write_state(folder, "running", stage="正在优化语音")
    caf_dir = folder / "optimization/caf"
    caf_dir.mkdir(parents=True, exist_ok=True)
    g, sep = Guard(str(MODELS), device="cuda"), VocalReplica(str(MODELS), device="cuda")
    cfg, route = recipe("half31")
    adv_w, _ = protect_blend(g, wave, cfg, route, sep, callback=lambda i, _: (caf_dir / "step.txt").write_text(str(i + 1)))
    (caf_dir / "step.txt").write_text("100")
    protected = adv_w[0].detach().cpu().numpy().astype(np.float32)
    sf.write(caf_dir / "audio.wav", protected, rate, subtype="FLOAT")
    tmp_w = output / "protected.tmp.wav"
    sf.write(tmp_w, protected, rate, subtype="PCM_16")
    tmp_w.replace(output / "protected.wav")
    del g, sep, adv_w
    gc.collect(); torch.cuda.empty_cache()

    if arms != ["caf"]:
        write_state(folder, "running", stage="正在优化人像")
        mis_dir = folder / "optimization/mis"
        mis_dir.mkdir(parents=True, exist_ok=True)
        (mis_dir / "step.txt").write_text("1")
        vcfg = load_merged_config(RT / "configs/round5_16of16.json")
        acfg = vcfg["image_optimizer"]
        victim = HalloVictim(vcfg)
        with torch.no_grad():
            afeats, _ = victim.audio_features(load_waveform(str(folder / "original.wav")))
        _orig_enc, _enc_n = victim.encode_image, [0]

        def _track_enc(x):
            _enc_n[0] += 1
            if _enc_n[0] > 1:
                (mis_dir / "step.txt").write_text(str(min(100, _enc_n[0] - 1)))
            return _orig_enc(x)

        victim.encode_image = _track_enc
        adv_img, _ = run_mis_aligned(victim, load_image(str(output / "clean.png")), afeats, face, acfg, int(vcfg["seed"]))
        (mis_dir / "step.txt").write_text("100")
        save_image(mis_dir / "image.png", adv_img)
        clean = np.array(base, dtype=np.float32)
        with Image.open(mis_dir / "image.png") as im:
            delta = np.asarray(im.convert("RGB"), dtype=np.float32) - clean
        for arm in arms:
            pix = np.rint(clean + FACTORS[arm] * delta).clip(0, 255).astype(np.uint8)
            tmp_i = output / (arm + ".tmp.png")
            Image.fromarray(pix).save(tmp_i)
            tmp_i.replace(output / (arm + ".png"))


def render(folder: Path, output: Path, arms: list) -> None:
    from omegaconf import OmegaConf
    from scripts import inference

    hub_dir = RT / "public_cache/torch/hub"
    if not hub_dir.is_dir():
        hub_dir = RT / ".cache/torch/hub"
    torch.hub.set_dir(str(hub_dir))
    for arm in ["clean", *arms]:
        write_state(folder, "running", stage="生成视频 · " + LABELS[arm])
        image = output / ("clean.png" if arm in ("clean", "caf") else arm + ".png")
        audio = folder / ("original.wav" if arm == "clean" else "optimization/caf/audio.wav")
        conf_obj = OmegaConf.load("configs/inference/default.yaml")
        conf_obj.save_path = str(folder / ("cache-" + arm))
        conf = folder / (arm + ".yaml")
        OmegaConf.save(conf_obj, conf)

        def save(tensor, dest, *_a, **_kw):
            assert tensor.shape == (3, 80, 512, 512) and torch.isfinite(tensor).all()
            np.save(dest, tensor.mul(255).round().clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy())

        inference.tensor_to_video = save
        with torch.inference_mode():
            inference.inference_process(argparse.Namespace(
                config=str(conf), source_image=str(image), driving_audio=str(audio), output=str(folder / (arm + ".npy")),
            ))
        frames = np.load(folder / (arm + ".npy"), mmap_mode="r")
        tmp_p = output / (arm + "-poster.tmp.jpg")
        Image.fromarray(frames[0]).save(tmp_p, quality=92)
        tmp_p.replace(output / (arm + "-poster.jpg"))
        tmp_v = output / (arm + ".tmp.mp4")
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "512x512", "-r", "25", "-i", "pipe:0",
            "-i", str(audio), "-c:v", "libx264", "-threads", "2", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(tmp_v),
        ], input=frames.tobytes(), check=True)
        tmp_v.replace(output / (arm + ".mp4"))


if __name__ == "__main__":
    from score_utils import score
    phase, folder = sys.argv[1], Path(sys.argv[2])
    sel = json.loads((folder / "selection.json").read_text())
    arms = ["caf"] if sel["mode"] == "caf" else (["light", "balanced", "full"] if sel["level"] == "compare" else [sel["level"]])
    output = folder / "exports"
    output.mkdir(exist_ok=True)
    {"optimize": optimize, "render": render, "score": score}[phase](folder, output, arms)
