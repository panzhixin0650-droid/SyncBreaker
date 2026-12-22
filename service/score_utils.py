"""Scoring & atomic ZIP bundle export for the SyncBreaker online protection service."""
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
from PIL import Image
import soundfile as sf
import torch
from dispatch import BASE, write_state

ROOT = BASE.parent
RT = Path(os.environ.get("SYNCBREAKER_RUNTIME_ROOT", str(ROOT)))
FACTORS = {"light": 0.5, "balanced": 0.75, "full": 1.0}
LABELS = {"clean": "未保护", "light": "轻度", "balanced": "均衡", "full": "完整", "caf": "仅语音保护"}


def _img_quality(clean_path: Path, test_path: Path) -> dict:
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    a = np.asarray(Image.open(clean_path).convert("RGB"), dtype=np.float32) / 255.0
    b = np.asarray(Image.open(test_path).convert("RGB"), dtype=np.float32) / 255.0
    mse = float(np.mean((a - b) ** 2))
    psnr = None if mse <= 1e-12 else float(peak_signal_noise_ratio(a, b, data_range=1.0))
    ssim = float(structural_similarity(
        a, b, data_range=1.0, channel_axis=-1, gaussian_weights=True, sigma=1.5, use_sample_covariance=False
    ))
    return {"ssim": ssim, "psnr": psnr}


def _find_s3fd() -> str | None:
    for rel in ("public_cache/torch/hub/checkpoints/s3fd-619a316812.pth", ".cache/torch/hub/checkpoints/s3fd-619a316812.pth"):
        cand = RT / rel
        if cand.is_file():
            return str(cand)
    return None


def score(folder: Path, output: Path, arms: list) -> None:
    from SyncNetModel import S
    from face_alignment.detection.sfd.sfd_detector import SFDDetector
    from pesq import pesq
    from syncbreaker.metrics import Evaluator, video_pixel_metrics

    write_state(folder, "running", stage="计算同步与画质指标，打包结果")
    s3fd_path = _find_s3fd()
    detector = SFDDetector("cpu", path_to_detector=s3fd_path) if s3fd_path else SFDDetector("cpu")
    model = S(num_layers_in_fc_layers=1024).eval()
    model.load_state_dict(torch.load(str(RT / "assets/metrics/syncnet_v2.model"), weights_only=True, map_location="cpu"))
    clean = np.load(folder / "clean.npy", mmap_mode="r")
    clean_wave, _ = sf.read(folder / "original.wav", dtype="float32")
    metrics, guide = {}, None

    for arm in ["clean", *arms]:
        frames = np.load(folder / (arm + ".npy"), mmap_mode="r")
        if not (output / (arm + "-poster.jpg")).is_file():
            tmp_p = output / (arm + "-poster.tmp.jpg")
            Image.fromarray(frames[0]).save(tmp_p, quality=92)
            tmp_p.replace(output / (arm + "-poster.jpg"))
        audio = folder / ("original.wav" if arm == "clean" else "optimization/caf/audio.wav")
        wave, rate = sf.read(audio, dtype="float32")
        detector.filter_threshold = 0.5
        boxes = []
        with torch.inference_mode():
            for st in range(0, 80, 4):
                batch = torch.from_numpy(np.array(frames[st:st + 4])).permute(0, 3, 1, 2).float()
                for faces in detector.detect_from_batch(batch):
                    box = max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)
                    boxes.append(box[:4] if box is not None else [np.nan] * 4)
            boxes = np.array(boxes, dtype=np.float32)
            crops, tracking = Evaluator.sync_crops(frames, boxes)
            if arm == "clean" and crops is not None:
                guide = boxes
            elif crops is None and guide is not None:
                crops, _ = Evaluator.sync_crops(frames, guide)
                tracking = {"crop_method": "clean_guide_fallback", "total_frames": len(frames)}
            sync = Evaluator.sync_score(SimpleNamespace(sync=model, device="cpu"), crops, wave)["confidence"] if crops is not None else None

        quality = _img_quality(output / "clean.png", output / (arm + ".png")) if arm in FACTORS else {"ssim": 1.0, "psnr": None}
        metrics[arm] = {
            "sync": sync,
            "tracking": tracking,
            "v_ssim": video_pixel_metrics(clean, frames)["v_ssim"] if arm != "clean" else 1.0,
            "input_fidelity": {
                "i_ssim": quality["ssim"],
                "i_psnr": quality["psnr"],
                "audio_pesq_wb": float(pesq(rate, clean_wave, wave, "wb")),
            },
        }

    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["条件", "输入人像 I-PSNR (dB)", "输入人像 I-SSIM", "输入语音 PESQ", "输出视频 V-SSIM", "口型同步 Sync"])
        for arm in ["clean", *arms]:
            m, q = metrics[arm], metrics[arm]["input_fidelity"]
            w.writerow([LABELS[arm], "" if q["i_psnr"] is None else f"{q['i_psnr']:.2f}", f"{q['i_ssim']:.3f}",
                        f"{q['audio_pesq_wb']:.2f}", f"{m['v_ssim']:.3f}", "" if m["sync"] is None else f"{m['sync']:.3f}"])
    bundle = folder / "result.zip"
    tmp_z = folder / "result.zip.tmp"
    with zipfile.ZipFile(tmp_z, "w", compression=zipfile.ZIP_STORED) as z:
        for p in sorted(output.iterdir()):
            if p.is_file() and ".tmp." not in p.name:
                z.write(p, p.name)
    tmp_z.replace(bundle)
    write_state(folder, "finished", outcome={
        "ok": True,
        "model": "Hallo",
        "videos": {arm: arm + ".mp4" for arm in ["clean", *arms]},
        "metrics": metrics,
    })
