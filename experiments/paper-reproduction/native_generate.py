"""Render frozen portraits and audio with Hallo's public inference entry point."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
from omegaconf import OmegaConf


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("trial", type=Path)
    cli.add_argument("worker", type=int)
    cli.add_argument("workers", type=int)
    args = cli.parse_args()
    trial = args.trial.resolve()
    study = trial / "paper-alignment"
    upstream = study / "upstream"
    os.chdir(upstream)
    sys.path.insert(0, str(upstream))
    from scripts import inference

    inputs = trial / "formal/inputs"
    ids = json.loads((inputs / "ids.json").read_text())
    assert len(ids) == len(set(ids)) == 100
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.hub.set_dir(str(trial / "runtime/.cache/torch/hub"))
    # Keep both conditions and both cohorts in their existing manifest order.
    for sample in ids[args.worker::args.workers]:
        for arm in ("clean", "original"):
            dest = study / "native" / sample / arm
            dest.mkdir(parents=True, exist_ok=True)
            receipt = dest / "render.json"
            if receipt.is_file():
                continue
            config = OmegaConf.load(upstream / "configs/inference/default.yaml")
            config.save_path = str(dest / "cache")
            config_file = dest / "config.yaml"
            OmegaConf.save(config, config_file)
            image, wave = (inputs / sample / (arm + ext) for ext in (".png", ".wav"))
            png_hash = hashlib.sha256(image.read_bytes()).hexdigest()
            wav_hash = hashlib.sha256(wave.read_bytes()).hexdigest()
            render = argparse.Namespace(config=str(config_file), source_image=str(image), driving_audio=str(wave),
                                        output=str(dest / "frames.npy"))
            # Intercept only the final writer so FID can be computed before H.264.
            def raw_writer(tensor, output, audio, *unused, **kwargs):
                assert audio == str(wave) and tensor.shape == (3, 80, 512, 512)
                assert torch.isfinite(tensor).all(), "Nonfinite RGB from upstream renderer"
                frames = tensor.mul(255).round().clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy()
                assert frames.max() > frames.min()
                temp = dest / "frames.partial"
                with temp.open("wb") as handle:
                    np.save(handle, frames)
                temp.replace(output)
            inference.tensor_to_video = raw_writer
            start = time.monotonic()
            record = {"sample": sample, "condition": arm, "image_sha256": png_hash, "audio_sha256": wav_hash,
                      "upstream_commit": "8fd7c572a3d43c2a9c1a5473219ce4fc1b6e3ed2"}
            try:
                with torch.inference_mode():
                    inference.inference_process(render)
                assert (dest / "frames.npy").is_file()
                record["status"] = "rendered"
            except Exception as error:
                trace = traceback.format_exc()
                (dest / "error.log").write_text(trace)
                # Explicitly account for upstream's undefined landmarks on faces it misses.
                if "get_landmark" not in trace and "compute_face_landmarks" not in trace:
                    raise
                record.update(status="face_failure", error=type(error).__name__, detail=str(error))
            record["seconds"] = time.monotonic() - start
            save_json(receipt, record)
            print("CASE", sample, arm, record["status"], round(record["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
