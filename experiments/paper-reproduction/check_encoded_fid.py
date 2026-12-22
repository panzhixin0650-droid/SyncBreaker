"""Measure how MP4 decoding changes FID on the same archived CelebA-HQ clips."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch


def decode(path):
    reader = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        assert reader.isOpened() and abs(reader.get(cv2.CAP_PROP_FPS) - 25) < 0.01, path
        frames = []
        while True:
            ok, bgr = reader.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        reader.release()
    rgb = np.stack(frames)
    assert rgb.shape == (80, 512, 512, 3) and rgb.dtype == np.uint8, path
    return rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    runtime = args.trial / "runtime"
    sys.path.insert(0, str(runtime))
    from syncbreaker.metrics import Evaluator
    from syncbreaker.aggregate import fid_from_features
    from pytorch_fid.inception import InceptionV3
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(runtime / ".cache/torch/hub"))
    network = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()
    scorer = SimpleNamespace(device="cpu", inception=network)
    ids = json.loads((args.trial / "formal/inputs/ids.json").read_text())
    ids = [s for s in ids if s.startswith("celeb_")]
    assert len(ids) == len(set(ids)) == 50
    cache = args.trial / "paper-alignment/encoded-features"
    cache.mkdir(exist_ok=True)
    features = {(source, arm): [] for source in ("rgb", "mp4") for arm in ("clean", "joint")}
    with torch.inference_mode():
        for sample in ids:
            for arm in ("clean", "joint"):
                folder = args.archive / sample / "generated" / arm
                for source in ("rgb", "mp4"):
                    dest = cache / f"{sample}-{arm}-{source}.npy"
                    if not dest.exists():
                        frames = (decode(folder / "video.mp4") if source == "mp4" else
                                  np.load(folder / "frames.npy", mmap_mode="r"))
                        assert frames.shape == (80, 512, 512, 3) and frames.dtype == np.uint8
                        values = Evaluator.fid_features(scorer, frames, batch_size=8)
                        tmp = dest.with_suffix(".partial")
                        with tmp.open("wb") as file:
                            np.save(file, values)
                        tmp.replace(dest)
                    values = np.load(dest)
                    assert values.shape == (80, 2048) and np.isfinite(values).all()
                    features[source, arm].append(values)
            print(sample, flush=True)
    pooled = {k: np.concatenate(v) for k, v in features.items()}
    rows = {k: fid_from_features(pooled[k, "clean"], pooled[k, "joint"]) for k in ("rgb", "mp4")}
    result = {"cohort": "CelebA-HQ--LibriSpeech", "archive": str(args.archive),
              "n": len(ids), "frames_per_distribution": 4000, "sample_ids": ids,
              "uncompressed_rgb_fid": rows["rgb"], "decoded_h264_fid": rows["mp4"],
              "difference_decoded_minus_uncompressed": rows["mp4"] - rows["rgb"]}
    (cache.parent / "encoded-fid.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(rows, flush=True)


if __name__ == "__main__":
    main()
