"""Recover missing SyncNet scores on the original native renders, with paired face tracking."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.io import wavfile
import torch


def detect(detector, frames):
    candidates = []
    for start in range(0, len(frames), 4):
        batch = torch.from_numpy(np.array(frames[start : start + 4])).permute(0, 3, 1, 2).float()
        candidates.extend(detector.detect_from_batch(batch))
    return candidates


def fill_track(boxes):
    good = np.isfinite(boxes).all(axis=1)
    frames = np.arange(len(boxes))
    return np.column_stack(
        [np.interp(frames, frames[good], axis[good]) for axis in boxes.T]
    ).astype(np.float32)


def overlap(a, b):
    area = lambda wh: np.maximum(0, wh).prod()
    inter = area(np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2]))
    return inter / max(1.0, area(a[2:4] - a[:2]) + area(b[2:4] - b[:2]) - inter)


def recover_track(detector, protected, clean_boxes):
    guide = fill_track(np.array(clean_boxes))
    detector.filter_threshold = 0.20
    boxes = np.full((len(protected), 4), np.nan, dtype=np.float32)
    for i, choices in enumerate(detect(detector, protected)):
        matches = [box for box in choices if overlap(box, guide[i]) >= 0.35]
        if matches:
            boxes[i] = max(matches, key=lambda b: b[4])[:4]
    found = np.isfinite(boxes).all(axis=1)
    if found.sum() >= 25:
        track = fill_track(boxes)
        method = "protected_interpolated"
    else:
        track = np.where(found[:, None], boxes, guide)
        method = "paired_clean_boxes_for_gaps"
    return track, method, int(found.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    root = args.trial.resolve()
    runtime = root / "runtime"
    study = root / "paper-alignment"
    sys.path[:0] = [str(runtime), str(runtime / "vendor/syncnet_python")]
    from SyncNetModel import S
    from face_alignment.detection.sfd.sfd_detector import SFDDetector
    from syncbreaker.metrics import Evaluator

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    detector = SFDDetector(
        "cpu", path_to_detector=str(runtime / ".cache/torch/hub/checkpoints/s3fd-619a316812.pth")
    )
    model = S(num_layers_in_fc_layers=1024).eval()
    model.load_state_dict(
        torch.load(
            runtime / "assets/metrics/syncnet_v2.model", weights_only=True, map_location="cpu"
        )
    )
    scorer = SimpleNamespace(sync=model, device="cpu")
    original = json.loads((study / "native-video-scores.json").read_text())
    out = {}
    with torch.inference_mode():
        for sample, row in original.items():
            if row["original"]["sync"].get("confidence") is not None:
                continue
            folder = study / "native" / sample
            clean, protected = (
                np.load(folder / arm / "frames.npy", mmap_mode="r") for arm in ("clean", "original")
            )
            detector.filter_threshold = 0.5
            track = [
                (
                    max(choices, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))[:4]
                    if len(choices)
                    else [np.nan] * 4
                )
                for choices in detect(detector, clean)
            ]
            assert np.isfinite(track).all(axis=1).mean() >= 0.75
            track, method, detected = recover_track(detector, protected, track)
            crops, _ = Evaluator.sync_crops(protected, track)
            rate, wave = wavfile.read(root / "formal/inputs" / sample / "original.wav")
            assert rate == 16000 and len(wave) == 51200 and len(crops) == 80
            score = Evaluator.sync_score(scorer, crops, wave)
            out[sample] = dict(
                score,
                crop_method=method,
                protected_detected_frames=detected,
                total_frames=len(crops),
            )
            print(sample, out[sample], flush=True)
    dest = study / "recovered-sync.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)


if __name__ == "__main__":
    main()
