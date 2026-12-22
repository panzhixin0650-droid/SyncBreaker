"""Pooled FID for native Hallo and wrapper outputs on the same completed pairs."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    trial = args.trial.resolve()
    runtime = trial / "runtime"
    sys.path.insert(0, str(runtime))
    from syncbreaker.metrics import Evaluator
    from syncbreaker.aggregate import fid_from_features
    from pytorch_fid.inception import InceptionV3
    torch.set_num_threads(6)
    torch.hub.set_dir(str(runtime / ".cache/torch/hub"))
    model = SimpleNamespace(device="cpu", inception=InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval())
    root = trial / "paper-alignment"
    results = root / "native"
    old = trial / "formal/cpu_fid"
    names = json.loads((trial / "formal/inputs/ids.json").read_text())
    todo = {(s,a) for s in names for a in ("clean","original")}
    groups = {}
    with torch.inference_mode():
        while todo:
            done = set()
            for s,a in sorted(todo):
                folder = results / s / a
                marker = folder / "render.json"
                if not marker.is_file():
                    continue
                status = json.loads(marker.read_text())
                dest = folder / "features.npy"
                if status["status"] == "rendered" and not dest.is_file():
                    frames = np.load(folder / "frames.npy", mmap_mode="r")
                    assert frames.dtype == np.uint8 and frames.shape == (80,512,512,3)
                    features = Evaluator.fid_features(model, frames, batch_size=8)
                    assert features.shape == (80,2048) and np.isfinite(features).all()
                    tmp = dest.with_suffix(".partial")
                    with tmp.open("wb") as handle:
                        np.save(handle, features)
                    tmp.replace(dest)
                done.add((s,a))
            todo -= done
            for prefix in ("celeb_", "hdtf_"):
                if prefix in groups or any(s.startswith(prefix) for s,a in todo):
                    continue
                cohort = [s for s in names if s.startswith(prefix)]
                valid = [s for s in cohort if all((results / s / a / "features.npy").exists() for a in ("clean", "original"))]
                assert len(cohort) == 50 and len(valid) > 1
                def pool(arm, source):
                    paths = [(results/s/arm/"features.npy") if source == "native" else (old/s/(arm+".npy")) for s in valid]
                    values = np.concatenate([np.load(f) for f in paths])
                    assert values.shape == (80 * len(valid), 2048)
                    return values
                nc, np_ = pool("clean","native"), pool("original","native")
                wc, wp = pool("clean","wrapper"), pool("original","wrapper")
                groups[prefix] = {
                    "eligible": len(cohort), "pairs_scored":len(valid), "frames_per_distribution":len(nc),
                    "missing_ids":[s for s in cohort if s not in valid],
                    "native_clean_vs_native_protected":fid_from_features(nc,np_),
                    "wrapper_clean_vs_wrapper_protected_on_identical_ids":fid_from_features(wc,wp),
                    "native_vs_wrapper_clean":fid_from_features(nc,wc),
                    "native_vs_wrapper_protected":fid_from_features(np_,wp),
                    "native_clean_self_fid_after_frame_order_reversal":fid_from_features(nc,nc[::-1])}
                save_json(root/"native-fid.json",groups)
                print(prefix,groups[prefix],flush=True)
            if todo and not done:
                time.sleep(12)


if __name__ == "__main__":
    main()
