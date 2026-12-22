"""Check archived optimization records and the exact unmodified media used for reporting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paper", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plan = load(args.paper / "data/final_midpoint_full_audio_plan.json")
    manifest = {row["id"]: row for row in load(args.paper / "data/manifest.json")}
    formal = args.trial / "formal"
    ids = load(formal / "inputs/ids.json")
    assert len(ids) == len(set(ids)) == 100 and set(ids) == set(plan["test_ids"])
    assert not any(manifest[s]["split"] != "test" for s in ids)
    dev_ids = sorted(s for s, row in manifest.items() if row["split"] == "dev")
    assert not set(dev_ids).intersection(ids)
    records = {}
    for s in ids:
        case = args.paper / "outputs/final_midpoint_full_audio" / s
        media = formal / "inputs" / s
        row = manifest[s]
        assert row["fps"] == 25 and row["sample_rate"] == 16000 and row["frames"] == 80
        for method in ("mis", "caf"):
            status = load(case / method / "status.json")
            steps = [json.loads(line)["step"] for line in (case / method / "optimization.jsonl").read_text().splitlines()]
            assert status["complete"] and status["step"] == status["iterations"] == 100
            assert steps == list(range(1, 101)), (s, method, steps)
            assert (case / method / "checkpoint.pt").is_file()
        checks = {}
        for name, source in (("original.png", case / "mis/image.png"), ("original.wav", case / "caf/audio.wav"),
                             ("clean.png", Path(row["image"])), ("clean.wav", Path(row["audio"]))):
            if name.endswith(".wav"):
                rate, a = wavfile.read(source)
                other_rate, b = wavfile.read(media / name)
                assert rate == other_rate == 16000 and a.shape == b.shape == (51200,)
            else:
                a = np.asarray(Image.open(source).convert("RGB"))
                b = np.asarray(Image.open(media / name).convert("RGB"))
                assert a.shape == b.shape == (512, 512, 3)
            assert a.dtype == b.dtype and np.array_equal(a, b), (s, name)
            checks[name] = digest(a.tobytes())
        records[s] = checks
    args.output.write_text(json.dumps({"count": len(records), "dev_ids": dev_ids,
        "joint_uses_saved_mis_pixels_and_caf_wave": True, "extra_image_or_audio_scaling": False,
        "completed_iterations_per_method_and_case": 100,
        "plan_sha256": digest((args.paper / "data/final_midpoint_full_audio_plan.json").read_bytes()),
        "source_config_sha256": digest((args.paper / "configs/final_midpoint_full_audio.json").read_bytes()),
        "decoded_input_sha256": records}, indent=2))


if __name__ == "__main__":
    main()
