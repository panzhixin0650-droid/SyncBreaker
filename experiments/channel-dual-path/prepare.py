"""Pair saved pre-channel dual-path waveforms with fixed protected portraits for batch evaluation.

For standalone single-sample 8 kHz dual-path EOT execution without intermediate archive directories, run:
  PYTHONPATH=".:vendor/hallo:vendor/syncnet_python" python3 -m syncbreaker.cli optimize --channel-set resample_eot
"""
import argparse
import json
import os
from pathlib import Path
import shutil

case = Path(__file__).resolve().parent
repo_root = case.parents[1]


def link(path: Path, source: Path) -> None:
    target = source.resolve(strict=True)
    if path.is_symlink():
        assert path.resolve(strict=True) == target
    else:
        path.symlink_to(target)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive-root", default=os.environ.get("SYNCBREAKER_ARCHIVE_ROOT", str(case / "archives")))
    args = ap.parse_args()
    arch = Path(args.archive_root)
    joint = arch / "joint-channel"
    audio = arch / "audio-channel"
    if not joint.exists() or not audio.exists():
        raise FileNotFoundError(
            f"Batch archive directories not found under {arch}. "
            "For standalone single-sample dual-path optimization, run: "
            "python3 -m syncbreaker.cli optimize --channel-set resample_eot"
        )
    study = case / "paper-alignment"
    study.mkdir(exist_ok=True)
    link(case / "runtime", repo_root)
    link(study / "upstream", repo_root / "vendor/hallo")
    link(study / "native_generate.py", repo_root / "experiments/paper-reproduction/native_generate.py")
    ids = joint / "formal/inputs/ids.json"
    for sid in json.loads(ids.read_text()):
        dst = case / "formal/inputs" / sid
        dst.mkdir(parents=True, exist_ok=True)
        record = json.loads((audio / "formal/inputs" / sid / "dual-channel.json").read_text())
        wave = audio / "optimization" / sid / "dual/audio.wav"
        assert Path(record["source"]).resolve(strict=True) == wave.resolve(strict=True)
        link(dst / "dual_direct.wav", wave)
        link(dst / "dual_direct.png", joint / "formal/inputs" / sid / "joint.png")
    link(case / "formal/inputs/ids.json", ids)
    if (joint / "launch_render.py").exists():
        launcher = (joint / "launch_render.py").read_text()
        old = "for a in ('baseline','dual','single','lowband')"
        assert launcher.count(old) == 1
        (case / "launch_render.py").write_text(launcher.replace(old, "for a in ('dual_direct',)"))
    if (joint / "dispatch_once.py").exists():
        shutil.copyfile(joint / "dispatch_once.py", case / "dispatch_once.py")


if __name__ == "__main__":
    main()
