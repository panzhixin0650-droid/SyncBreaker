"""Run one inference-only shard on a single assigned GPU."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trial", type=Path)
    parser.add_argument("worker", type=int, default=0)
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    root = args.trial.resolve()
    study = root / "paper-alignment"
    worker = study / f"worker{args.worker}"
    worker.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join(map(str, [study / "upstream", root])),
    )
    started = time.time()
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("native_generate.py")), str(worker)],
        env=env,
        check=True,
    )
    print(f"Worker {args.worker} finished rc={proc.returncode} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
