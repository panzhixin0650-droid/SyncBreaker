"""Single/multi-GPU exclusive lease worker with 3-phase subprocess VRAM cleanup."""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from dispatch import BASE, PY_BIN, write_state

ROOT = BASE.parent


def list_candidate_gpus(min_free_mib: int | None = None) -> list[tuple[int, str]]:
    if min_free_mib is None:
        min_free_mib = int(os.environ.get("SYNCBREAKER_MIN_FREE_MIB", "20000"))
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=8,
        )
    except Exception:
        return []
    cards = []
    for row in csv.reader(out.strip().splitlines(), skipinitialspace=True):
        if len(row) >= 3 and int(row[2]) >= min_free_mib:
            cards.append((int(row[0]), row[1]))
    return cards


def run(folder: Path) -> None:
    locks = Path("/tmp/syncbreaker_gpu_leases")
    locks.mkdir(exist_ok=True)
    rt = Path(os.environ.get("SYNCBREAKER_RUNTIME_ROOT", str(ROOT)))
    upstream = Path(os.environ.get("SYNCBREAKER_HALLO_ROOT", str(rt / "vendor/hallo")))
    until = time.monotonic() + 1200

    while time.monotonic() < until:
        for idx, uid in list_candidate_gpus():
            with (locks / f"{uid}.lock").open("a+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=str(idx),
                    REPRO_GPU_POOL=str(idx),
                    OMP_NUM_THREADS="2",
                    OPENBLAS_NUM_THREADS="2",
                    MKL_NUM_THREADS="2",
                )
                for phase in ("optimize", "render", "score"):
                    if phase == "render":
                        paths = [BASE, upstream]
                        cwd = upstream if upstream.exists() else rt
                    else:
                        paths = [BASE, rt, upstream, rt / "vendor/syncnet_python"]
                        cwd = rt
                    phase_env = dict(env, PYTHONPATH=os.pathsep.join(map(str, paths)))
                    if phase == "score":
                        fcntl.flock(lock, fcntl.LOCK_UN)
                        phase_env["CUDA_VISIBLE_DEVICES"] = ""
                    subprocess.run(
                        [PY_BIN, "-u", str(BASE / "inference.py"), phase, str(folder)],
                        env=phase_env,
                        cwd=str(cwd),
                        timeout=2400,
                        check=True,
                    )
                return
        time.sleep(4)
    raise TimeoutError("GPU 排队超时，请确认后端 GPU 实例处于运行状态且可用显存充足后重试。")


if __name__ == "__main__":
    job_folder = Path(sys.argv[1])
    try:
        run(job_folder)
    except Exception as exc:
        st_path = job_folder / "status.json"
        try:
            cur_state = json.loads(st_path.read_text()).get("state") if st_path.exists() else ""
        except Exception:
            cur_state = ""
        if cur_state != "rejected":
            write_state(
                job_folder,
                "failed",
                error=str(exc) if isinstance(exc, TimeoutError) else f"云端生成未完成：{type(exc).__name__}",
            )
        raise
