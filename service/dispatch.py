"""Portable job dispatcher with real-time HUD progress enrichment for SyncBreaker online service."""
import errno
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

BASE = Path(__file__).resolve().parent
JOBS_DIR = Path(os.environ.get("SYNCBREAKER_JOBS_DIR", str(BASE.parent / "runtime_jobs")))
PY_BIN = os.environ.get("SYNCBREAKER_PYTHON", sys.executable)
READY_FILES = {
    "clean.png", "clean.wav", "protected.wav",
    "light.png", "balanced.png", "full.png",
    "clean.mp4", "caf.mp4", "light.mp4", "balanced.mp4", "full.mp4",
    "clean-poster.jpg", "caf-poster.jpg", "light-poster.jpg", "balanced-poster.jpg", "full-poster.jpg",
}


def write_state(folder: Path, state: str, **extra) -> dict:
    data = dict(id=folder.name, state=state, **extra)
    tmp = folder / f"status-{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(folder / "status.json")
    return data


def read_state(folder: Path) -> str:
    for attempt in range(6):
        try:
            return (folder / "status.json").read_text()
        except OSError as error:
            if error.errno != errno.ESTALE or attempt == 5:
                raise
            list(folder.iterdir())
            time.sleep(0.25 * (attempt + 1))
    raise RuntimeError("Unable to read job status.json")


def _ready_files(folder: Path) -> list[str]:
    exp = folder / "exports"
    return sorted(n for n in READY_FILES if (exp / n).is_file()) if exp.is_dir() else []


def _read_step(path: Path) -> int:
    try:
        return min(100, max(0, int(path.read_text().strip())))
    except Exception:
        return 0


def _started_at(folder: Path) -> float:
    for p in (folder / "created_at.txt",):
        try:
            return float(p.read_text().strip())
        except Exception:
            pass
    try:
        return (folder / "selection.json").stat().st_mtime
    except OSError:
        return folder.stat().st_ctime


def _parse_render_tail(folder: Path, done_vids: int) -> tuple[int, int, int]:
    try:
        log = folder / "worker.log"
        size = log.stat().st_size
        with log.open("rb") as f:
            f.seek(max(0, size - 65536))
            tail = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return 0, 5, 0
    marker = "Starting separation process"
    if tail.count(marker) <= done_vids:
        return 0, 5, 0
    seg = tail.rsplit(marker, 1)[-1]
    clips = re.findall(r"\[(\d+)/(\d+)\]", seg)
    steps = re.findall(r"(\d+)/40\s+\[", seg)
    if not clips:
        return 0, 5, 0
    return int(clips[-1][0]), max(1, int(clips[-1][1])), (int(steps[-1]) if steps else 0)


def _elapsed_monotonic(folder: Path) -> int:
    raw = max(0, int(time.time() - _started_at(folder)))
    hi_file = folder / "max_elapsed.txt"
    prev = 0
    try:
        prev = int(hi_file.read_text().strip())
    except Exception:
        prev = 0
    val = max(raw, prev)
    if val > prev:
        try:
            tmp = folder / f"max_elapsed-{os.getpid()}.tmp"
            tmp.write_text(str(val))
            tmp.replace(hi_file)
        except OSError:
            pass
    return val


def enrich_progress(folder: Path, raw: str) -> str:
    data = json.loads(raw)
    if data.get("state") != "running":
        if data.get("state") == "finished":
            data["progress"] = 100.0
            data["ready_files"] = _ready_files(folder)
        return json.dumps(data, ensure_ascii=False)
    sel = json.loads((folder / "selection.json").read_text()) if (folder / "selection.json").is_file() else {}
    mode, level = sel.get("mode", "joint"), sel.get("level", "balanced")
    total_vids = 4 if (mode == "joint" and level == "compare") else 2
    elapsed_s = _elapsed_monotonic(folder)
    caf_step = _read_step(folder / "optimization/caf/step.txt")
    mis_step = _read_step(folder / "optimization/mis/step.txt")
    done_vids = len(list(folder.glob("*.npy")))
    stage = data.get("stage", "")
    if mode == "caf":
        w_prep, w_caf, w_mis, w_render, w_score, est_total = 4.0, 14.0, 0.0, 74.0, 8.0, 320
        pdefs = [("prep", "素材校验"), ("caf", "语音优化"), ("render", "Hallo 渲染"), ("score", "指标评测")]
    else:
        w_prep, w_caf, w_mis, w_render, w_score = 2.0, 5.0, 68.0, 21.0, 4.0
        est_total = 1550 if total_vids == 2 else 1850
        pdefs = [("prep", "素材校验"), ("caf", "语音优化"), ("mis", "人像 MIS"), ("render", "Hallo 渲染"), ("score", "指标评测")]
    active_id, step_cur, step_tot = "prep", None, None
    if stage in ("等待 GPU", "校验人像与语音"):
        pct, sub = (2.0, "正在 GPU 节点排队启动…") if stage == "等待 GPU" else (3.5, "人脸对齐与 16 kHz 语音校验中…")
    elif stage == "正在优化语音":
        active_id, step_cur, step_tot = "caf", caf_step, 100
        pct = w_prep + w_caf * (caf_step / 100.0)
        sub = f"第五轮 31 dB 语音优化（穿透 Kim_Vocal_2）· 第 {caf_step}/100 步" if caf_step else "加载 Wav2Vec 与可微人声分离器…"
    elif stage == "正在优化人像":
        active_id, step_cur, step_tot = "mis", mis_step, 100
        pct = w_prep + w_caf + w_mis * (mis_step / 100.0)
        sub = f"分支对齐 + Polyak 人像优化 · 第 {mis_step}/100 步" if mis_step else "加载 Hallo 3D U-Net…"
    elif stage.startswith("生成视频"):
        active_id = "render"
        c_i, c_n, ddim = _parse_render_tail(folder, done_vids)
        frac = 0.03 if c_i == 0 else min(0.97, ((c_i - 1) + ddim / 40.0) / c_n)
        pct = w_prep + w_caf + w_mis + w_render * (min(total_vids - 0.02, done_vids + frac) / total_vids)
        v_no = min(done_vids + 1, total_vids)
        sub = f"{stage}（第 {v_no}/{total_vids} 段 · 片段 {c_i}/{c_n} · 扩散步 {ddim}/40）" if c_i else f"{stage}（第 {v_no}/{total_vids} 段 · 语音分离与特征提取中…）"
    elif stage.startswith("计算同步"):
        active_id = "score"
        pct, sub = w_prep + w_caf + w_mis + w_render + w_score * 0.5, "运行 SyncNet 唇音评分与结果打包…"
    else:
        pct, sub = 5.0, stage or "GPU 节点计算中…"
    pct = round(max(1.0, min(99.0, pct)), 1)
    eta_s = max(5, int(est_total * (100.0 - pct) / 100.0))
    if pct >= 12.0 and elapsed_s >= 25:
        eta_s = max(5, int(0.6 * (elapsed_s * (100.0 - pct) / pct) + 0.4 * eta_s))
    seen, phases = False, []
    for k, lbl in pdefs:
        st = "active" if k == active_id else ("pending" if seen else "done")
        if k == active_id:
            seen = True
        phases.append({"id": k, "label": lbl, "state": st})
    data.update(progress=pct, substage=sub, step=step_cur, total_steps=step_tot, elapsed_s=elapsed_s,
                eta_s=eta_s, phases=phases, mode=mode, level=level, ready_files=_ready_files(folder))
    return json.dumps(data, ensure_ascii=False)


def main() -> None:
    op, key, *extra = sys.argv[1:]
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("invalid job id")
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    folder = JOBS_DIR / key
    if op == "submit":
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        (folder / "created_at.txt").write_text(f"{time.time():.3f}")
        with (folder / "request.zip").open("wb") as f:
            while blk := sys.stdin.buffer.read(1048576):
                f.write(blk)
        with zipfile.ZipFile(folder / "request.zip") as z:
            for name in ("image", "audio.wav", "selection.json"):
                (folder / name).write_bytes(z.read(name))
        job = write_state(folder, "running", stage="等待 GPU")
        try:
            with (folder / "worker.log").open("ab") as log:
                subprocess.Popen([PY_BIN, "-u", str(BASE / "worker.py"), str(folder)],
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception as exc:
            write_state(folder, "failed", error=f"云端任务启动失败：{type(exc).__name__}")
            raise
        print(enrich_progress(folder, json.dumps(job, ensure_ascii=False)))
    elif op == "status":
        print(enrich_progress(folder, read_state(folder)))
    elif op == "bundle":
        with (folder / "result.zip").open("rb") as f:
            shutil.copyfileobj(f, sys.stdout.buffer)
    elif op == "file":
        name = extra[0] if extra else ""
        if name not in READY_FILES:
            raise ValueError("invalid file")
        target = folder / "exports" / name
        if not target.is_file():
            sys.exit(2)
        with target.open("rb") as f:
            shutil.copyfileobj(f, sys.stdout.buffer)
    else:
        raise ValueError(op)


if __name__ == "__main__":
    main()
