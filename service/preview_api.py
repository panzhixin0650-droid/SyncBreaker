"""Bridge the local preview to the upload worker and cache completed exports by job ID."""

from email import policy
from email.parser import BytesParser
from io import BytesIO
import json
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import parse_qs, urlsplit
import uuid
import zipfile

import sys

BASE = Path(__file__).resolve().parent
STORE = Path(os.environ.get("SYNCBREAKER_UPLOAD_STORE", str(BASE.parent / "runtime_jobs_cache")))
REMOTE_HOST = os.environ.get("SYNCBREAKER_BACKEND_SSH", "").strip()
REMOTE_PYTHON = os.environ.get("SYNCBREAKER_BACKEND_PYTHON", "python3").strip() or "python3"
REMOTE_DISPATCH = os.environ.get("SYNCBREAKER_BACKEND_DISPATCH", "service/dispatch.py").strip()
DISPATCH_CMD = (
    ["/usr/bin/ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", REMOTE_HOST, REMOTE_PYTHON, REMOTE_DISPATCH]
    if REMOTE_HOST
    else [sys.executable, str(BASE / "dispatch.py")]
)
LIMIT = 40 * 1024**2
FILES = {
    "clean.png",
    "light.png",
    "balanced.png",
    "full.png",
    "clean.wav",
    "protected.wav",
    "metrics.json",
    "metrics.csv",
    "clean.mp4",
    "caf.mp4",
    "light.mp4",
    "balanced.mp4",
    "full.mp4",
}
FILES.update(arm + "-poster.jpg" for arm in ("clean", "light", "balanced", "full", "caf"))
NAMES = {
    "prepared_image": "clean.png",
    "clean_audio_used": "clean.wav",
    "protected_audio": "protected.wav",
}


def rpc(operation, key, *extra, **kwargs):
    return subprocess.run(
        [*DISPATCH_CMD, operation, key, *extra], check=True, timeout=150, stderr=subprocess.PIPE, **kwargs
    )


def get_partial(folder, name):
    cache_dir = folder / "partial"
    cache_dir.mkdir(exist_ok=True)
    cached = cache_dir / name
    if cached.is_file() and cached.stat().st_size > 0:
        return cached
    with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("wb") as stream:
            rpc("file", folder.name, name, stdout=stream)
        if temp.stat().st_size <= 0:
            return None
        temp.replace(cached)
        return cached
    except subprocess.CalledProcessError:
        return None
    finally:
        temp.unlink(missing_ok=True)


def json_reply(handler, code, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(data)


def submit(handler):
    size = int(handler.headers.get("Content-Length", 0))
    if not 0 < size < 2 * LIMIT + 65536:
        return json_reply(handler, 413, {"error": "请选择两个不超过 40 MB 的文件。"})
    content_type = handler.headers.get("Content-Type", "")
    if not content_type.startswith("multipart/form-data;"):
        raise ValueError("需要图片和 WAV 文件。")
    raw = handler.rfile.read(size)
    msg = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + raw
    )
    fields = {
        p.get_param("name", header="content-disposition"): p.get_payload(decode=True)
        for p in msg.iter_parts()
    }
    image = fields.get("image", b"")
    audio = fields.get("audio", b"")
    mode = fields.get("mode", b"joint").decode()
    level = fields.get("level", b"balanced").decode()
    if mode not in ("joint", "caf") or level not in ("light", "balanced", "full", "compare"):
        raise ValueError("请选择有效的保护模式与档位。")
    if not 0 < len(image) <= LIMIT or not 0 < len(audio) <= LIMIT:
        raise ValueError("请上传有效的图片和音频文件。")
    key = uuid.uuid4().hex
    folder = STORE / key
    folder.mkdir(parents=True, mode=0o700)
    data = BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("image", image)
        z.writestr("audio.wav", audio)
        z.writestr("selection.json", json.dumps(dict(mode=mode, level=level)))
    # On a lost acknowledgement, check this same id instead of submitting a second job.
    try:
        result = rpc("submit", key, input=data.getvalue(), stdout=subprocess.PIPE)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        result = rpc("status", key, stdout=subprocess.PIPE)
    payload = json.loads(result.stdout)
    if payload.get("state") == "failed":
        return json_reply(handler, 502, {"error": payload.get("error") or "云端任务启动失败。"})
    json_reply(handler, 202, payload)


def get_bundle(folder):
    bundle = folder / "result.zip"
    if bundle.exists():
        return bundle
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("wb") as stream:
            rpc("bundle", folder.name, stdout=stream)
        with zipfile.ZipFile(temp) as z:
            if not set(z.namelist()) <= FILES or "metrics.json" not in z.namelist() or z.testzip():
                raise ValueError("结果包不完整。")
        temp.replace(bundle)
    finally:
        temp.unlink(missing_ok=True)
    return bundle


def handle(handler):
    url = urlsplit(handler.path)
    action = url.path.removeprefix("/inference/")
    host = handler.headers.get("Host", "").strip()
    allow_remote = os.environ.get("SYNCBREAKER_ALLOW_REMOTE", "").strip().lower() in ("1", "true", "yes")
    port = getattr(getattr(handler, "server", None), "server_port", 8024)
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
    if not host or (not allow_remote and host not in allowed_hosts):
        return json_reply(handler, 403, {"error": "本机预览仅接受本机来源（云端反向代理请使用 --allow-remote 启动）。"})
    try:
        if action == "submit" and handler.command == "POST":
            origin = handler.headers.get("Origin")
            allowed_origins = {f"http://{host}", f"https://{host}"} if allow_remote else {f"http://{host}"}
            if origin and origin not in allowed_origins:
                return json_reply(handler, 403, {"error": "提交来源无效。"})
            return submit(handler)
        if action not in ("status", "artifact", "downloads") or handler.command not in (
            "GET",
            "HEAD",
        ):
            return json_reply(handler, 404, {"error": "未知接口。"})
        q = parse_qs(url.query)
        key = q.get("job", [""])[0]
        if not re.fullmatch("[a-f0-9]{32}", key) or not (STORE / key).is_dir():
            return json_reply(handler, 404, {"error": "找不到该任务。"})
        folder = STORE / key
        if action == "status":
            cached = folder / "finished.json"
            if cached.is_file():
                data = json.loads(cached.read_bytes())
            else:
                data = json.loads(rpc("status", key, stdout=subprocess.PIPE).stdout)
                if data["state"] == "finished":
                    get_bundle(folder)
                    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
                        f.write(json.dumps(data).encode())
                    os.replace(f.name, cached)
            return json_reply(handler, 200, data)
        if not (folder / "finished.json").is_file():
            if action != "artifact":
                return json_reply(handler, 409, {"error": "结果尚未生成。"})
            requested = q.get("name", [""])[0]
            name = NAMES.get(requested, requested)
            if name not in FILES and name + ".mp4" in FILES:
                name += ".mp4"
            if name not in FILES:
                return json_reply(handler, 404, {"error": "找不到该文件。"})
            path = get_partial(folder, name)
            if path is None:
                return json_reply(handler, 404, {"error": "该阶段文件尚未生成。"})
            with path.open("rb") as stream:
                _send_stream(handler, stream, path.stat().st_size, name, q.get("download") == ["1"])
            return
        bundle = get_bundle(folder)
        with zipfile.ZipFile(bundle) as z:
            names = z.namelist()
            if action == "downloads":
                return json_reply(
                    handler, 200, {"files": [{"name": n, "filename": n} for n in names]}
                )
            requested = q.get("name", [""])[0]
            name = NAMES.get(requested, requested)
            if name not in names and name + ".mp4" in names:
                name += ".mp4"
            if name == "bundle":
                path = folder / "result.zip"
                stream = path.open("rb")
                filename = "syncbreaker-" + key[:8] + ".zip"
                length = path.stat().st_size
            elif name in names:
                stream = z.open(name)
                length = z.getinfo(name).file_size
                filename = name
            else:
                return json_reply(handler, 404, {"error": "找不到该文件。"})
            with stream:
                _send_stream(handler, stream, length, filename, name == "bundle" or q.get("download") == ["1"])
    except (BrokenPipeError, ConnectionResetError):
        return
    except (ValueError, KeyError, UnicodeError) as error:
        return json_reply(handler, 400, {"error": str(error)})
    except (OSError, subprocess.SubprocessError, zipfile.BadZipFile):
        return json_reply(handler, 503, {"error": "暂时无法连接计算服务，请稍后重试。"})


def _send_stream(handler, stream, length, filename, as_download):
    request_range = handler.headers.get("Range")
    first, last = 0, length - 1
    if request_range:
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", request_range)
        if match and any(match.groups()):
            begin, end = match.groups()
            first = int(begin) if begin else max(0, length - int(end))
            last = min(int(end), length - 1) if begin and end else length - 1
        else:
            first = length
        if first > last:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{length}")
            handler.end_headers()
            return
    handler.send_response(206 if request_range else 200)
    handler.send_header("Accept-Ranges", "bytes")
    if request_range:
        handler.send_header("Content-Range", f"bytes {first}-{last}/{length}")
    handler.send_header("Content-Type", mimetypes.guess_type(filename)[0] or "application/octet-stream")
    handler.send_header("Content-Length", str(last - first + 1))
    handler.send_header("Cache-Control", "private, no-store")
    if as_download:
        handler.send_header("Content-Disposition", 'attachment; filename="' + filename + '"')
    handler.end_headers()
    if handler.command != "HEAD":
        stream.seek(first)
        remaining = last - first + 1
        while remaining:
            chunk = stream.read(min(remaining, 128 * 1024))
            if not chunk:
                break
            handler.wfile.write(chunk)
            remaining -= len(chunk)
