"""Serve the local demo with fresh HTML, stylesheets and scripts on each visit."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
from urllib.parse import urlsplit
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "service"))
from preview_api import handle


class PreviewHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/inference/"):
            return handle(self)
        super().do_GET()

    def do_HEAD(self):
        if self.path.startswith("/inference/"):
            return handle(self)
        super().do_HEAD()

    def do_POST(self):
        if self.path.startswith("/inference/"):
            return handle(self)
        self.send_error(404)

    def end_headers(self):
        path = urlsplit(self.path).path
        if path == "/" or path.endswith((".html", ".js", ".css", ".mp4", ".jpg", ".jpeg", ".png", ".wav", ".json", ".csv", ".zip")):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve SyncBreaker interactive frontend.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8024")))
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow cloud reverse-proxy hosts (e.g. AutoDL port 6006 custom service) with same-origin CSRF check.",
    )
    args = parser.parse_args()
    if args.allow_remote or args.host == "0.0.0.0":
        os.environ["SYNCBREAKER_ALLOW_REMOTE"] = "1"
    handler = partial(PreviewHandler, directory=str(Path(__file__).resolve().parent))
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(f"SyncBreaker frontend serving at http://{args.host}:{args.port}/", flush=True)
        server.serve_forever()
