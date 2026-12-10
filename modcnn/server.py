"""Minimal HTTP moderation API (standard library only).

    POST /moderate      body = raw image bytes  -> JSON decision
    GET  /health                                 -> {"status": "ok", "labels": [...]}

Uploads larger than MAX_BYTES are rejected.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .moderator import Moderator

MAX_BYTES = 10 * 1024 * 1024


def make_handler(moderator: Moderator):
    class Handler(BaseHTTPRequestHandler):
        server_version = "modcnn"

        def _json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"status": "ok", "labels": moderator.spec.labels})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/moderate":
                return self._json(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return self._json(400, {"error": "send the image bytes as the request body"})
            if length > MAX_BYTES:
                return self._json(413, {"error": f"image larger than {MAX_BYTES} bytes"})
            data = self.rfile.read(length)
            try:
                decision = moderator.moderate_bytes(data, self.headers.get("X-Filename", "upload"))
            except ValueError as exc:
                return self._json(415, {"error": str(exc)})
            self._json(200, asdict(decision))

        def log_message(self, fmt, *args):
            pass

    return Handler


def serve(moderator: Moderator, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(moderator))
