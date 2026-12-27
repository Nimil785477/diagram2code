# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""Serve the web app on this computer only. Images and code never leave it."""

from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any

from . import api

MAX_BODY = 25 * 1024 * 1024
_TYPES = {
    "html": "text/html; charset=utf-8",
    "css": "text/css; charset=utf-8",
    "js": "text/javascript; charset=utf-8",
    "svg": "image/svg+xml",
    "png": "image/png",
    "jpg": "image/jpeg",
}


class _Handler(BaseHTTPRequestHandler):
    server_version = "diagram2code"

    def do_GET(self) -> None:
        if not self._is_local():
            return
        name = self.path.partition("?")[0].lstrip("/") or "index.html"
        kind = _TYPES.get(name.rpartition(".")[2])
        page = files("diagram2code.web") / "static" / name
        if "/" in name or kind is None or not page.is_file():
            self._send(404, "text/plain; charset=utf-8", b"Not found")
            return
        self._send(200, kind, page.read_bytes())

    def do_POST(self) -> None:
        if not self._is_local():
            return
        # Other web pages cannot add this header, so they cannot call this server.
        if self.headers.get("X-Diagram2code") != "1":
            self._json(403, {"error": "This request did not come from the app."})
            return
        length = self.headers.get("Content-Length") or "0"
        size = int(length) if length.isdecimal() else MAX_BODY + 1
        if size > MAX_BODY:
            self.close_connection = True
            self._json(413, {"error": "This file is larger than 25 MB. Use a smaller image."})
            return
        body = self.rfile.read(size)
        try:
            self._json(200, self._answer(self.path, body))
        except api.RequestError as error:
            self._json(422, {"error": str(error)})
        except (KeyError, TypeError, ValueError, AttributeError):
            self._json(400, {"error": "The app sent something this version cannot read."})

    def _answer(self, path: str, body: bytes) -> dict[str, Any]:
        if path == "/api/detect":
            return api.detect(body)
        call = api.CALLS.get(path.removeprefix("/api/"))
        if call is None:
            raise api.RequestError("Unknown request.")
        return call(**json.loads(body))

    def _is_local(self) -> bool:
        """Refuse other host names, so a web page cannot point its own name at this server."""
        host = (self.headers.get("Host") or "").rpartition(":")[0]
        if host in {"127.0.0.1", "localhost"}:
            return True
        self._send(403, "text/plain; charset=utf-8", b"Open this app at http://127.0.0.1")
        return False

    def _json(self, status: int, data: dict[str, Any]) -> None:
        self._send(status, "application/json", json.dumps(data).encode("utf-8"))

    def _send(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")  # no other page can show the app inside itself
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


def make_server(port: int = 0) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), _Handler)


def serve(port: int = 8765, open_browser: bool = True) -> int:
    try:
        server = make_server(port)
    except OSError:
        server = make_server()  # the usual port is taken
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"diagram2code is open at {url}\nPress Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()
    return 0
