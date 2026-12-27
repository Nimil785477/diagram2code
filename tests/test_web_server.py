from __future__ import annotations

import http.client
import json
import threading
from importlib.resources import files

import pytest

from diagram2code.web.server import make_server


@pytest.fixture
def port():
    server = make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _call(port: int, method: str, path: str, body: bytes = b"", **headers: str):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data


def test_page_and_its_files_are_served(port: int) -> None:
    status, page = _call(port, "GET", "/")
    assert status == 200
    for name in ("app.css", "app.js", "engine.js", "icon.svg"):
        assert name.encode() in page
    for file in (files("diagram2code.web") / "static").iterdir():
        assert _call(port, "GET", f"/{file.name}")[0] == 200


def test_other_pages_cannot_show_the_app_inside_themselves(port: int) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("GET", "/")
    headers = connection.getresponse().headers
    connection.close()
    assert headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]


@pytest.mark.parametrize("length", ["-1", "abc", "99999999999"])
def test_wrong_lengths_are_refused(port: int, length: str) -> None:
    headers = {"X_Diagram2code": "1", "Content_Length": length}
    assert _call(port, "POST", "/api/read", **headers)[0] == 413


@pytest.mark.parametrize("path", ["/../server.py", "/static/../api.py", "/nothing.js"])
def test_nothing_else_is_served(port: int, path: str) -> None:
    assert _call(port, "GET", path)[0] == 404


def test_code_can_be_read(port: int) -> None:
    body = json.dumps({"code": "def a(ctx): pass", "language": "python"}).encode()
    status, data = _call(port, "POST", "/api/read", body, X_Diagram2code="1")
    assert status == 200
    assert [n["id"] for n in json.loads(data)["flow"]["nodes"]] == ["a"]


def test_other_web_pages_cannot_use_the_server(port: int) -> None:
    assert _call(port, "POST", "/api/read", b"{}")[0] == 403
    assert _call(port, "GET", "/", Host="evil.example:80")[0] == 403


def test_bad_requests_get_an_answer(port: int) -> None:
    assert _call(port, "POST", "/api/read", b"{", X_Diagram2code="1")[0] == 400
    status, data = _call(port, "POST", "/api/detect", b"x", X_Diagram2code="1")
    assert status == 422
    assert "PNG or JPEG" in json.loads(data)["error"]
