from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from diagram2code.datasets.fetching.errors import ArtifactDownloadError
from diagram2code.datasets.fetching.fetcher import DefaultDownloader

ADDRESS = "https://example.com/a.bin"


def test_default_downloader_supports_file_url(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"hello")

    # file:// URL (absolute)
    url = src.resolve().as_uri()

    dest = tmp_path / "out.bin"
    DefaultDownloader().download_to_path(url, dest)

    assert dest.read_bytes() == b"hello"


def _answers(monkeypatch: pytest.MonkeyPatch, *answers: bytes | Exception) -> list[str]:
    """Replace the internet by these answers, one for each try. Returns what was asked for."""
    asked: list[str] = []

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        answer = answers[len(asked)]
        asked.append(url)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return asked


def _refusal(code: int) -> HTTPError:
    return HTTPError(ADDRESS, code, "refused", None, None)  # type: ignore[arg-type]


def test_a_lost_connection_or_busy_server_is_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _answers(monkeypatch, URLError("connection reset"), _refusal(503), b"hello")
    DefaultDownloader(pauses=(0, 0)).download_to_path(ADDRESS, tmp_path / "a.bin")
    assert (tmp_path / "a.bin").read_bytes() == b"hello"
    assert len(asked) == 3


def test_it_gives_up_after_the_last_try(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _answers(monkeypatch, *[TimeoutError()] * 3)
    with pytest.raises(ArtifactDownloadError, match="a.bin"):
        DefaultDownloader(pauses=(0, 0)).download_to_path(ADDRESS, tmp_path / "a.bin")
    assert len(asked) == 3


def test_a_wrong_address_is_not_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _answers(monkeypatch, _refusal(404))
    with pytest.raises(ArtifactDownloadError):
        DefaultDownloader(pauses=(0, 0)).download_to_path(ADDRESS, tmp_path / "a.bin")
    assert len(asked) == 1
