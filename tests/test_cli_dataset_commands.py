from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from diagram2code.cli import main
from diagram2code.datasets.fetching import registry
from diagram2code.datasets.fetching.builtins import built_in_descriptors


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "diagram2code", *args],
        check=False,
        text=True,
        capture_output=True,
    )


def test_cli_dataset_list_smoke() -> None:
    p = _run("dataset", "list")
    assert p.returncode == 0
    assert "flowlearn" in p.stdout.splitlines()


def test_cli_dataset_info_smoke() -> None:
    p = _run("dataset", "info", "flowlearn")
    assert p.returncode == 0
    data = json.loads(p.stdout)
    assert data["name"] == "flowlearn"
    assert "version" in data
    assert "installed" in data


def test_cli_dataset_path_fails_when_not_installed(tmp_path: Path) -> None:
    p = _run("dataset", "path", "flowlearn", "--cache-dir", str(tmp_path))
    assert p.returncode == 2
    assert "Dataset not installed" in (p.stdout + p.stderr)


def test_cli_dataset_verify_fails_when_not_installed(tmp_path: Path) -> None:
    p = _run("dataset", "verify", "flowlearn", "--cache-dir", str(tmp_path))
    assert p.returncode == 2


def test_cli_dataset_fetch_tiny_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The same dataset from a file on this computer, so the test does not need the internet.
    source = tmp_path / "README.md"
    source.write_bytes(b"hello")
    real = built_in_descriptors()["tiny_remote_v1"]
    artifact = replace(
        real.artifacts[0], url=source.as_uri(), sha256=hashlib.sha256(b"hello").hexdigest()
    )
    monkeypatch.setattr(
        registry, "built_in_descriptors", lambda: {real.name: replace(real, artifacts=(artifact,))}
    )
    cache = ["--cache-dir", str(tmp_path / "cache")]

    assert main(["dataset", "fetch", "tiny_remote_v1", *cache, "--yes"]) == 0
    ds_path = Path(capsys.readouterr().out.strip())
    assert (ds_path / "raw" / "README.md").read_bytes() == b"hello"

    # verify may be silent on success; exit code is the contract
    assert main(["dataset", "verify", "tiny_remote_v1", *cache]) == 0
    assert main(["dataset", "verify", "tiny_remote_v1", *cache, "--deep"]) == 0


def test_the_tiny_remote_dataset_never_changes() -> None:
    (artifact,) = built_in_descriptors()["tiny_remote_v1"].artifacts
    assert re.search(r"/[0-9a-f]{40}/", artifact.url)  # one commit, not a branch
    assert re.fullmatch(r"[0-9a-f]{64}", artifact.sha256 or "")


def test_cli_dataset_info_installed_only_fails_when_not_installed(tmp_path: Path) -> None:
    p = _run("dataset", "info", "flowlearn", "--installed", "--cache-dir", str(tmp_path))
    assert p.returncode == 2
