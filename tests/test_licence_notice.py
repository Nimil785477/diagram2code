"""The author's name and licence stay with every part that people can copy."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]
NOTICE = (
    "Required Notice: Copyright (c) 2026 Kazi Samiul Islam "
    "(https://github.com/Nimil785477/diagram2code)"
)


def test_licence_and_package_name_the_author() -> None:
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith(NOTICE)
    assert "\nLicensor Line of Business: diagram2code" in licence
    assert "# PolyForm Shield License 1.0.0" in licence
    assert NOTICE in (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "LicenseRef-PolyForm-Shield-1.0.0"
    assert project["license-files"] == ["LICENSE", "NOTICE.md"]
    assert project["authors"] == [{"name": "Kazi Samiul Islam"}]


def test_every_source_file_carries_the_notice() -> None:
    source = ROOT / "src" / "diagram2code"
    files = [p for p in source.rglob("*") if p.suffix in {".py", ".js", ".css", ".html"}]
    assert len(files) > 60
    for file in files:
        top = "".join(file.read_text(encoding="utf-8").splitlines(keepends=True)[:2])
        assert "Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0" in top, file


def test_the_web_app_shows_the_author() -> None:
    page = (ROOT / "src/diagram2code/web/static/index.html").read_text(encoding="utf-8")
    assert "© 2026 Kazi Samiul Islam" in page
