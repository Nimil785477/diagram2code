"""The website is the web app plus the engine as files. These checks need no internet."""

from __future__ import annotations

import importlib.util
import io
import re
import zipfile
from pathlib import Path

import pytest

SITE = Path(__file__).parents[1] / "site"


@pytest.fixture(scope="module")
def builder():
    spec = importlib.util.spec_from_file_location("site_build", SITE / "build.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parts_by_others_have_a_fixed_version_and_hash(builder) -> None:
    for address, sha256, _ in builder.PARTS:
        assert address.startswith("https://")
        assert re.fullmatch(r"[0-9a-f]{64}", sha256)
        assert re.search(r"\d+\.\d+\.\d+", address)


def test_a_changed_part_stops_the_build(builder, tmp_path: Path) -> None:
    part = tmp_path / "part.js"
    part.write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit, match="not the file that was checked"):
        builder.fetch(part.as_uri(), "0" * 64, tmp_path / "cache")


def test_the_engine_package_is_complete_and_always_the_same(builder) -> None:
    data = builder._package()
    assert data == builder._package()
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "diagram2code/web/api.py" in names
    assert "diagram2code/vision/node_model.json" in names
    assert not [n for n in names if "static/" in n or n.endswith("server.py") or ".pyc" in n]


def test_googles_proof_of_ownership_is_on_the_website_only(
    builder, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(builder, "engine_files", lambda cache: {})
    builder.build(tmp_path / "site")
    proofs = [p.name for p in (tmp_path / "site").glob("google*.html")]
    assert proofs == ["google1b482f8e52d85cfc.html"]
    assert not list((SITE.parent / "src").rglob("google*.html"))


def test_the_website_engine_answers_like_the_installed_one() -> None:
    installed = SITE.parent / "src/diagram2code/web/static/engine.js"
    for file in (SITE / "engine.js", installed):
        text = file.read_text(encoding="utf-8")
        assert "const engine = {" in text
        for part in ("listeners", "ready", "ask"):
            assert part in text


def test_the_way_to_read_is_set_after_the_picture_is_loaded() -> None:
    """Loading resets it, and short words such as Yes, No, Y and N are then often missed."""
    text = (SITE / "worker.js").read_text(encoding="utf-8")
    assert text.index("reader.loadImage(") < text.index('setVariable("tessedit_pageseg_mode"')


def test_text_can_be_read_without_the_tesseract_program(monkeypatch) -> None:
    import cv2
    import numpy as np

    from diagram2code.vision import extract_labels

    seen = []

    def read(image: np.ndarray, mode: int, least_sure: int) -> str:
        seen.append((image.dtype, mode, least_sure))
        return "Pack order"

    monkeypatch.setattr(extract_labels, "read_with", read)
    picture = np.full((120, 240, 3), 255, np.uint8)
    cv2.rectangle(picture, (20, 20), (220, 100), (0, 0, 0), 2)
    cv2.putText(picture, "Pack", (70, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    labels = extract_labels.extract_node_labels(
        picture, [extract_labels.Node(1, (20, 20, 200, 80))]
    )
    assert labels == {1: "Pack order"}
    assert seen == [(np.uint8, 6, 0)]
