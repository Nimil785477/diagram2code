from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageOps

from diagram2code.predictors.image_evidence import (
    extract_image_features,
    image_feature_names,
    load_ink_mask,
)

LEFT = {"id": "left", "bbox": [20, 60, 60, 40]}
RIGHT = {"id": "right", "bbox": [220, 60, 60, 40]}
BELOW = {"id": "below", "bbox": [20, 160, 60, 40]}
NODES = [LEFT, RIGHT, BELOW]


def _diagram(path: Path, *, dark: bool = False) -> Path:
    """One arrow, drawn from right to left: right -> left."""
    img = Image.new("RGB", (300, 220), "white")
    draw = ImageDraw.Draw(img)
    for node in NODES:
        x, y, w, h = node["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline="black", width=2)
    draw.line([(220, 80), (86, 80)], fill="black", width=2)
    draw.polygon([(81, 80), (91, 75), (91, 85)], fill="black")
    if dark:
        img = ImageOps.invert(img)
    img.save(path)
    return path


def _features(ink, source: dict, target: dict, nodes: list[dict]) -> dict[str, float]:
    values = extract_image_features(ink, source, target, nodes)
    return dict(zip(image_feature_names(), values, strict=True))


@pytest.mark.parametrize("dark", [False, True])
def test_arrow_direction_is_read_from_the_image(tmp_path: Path, dark: bool) -> None:
    ink = load_ink_mask(_diagram(tmp_path / "diagram.png", dark=dark))
    assert ink is not None

    forward = _features(ink, RIGHT, LEFT, NODES)
    backward = _features(ink, LEFT, RIGHT, NODES)

    assert forward["line_ink"] == 1.0
    assert forward["head_at_target"] > forward["head_at_source"]
    assert backward["head_at_target"] == forward["head_at_source"]
    assert backward["head_at_source"] == forward["head_at_target"]


def test_no_line_means_no_ink(tmp_path: Path) -> None:
    ink = load_ink_mask(_diagram(tmp_path / "diagram.png"))
    assert _features(ink, LEFT, BELOW, NODES)["line_ink"] == 0.0


def test_third_box_blocks_the_line(tmp_path: Path) -> None:
    ink = load_ink_mask(_diagram(tmp_path / "diagram.png"))
    middle = {"id": "middle", "bbox": [120, 60, 60, 40]}
    assert _features(ink, RIGHT, LEFT, [*NODES, middle])["line_ink"] == 0.0


def test_load_ink_mask_reads_non_ascii_paths(tmp_path: Path) -> None:
    assert load_ink_mask(_diagram(tmp_path / "blåbær.png")) is not None


def test_load_ink_mask_returns_none_when_unreadable(tmp_path: Path) -> None:
    svg = tmp_path / "diagram.svg"
    svg.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")

    assert load_ink_mask(None) is None
    assert load_ink_mask(tmp_path / "missing.png") is None
    assert load_ink_mask(svg) is None
