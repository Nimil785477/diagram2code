from __future__ import annotations

from pathlib import Path

import cv2
import pytest
from test_connector_trace import _redraw_with_elbows

from diagram2code.benchmark.predictors_vision import VisionPredictor
from diagram2code.benchmark.runner import run_benchmark
from diagram2code.cli import main
from diagram2code.datasets import load_dataset
from diagram2code.vision.detect_edges import detect_edges
from diagram2code.vision.detect_shapes import detect_rectangles
from diagram2code.vision.preprocess import preprocess_bgr_to_bin


def _dataset(tmp_path: Path, generator: str) -> Path:
    root = tmp_path / "ds"
    build = ["dataset", "build", generator, "--out", str(root), "--split", "test"]
    assert main([*build, "--num-samples", "12", "--seed", "101"]) == 0
    return root


@pytest.mark.parametrize("generator", ["synthflow", "realworld-like"])
def test_vision_reads_generated_diagrams_from_the_image_alone(tmp_path, generator: str) -> None:
    root = _dataset(tmp_path, generator)
    result = run_benchmark(
        dataset_path=root, predictor=VisionPredictor(), alpha=0.35, split="test"
    ).aggregate

    assert result.node.f1 >= 0.97
    assert result.edge.f1 >= 0.90
    assert result.direction_accuracy >= 0.90


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("simple", {(0, 1)}),  # an arrow that stops short of both boxes
        ("branching", {(0, 2), (1, 0), (1, 3), (2, 3)}),  # small open arrows, wide gaps
        ("branching_arrows", {(0, 1), (0, 2), (1, 3), (2, 3)}),  # thick lines
    ],
)
def test_repository_pictures_are_read_exactly(fixture: str, expected: set) -> None:
    image = cv2.imread(str(Path(__file__).parent / "fixtures" / f"{fixture}.png"))
    gray, binary = preprocess_bgr_to_bin(image)
    assert set(detect_edges(gray, detect_rectangles(binary))) == expected


@pytest.mark.parametrize("scale", [1, 3])
def test_bent_arrows_are_read_at_any_image_size(tmp_path, scale: int) -> None:
    root = _dataset(tmp_path, "synthflow")
    _redraw_with_elbows(root)

    correct = 0
    for sample in load_dataset(root).samples("test")[:8]:
        image = cv2.imread(str(sample.image_path))
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray, binary = preprocess_bgr_to_bin(image)
        nodes = detect_rectangles(binary)

        graph = sample.load_graph_json()
        names = {}  # by position: node ids can swap when two boxes line up
        for node in nodes:
            x, y = node.bbox[0] / scale, node.bbox[1] / scale
            nearest = min(
                graph["nodes"], key=lambda n: abs(n["bbox"][0] - x) + abs(n["bbox"][1] - y)
            )
            names[node.id] = nearest["id"]

        found = {(names[a], names[b]) for a, b in detect_edges(gray, nodes)}
        correct += found == {(e["source"], e["target"]) for e in graph["edges"]}

    assert correct >= 7  # one layout leaves too little room between two boxes for an arrow
