from __future__ import annotations

import math
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from diagram2code.benchmark.predictor_bridge import SamplePredictorAdapter
from diagram2code.benchmark.runner import run_benchmark
from diagram2code.datasets import load_dataset
from diagram2code.datasets.synthflow import build_synthflow_dataset
from diagram2code.predictors.heuristic import HeuristicPredictor
from diagram2code.predictors.image_evidence import image_features_by_pair, load_ink_mask
from diagram2code.predictors.learned import LearnedPredictor

Point = tuple[float, float]


def _arrow(draw: ImageDraw.ImageDraw, points: list[Point]) -> None:
    (x0, y0), (x1, y1) = points[-2:]
    angle = math.atan2(y1 - y0, x1 - x0)
    neck = (x1 - 6 * math.cos(angle), y1 - 6 * math.sin(angle))
    draw.line([*points[:-1], neck], fill="black", width=2, joint="curve")
    wings = [
        (x1 - 10 * math.cos(angle + side), y1 - 10 * math.sin(angle + side))
        for side in (-math.pi / 6, math.pi / 6)
    ]
    draw.polygon([(x1, y1), *wings], fill="black")


def _links(path: Path, boxes: dict[str, list[int]], arrows: list[list[Point]]) -> set[str]:
    """Draw a diagram and return the pairs that read as a clear source -> target link."""
    img = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(img)
    for points in arrows:
        _arrow(draw, points)
    for x, y, w, h in boxes.values():
        draw.rectangle([x, y, x + w, y + h], outline="black", width=2)
    img.save(path)

    nodes = [{"id": name, "bbox": bbox} for name, bbox in boxes.items()]
    features = image_features_by_pair(load_ink_mask(path), nodes)
    return {a + b for (a, b), (line, head, tail) in features.items() if line == 1.0 and head > tail}


LEFT = {"a": [20, 120, 60, 40]}
RIGHT_PAIR = {"b": [280, 40, 60, 40], "c": [280, 200, 60, 40]}


def test_elbow_connector_is_traced(tmp_path: Path) -> None:
    boxes = {**LEFT, "b": RIGHT_PAIR["b"]}
    elbow = [(80, 140), (180, 140), (180, 60), (280, 60)]
    assert _links(tmp_path / "d.png", boxes, [elbow]) == {"ab"}


def test_elbow_direction_comes_from_the_arrowhead(tmp_path: Path) -> None:
    boxes = {**LEFT, "b": RIGHT_PAIR["b"]}
    elbow = [(280, 60), (180, 60), (180, 140), (80, 140)]
    assert _links(tmp_path / "d.png", boxes, [elbow]) == {"ba"}


def test_curved_connector_is_traced(tmp_path: Path) -> None:
    boxes = {**LEFT, "b": RIGHT_PAIR["b"]}
    curve = []
    for i in range(41):
        t = i / 40
        x = 80 * (1 - t) ** 3 + 180 * 3 * t * (1 - t) + 280 * t**3
        y = 140 * ((1 - t) ** 3 + 3 * t * (1 - t) ** 2) + 60 * (3 * t**2 * (1 - t) + t**3)
        curve.append((x, y))
    assert _links(tmp_path / "d.png", boxes, [curve]) == {"ab"}


def test_fan_out_with_a_shared_trunk_and_a_straight_branch(tmp_path: Path) -> None:
    boxes = {**LEFT, **RIGHT_PAIR, "m": [280, 120, 60, 40]}
    arrows = [
        [(80, 140), (180, 140), (180, 60), (280, 60)],
        [(80, 140), (180, 140), (180, 220), (280, 220)],
        [(80, 140), (280, 140)],
    ]
    assert _links(tmp_path / "d.png", boxes, arrows) == {"ab", "ac", "am"}


@pytest.mark.parametrize("trunk_x", [147, 154, 196])
@pytest.mark.parametrize("rail_y", [98, 107, 143])
def test_crossing_elbows_are_not_mixed_up(tmp_path: Path, trunk_x: int, rail_y: int) -> None:
    boxes = {"a": [20, 40, 60, 40], "d": [20, 200, 60, 40], **RIGHT_PAIR}
    arrows = [
        [(80, 60), (trunk_x, 60), (trunk_x, 220), (280, 220)],  # a -> c
        [(80, 220), (112, 220), (112, rail_y), (310, rail_y), (310, 80)],  # d -> b, crosses it
    ]
    assert _links(tmp_path / "d.png", boxes, arrows) == {"ac", "db"}


@pytest.mark.parametrize("bend", [False, True])
def test_open_arrowhead_gives_the_direction(tmp_path: Path, bend: bool) -> None:
    boxes = {**LEFT, "b": [280, 120, 60, 40]}
    points = [(80, 140), (180, 140), (180, 146), (280, 146)] if bend else [(80, 140), (280, 140)]
    img = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.line(points, fill="black", width=2)
    tip_x, tip_y = points[-1]
    for side in (-6, 6):
        draw.line([(tip_x, tip_y), (tip_x - 10, tip_y + side)], fill="black", width=2)
    for x, y, w, h in boxes.values():
        draw.rectangle([x, y, x + w, y + h], outline="black", width=2)
    img.save(tmp_path / "d.png")

    nodes = [{"id": name, "bbox": bbox} for name, bbox in boxes.items()]
    features = image_features_by_pair(load_ink_mask(tmp_path / "d.png"), nodes)
    line, head, tail = features[("a", "b")]
    assert line >= 0.9
    assert head > tail


def test_corner_of_a_diamond_is_not_an_arrowhead(tmp_path: Path) -> None:
    img = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(img)
    diamond = [(200, 40), (280, 90), (200, 140), (120, 90)]
    draw.line([*diamond, diamond[0], diamond[1]], fill="black", width=2, joint="curve")
    boxes = {"d": [120, 40, 160, 100], "l": [30, 200, 90, 60], "r": [280, 200, 90, 60]}
    for x, y, w, h in (boxes["l"], boxes["r"]):
        draw.rectangle([x, y, x + w, y + h], outline="black", width=2)
    _arrow(draw, [(120, 90), (75, 90), (75, 200)])
    _arrow(draw, [(280, 90), (325, 90), (325, 200)])
    img.save(tmp_path / "d.png")
    nodes = [{"id": name, "bbox": bbox} for name, bbox in boxes.items()]
    found = LearnedPredictor().predict({"nodes": nodes, "image_path": tmp_path / "d.png"})
    assert {(e["from"], e["to"]) for e in found["edges"]} == {("d", "l"), ("d", "r")}


def test_no_edge_without_a_line_between_the_boxes(tmp_path: Path) -> None:
    img = Image.new("RGB", (400, 300), "white")
    draw = ImageDraw.Draw(img)
    boxes = {**LEFT, "b": [280, 120, 60, 40]}
    for x, y, w, h in boxes.values():
        draw.rectangle([x, y, x + w, y + h], outline="black", width=2)
    img.save(tmp_path / "d.png")
    nodes = [{"id": name, "bbox": bbox} for name, bbox in boxes.items()]
    sample = {"nodes": nodes, "image_path": tmp_path / "d.png"}
    assert LearnedPredictor().predict(sample)["edges"] == []


def _redraw_with_elbows(dataset_root: Path) -> None:
    for sample in load_dataset(dataset_root).samples("test"):
        graph = sample.load_graph_json()
        boxes = {node["id"]: node["bbox"] for node in graph["nodes"]}
        img = Image.new("RGB", Image.open(sample.image_path).size, "white")
        draw = ImageDraw.Draw(img)
        for edge in graph["edges"]:
            ax, ay, aw, ah = boxes[edge["source"]]
            bx, by, bw, bh = boxes[edge["target"]]
            if bx > ax + aw:
                y0, y1, mid = ay + ah / 2, by + bh / 2, (ax + aw + bx) / 2
                _arrow(draw, [(ax + aw, y0), (mid, y0), (mid, y1), (bx, y1)])
            else:
                x0, x1, mid = ax + aw / 2, bx + bw / 2, (ay + ah + by) / 2
                _arrow(draw, [(x0, ay + ah), (x0, mid), (x1, mid), (x1, by)])
        for x, y, w, h in boxes.values():
            draw.rectangle([x, y, x + w, y + h], outline="black", width=2)
        img.save(sample.image_path)


@pytest.mark.parametrize("seed", [101])
def test_learned_beats_heuristic_on_elbow_diagrams(tmp_path: Path, seed: int) -> None:
    root = build_synthflow_dataset(out=tmp_path / "ds", split="test", num_samples=12, seed=seed)
    _redraw_with_elbows(root)
    samples = {s.image_path: s for s in load_dataset(root).samples("test")}

    scores = {}
    for predictor in (LearnedPredictor(), HeuristicPredictor()):
        adapter = SamplePredictorAdapter(predictor, samples)
        result = run_benchmark(dataset_path=root, predictor=adapter, alpha=0.35, split="test")
        scores[predictor.name] = result.aggregate

    assert scores["learned"].edge.f1 >= 0.90
    assert scores["learned"].edge.f1 > scores["heuristic"].edge.f1
    assert scores["learned"].direction_accuracy >= scores["heuristic"].direction_accuracy
