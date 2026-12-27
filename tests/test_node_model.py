"""The model that finds nodes, on sketches drawn by our own generator."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from diagram2code.datasets.types import DatasetSample
from diagram2code.predictors.heuristic import HeuristicPredictor
from diagram2code.predictors.image_evidence import drawn_by_hand, read_connectors
from diagram2code.predictors.learned import LearnedPredictor
from diagram2code.vision.detect_nodes import detect_nodes
from diagram2code.vision.node_model import likely_nodes
from diagram2code.vision.preprocess import fine_ink

SCRIPT = Path(__file__).parents[1] / "scripts" / "build_sketch_dataset.py"
_spec = importlib.util.spec_from_file_location("build_sketch_dataset", SCRIPT)
sketches = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sketches)

UNSEEN = range(2_000_000, 2_000_012)  # training uses seeds from 0, validation from 1,000,000


def _found(boxes, nodes) -> int:
    """Nodes that have a box whose middle is close to theirs."""
    count = 0
    for node in nodes:
        x, y, w, h = node["bbox"]
        near = [math.hypot(b[0] + b[2] / 2 - x - w / 2, b[1] + b[3] / 2 - y - h / 2) for b in boxes]
        count += min(near, default=math.inf) < 0.35 * math.hypot(w, h)
    return count


def test_nodes_in_unseen_sketches_are_found() -> None:
    nodes = boxes = found = 0
    for seed in UNSEEN:
        picture, graph = sketches.sketch(seed)
        seen = [node.bbox for node in detect_nodes(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))]
        nodes += len(graph["nodes"])
        boxes += len(seen)
        found += _found(seen, graph["nodes"])
    assert found >= 0.95 * nodes
    assert boxes <= 1.1 * nodes


def _edge_f1(edges, graph) -> float:
    truth = {(e["source"], e["target"]) for e in graph["edges"]}
    found = {(e.get("from", e.get("source")), e.get("to", e.get("target"))) for e in edges}
    return 2 * len(truth & found) / (len(truth) + len(found))


def test_learned_reads_arrows_in_sketches_better_than_heuristic(tmp_path: Path) -> None:
    scores = {"learned": [], "heuristic": []}
    for seed in UNSEEN:
        picture, graph = sketches.sketch(seed)
        image_path, graph_path = tmp_path / f"{seed}.png", tmp_path / f"{seed}.json"
        cv2.imwrite(str(image_path), picture)
        graph_path.write_text(json.dumps(graph), encoding="utf-8")
        sample = DatasetSample(str(seed), image_path, graph_path)
        scores["learned"].append(_edge_f1(LearnedPredictor().predict(sample)["edges"], graph))
        scores["heuristic"].append(_edge_f1(HeuristicPredictor().predict(sample)["edges"], graph))
    assert np.mean(scores["learned"]) > max(0.85, np.mean(scores["heuristic"]))


def test_an_arrowhead_apart_from_its_line_still_gives_the_direction() -> None:
    img = np.full((220, 520), 255, np.uint8)
    boxes = [(40, 70, 110, 66), (330, 74, 110, 66)]
    for x, y, w, h in boxes:  # sides that lean a little, as from a pen
        corners = [(x, y + 5), (x + w, y - 4), (x + w - 6, y + h), (x + 5, y + h - 6)]
        cv2.polylines(img, [np.array(corners)], True, 0, 2, cv2.LINE_AA)
    cv2.line(img, (156, 104), (304, 106), 0, 2, cv2.LINE_AA)
    cv2.polylines(img, [np.array([(296, 94), (312, 106), (296, 118)])], False, 0, 2, cv2.LINE_AA)
    nodes = [{"id": str(i), "bbox": list(box)} for i, box in enumerate(boxes)]
    assert drawn_by_hand(fine_ink(img), nodes)
    evidence = read_connectors(img, nodes)
    assert evidence[("0", "1")][1] > 0.9 > 0.4 > evidence[("1", "0")][1]


def test_ruled_boxes_are_not_taken_for_a_sketch() -> None:
    img = np.full((220, 520), 255, np.uint8)
    cv2.rectangle(img, (40, 70), (150, 136), 0, 2)
    assert not drawn_by_hand(fine_ink(img), [{"id": "0", "bbox": [40, 70, 110, 66]}])


def test_sketches_are_the_same_every_time() -> None:
    first, second = sketches.sketch(7), sketches.sketch(7)
    assert first[1] == second[1]
    assert np.array_equal(first[0], second[0])


@pytest.mark.parametrize("fill", [70, 110, 130, 150, 180, 225])
def test_filled_shapes_without_an_outline_are_nodes(fill: int) -> None:
    img = np.full((300, 520), 255, np.uint8)
    boxes = [(40, 100, 130, 80), (330, 100, 130, 80)]
    for x, y, w, h in boxes:
        cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1)
    cv2.arrowedLine(img, (176, 140), (322, 140), 0, 2, cv2.LINE_AA, tipLength=0.08)
    found = sorted(node.bbox for node in detect_nodes(img))
    assert len(found) == 2
    for box, expected in zip(found, boxes, strict=True):
        assert max(abs(p - q) for p, q in zip(box, expected, strict=True)) <= 5


@pytest.mark.parametrize("size", [0.8, 1.2])
def test_letters_alone_are_not_nodes(size: float) -> None:
    img = np.full((300, 600), 255, np.uint8)
    cv2.putText(img, "Order the good books", (60, 160), 0, size, 0, 2, cv2.LINE_AA)
    assert len(likely_nodes(img)) == 0
