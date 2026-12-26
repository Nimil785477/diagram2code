from __future__ import annotations

import json

import pytest

from diagram2code.cli import main

PREDICTORS = ("oracle", "learned", "heuristic", "naive")


@pytest.mark.parametrize("generator", ["synthflow", "realworld-like"])
def test_predictor_ordering(tmp_path, generator: str) -> None:
    # Seed 101 shares no graph with the seed-0 training data.
    dataset = tmp_path / "ds"
    build = ["dataset", "build", generator, "--out", str(dataset), "--split", "test"]
    assert main([*build, "--num-samples", "12", "--seed", "101"]) == 0

    metrics = {}
    for name in PREDICTORS:
        out = tmp_path / f"{name}.json"
        run = ["benchmark", "--dataset", str(dataset), "--split", "test"]
        assert main([*run, "--predictor", name, "--json", str(out)]) == 0
        metrics[name] = json.loads(out.read_text(encoding="utf-8"))["metrics"]

    for key in ("edge_f1", "direction_accuracy"):
        scores = [metrics[name][key] for name in PREDICTORS]
        assert scores == sorted(scores, reverse=True), (key, scores)

    assert metrics["learned"]["edge_f1"] > metrics["heuristic"]["edge_f1"]
    assert metrics["learned"]["node_f1"] == metrics["heuristic"]["node_f1"]
    assert metrics["learned"]["node_count_error"] == metrics["heuristic"]["node_count_error"]

    # Guards the gain from image evidence. The geometry-only model stays below 0.90 here.
    assert metrics["learned"]["edge_f1"] >= 0.95
