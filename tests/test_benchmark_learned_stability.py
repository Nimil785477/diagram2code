from __future__ import annotations

import json

import pytest

from diagram2code.cli import main
from diagram2code.datasets import load_dataset
from diagram2code.predictors.learned import LearnedPredictor

METRICS = ("edge_f1", "direction_accuracy", "edge_count_error", "exact_match_rate")


@pytest.mark.parametrize("generator", ["synthflow", "realworld-like"])
def test_learned_benchmark_is_repeatable(tmp_path, generator: str) -> None:
    dataset = tmp_path / "ds"
    build = ["dataset", "build", generator, "--out", str(dataset), "--split", "test"]
    assert main([*build, "--num-samples", "8", "--seed", "101"]) == 0

    payloads = []
    edge_sets = []
    for run in range(2):
        out = tmp_path / f"run{run}.json"
        args = ["benchmark", "--dataset", str(dataset), "--split", "test"]
        assert main([*args, "--predictor", "learned", "--json", str(out)]) == 0
        payloads.append(json.loads(out.read_text(encoding="utf-8")))

        predictor = LearnedPredictor()
        edge_sets.append(
            [
                {(e["from"], e["to"]) for e in predictor.predict(sample)["edges"]}
                for sample in load_dataset(dataset).samples("test")
            ]
        )

    first, second = payloads
    assert edge_sets[0] == edge_sets[1]
    assert first["schema_version"] == "1.1"
    assert first["num_samples"] == 8
    assert {k: first["metrics"][k] for k in METRICS} == {k: second["metrics"][k] for k in METRICS}
