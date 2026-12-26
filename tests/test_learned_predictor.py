import json
from importlib.resources import files

from diagram2code.benchmark.predictor_bridge import SamplePredictorAdapter
from diagram2code.datasets import load_dataset
from diagram2code.datasets.realworld_like import build_realworld_like_dataset
from diagram2code.predictors.learned import LearnedPredictor


def test_learned_predictor_returns_valid_graph():
    predictor = LearnedPredictor()

    sample = {
        "nodes": [
            {"id": "a", "bbox": [10, 10, 40, 20]},
            {"id": "b", "bbox": [100, 10, 40, 20]},
            {"id": "c", "bbox": [10, 100, 40, 20]},
        ],
        "metadata": {
            "image_width": 400,
            "image_height": 300,
        },
    }

    out = predictor.predict(sample)

    assert "nodes" in out
    assert "edges" in out
    assert out["nodes"] == sample["nodes"]

    seen = set()
    for edge in out["edges"]:
        assert edge["from"] != edge["to"]
        key = (edge["from"], edge["to"])
        assert key not in seen
        seen.add(key)


def _edges(prediction) -> set[tuple[str, str]]:
    return {(edge["from"], edge["to"]) for edge in prediction.edges}


def _bridge(dataset_root):
    dataset = load_dataset(dataset_root)
    samples = dataset.samples("test")
    adapter = SamplePredictorAdapter(LearnedPredictor(), {s.image_path: s for s in samples})
    return adapter, samples


def test_learned_predictions_ignore_gold_edges(tmp_path):
    root = build_realworld_like_dataset(out=tmp_path / "ds", split="test", num_samples=4, seed=101)
    adapter, samples = _bridge(root)
    before = [_edges(adapter(s.image_path)) for s in samples]
    assert any(before)

    for sample in samples:
        graph = sample.load_graph_json()
        graph["edges"] = [{"source": e["target"], "target": e["source"]} for e in graph["edges"]]
        sample.graph_path.write_text(json.dumps(graph), encoding="utf-8")

    adapter, samples = _bridge(root)
    assert [_edges(adapter(s.image_path)) for s in samples] == before


def test_learned_falls_back_to_geometry_without_an_image(tmp_path):
    root = build_realworld_like_dataset(out=tmp_path / "ds", split="test", num_samples=4, seed=101)
    geometry_model = files("diagram2code") / "predictors" / "learned_model.json"
    geometry_only = LearnedPredictor(model_path=str(geometry_model))

    for sample in load_dataset(root).samples("test"):
        graph = sample.load_graph_json()
        assert LearnedPredictor().predict(graph) == geometry_only.predict(sample)
