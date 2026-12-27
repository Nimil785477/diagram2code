# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .image_evidence import image_feature_names, load_gray, read_connectors
from .learned_model_artifact import LearnedEdgeScorer, LearnedModelArtifact
from .pairwise_features import extract_pair_features, feature_names


def _dedupe_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []

    for edge in edges:
        src = str(edge["from"])
        dst = str(edge["to"])
        key = (src, dst)
        if key in seen:
            continue
        seen.add(key)
        out.append({"from": src, "to": dst})

    return out


def _sample_field(sample: Any, name: str, default: Any = None) -> Any:
    if isinstance(sample, dict):
        return sample.get(name, default)
    return getattr(sample, name, default)


def _load_sample_graph_json(sample: Any) -> dict[str, Any]:
    if isinstance(sample, dict):
        if "graph" in sample and isinstance(sample["graph"], dict):
            return dict(sample["graph"])
        return dict(sample)

    load_graph_json = getattr(sample, "load_graph_json", None)
    if callable(load_graph_json):
        return dict(load_graph_json())

    graph = getattr(sample, "graph", None)
    if isinstance(graph, dict):
        return dict(graph)

    raise TypeError("Could not load graph JSON from sample")


def _sample_nodes(sample: Any) -> list[dict[str, Any]]:
    graph = _load_sample_graph_json(sample)
    return [dict(node) for node in graph.get("nodes", [])]


def _sample_metadata(sample: Any) -> dict[str, Any]:
    graph = _load_sample_graph_json(sample)
    metadata = graph.get("metadata", {})
    return dict(metadata) if metadata is not None else {}


def _sample_image_size(sample: Any) -> tuple[float, float]:
    metadata = _sample_metadata(sample)
    width = metadata.get("image_width")
    height = metadata.get("image_height")

    if width is not None and height is not None:
        return float(width), float(height)

    nodes = _sample_nodes(sample)
    max_x = 0.0
    max_y = 0.0
    for node in nodes:
        x, y, w, h = node["bbox"]
        max_x = max(max_x, float(x) + float(w))
        max_y = max(max_y, float(y) + float(h))

    return max(max_x, 1.0), max(max_y, 1.0)


def _load_scorer(path: str | Path, expected_names: list[str]) -> LearnedEdgeScorer:
    artifact = LearnedModelArtifact.from_path(path)
    if artifact.feature_names != expected_names:
        raise ValueError("learned model feature_names do not match runtime feature_names")
    return LearnedEdgeScorer(artifact)


class LearnedPredictor:
    """
    Score every ordered node pair with a logistic model and keep the best edges.

    Samples with a readable image use geometry plus image evidence. Samples without one
    (no image path, missing file, SVG) fall back to the geometry-only model.

    Passing only `model_path` selects that geometry-only model for every sample.
    """

    name = "learned"
    description = "Learned pairwise edge baseline using geometric features and image evidence"

    def __init__(
        self,
        model_path: str | Path | None = None,
        image_model_path: str | Path | None = None,
    ) -> None:
        if model_path is None:
            model_path = Path(__file__).with_name("learned_model.json")
            if image_model_path is None:
                image_model_path = Path(__file__).with_name("learned_image_model.json")

        self._scorer = _load_scorer(model_path, feature_names())
        self._image_scorer = (
            _load_scorer(image_model_path, feature_names() + image_feature_names())
            if image_model_path is not None
            else None
        )

    def predict(self, sample: Any) -> dict[str, Any]:
        nodes = _sample_nodes(sample)
        gray = None
        if self._image_scorer is not None:
            gray = load_gray(_sample_field(sample, "image_path"))
        return {
            "nodes": nodes,
            "edges": self.predict_edges(nodes, gray, image_size=_sample_image_size(sample)),
        }

    def predict_edges(
        self,
        nodes: list[dict[str, Any]],
        gray: np.ndarray | None,
        *,
        image_size: tuple[float, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Edges between nodes, read from a grayscale image (dark on light) when there is one."""
        if self._image_scorer is None:
            gray = None
        image_width, image_height = image_size or _sample_image_size({"nodes": nodes})
        scorer = self._scorer if gray is None else self._image_scorer
        image_features = None if gray is None else read_connectors(gray, nodes)

        scored_edges: list[tuple[float, str, str]] = []

        for src in nodes:
            local_scores: list[tuple[float, str, str]] = []

            for dst in nodes:
                if str(src["id"]) == str(dst["id"]):
                    continue

                evidence = None
                if image_features is not None:
                    evidence = image_features[(str(src["id"]), str(dst["id"]))]
                    if evidence[0] == 0.0:  # nothing drawn between the two boxes
                        continue

                feats = extract_pair_features(
                    source_node=src,
                    target_node=dst,
                    image_width=image_width,
                    image_height=image_height,
                    candidate_nodes=nodes,
                )
                if evidence is not None:
                    feats += evidence
                score = scorer.score(feats)
                local_scores.append((score, str(src["id"]), str(dst["id"])))

            local_scores.sort(key=lambda row: row[0], reverse=True)

            kept = 0
            for score, src_id, dst_id in local_scores:
                if score < scorer.threshold:
                    continue
                if kept >= scorer.top_k:
                    break
                scored_edges.append((score, src_id, dst_id))
                kept += 1

        return _dedupe_edges(
            [{"from": src_id, "to": dst_id} for _score, src_id, dst_id in scored_edges]
        )
