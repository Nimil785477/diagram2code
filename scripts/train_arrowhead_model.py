"""Fit the arrowhead model used by the learned predictor.

Line ends are taken from connectors that join a few boxes, where the reference edges leave no
doubt which ends are targets. The model is a small two-layer network on the ink around the line.
"""

from __future__ import annotations

import argparse
import json
import random
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from diagram2code.datasets.loader import load_dataset
from diagram2code.predictors.arrowhead import (
    LENGTH,
    REACH,
    depth_inside,
    fill_hollow_heads,
    line_strip,
    logit,
)
from diagram2code.predictors.connector_trace import ConnectorTracer
from diagram2code.predictors.image_evidence import load_gray, reading_scale
from diagram2code.vision.preprocess import fine_ink

MAX_ENDS = 6  # connectors with more ends are too tangled to label
ZOOM = (0.7, 1.5)  # each picture is also read at one random size in this range


def line_ends(sample) -> list[tuple[np.ndarray, int, int]]:
    """(strip, how far the head may sit inside the box, 1 for a target end) for one picture."""
    graph = sample.load_graph_json()
    gray = load_gray(sample.image_path)
    if gray is None:
        raise ValueError(f"cannot read {sample.image_path}")
    edges = {(str(e["source"]), str(e["target"])) for e in graph["edges"]}
    ids = [str(node["id"]) for node in graph["nodes"]]
    scale = reading_scale(gray, graph["nodes"])
    rng = random.Random(zlib.crc32(str(sample.sample_id).encode()))

    found = []
    for zoom in (scale, scale * rng.uniform(*ZOOM)):
        smooth = cv2.INTER_AREA if zoom < 1 else cv2.INTER_CUBIC
        ink = fine_ink(cv2.resize(gray, None, fx=zoom, fy=zoom, interpolation=smooth))
        boxes = [tuple(float(v) * zoom for v in node["bbox"]) for node in graph["nodes"]]
        fill_hollow_heads(ink, boxes)
        tracer = ConnectorTracer(ink, boxes, read_heads=False)
        by_component: dict[int, list] = {}
        for port in tracer.ports:
            by_component.setdefault(port.component, []).append(port)
        for ports in by_component.values():
            joined = {ids[port.box] for port in ports}
            if len(joined) < 2 or len(ports) > MAX_ENDS:
                continue
            for port in ports:
                here = ids[port.box]
                arrives = any((other, here) in edges for other in joined)
                leaves = any((here, other) in edges for other in joined)
                if arrives == leaves:
                    continue
                outward = tracer.heading(port.box, port.point, port.component)
                strip = (2 * line_strip(ink, port.point, outward)).astype(np.uint8)
                found.append((strip, depth_inside(boxes[port.box], port.point), int(arrives)))
    return found


def _windows(strips: np.ndarray, shift: np.ndarray) -> np.ndarray:
    rows = REACH - shift[:, None] + np.arange(LENGTH)[None, :]
    picked = strips[np.arange(len(strips))[:, None], rows]
    return picked.reshape(len(strips), -1).astype(np.float32) / 2.0


def best_match(layers, strips, depths) -> tuple[np.ndarray, np.ndarray]:
    """Best score of every line end over all allowed positions, and where it is."""
    score = np.full(len(strips), -np.inf, np.float32)
    where = np.zeros(len(strips), int)
    for shift in range(REACH + 1):
        allowed = np.flatnonzero(depths >= shift)
        if not len(allowed):
            break
        value = logit(layers, _windows(strips[allowed], np.full(len(allowed), shift)))
        better = value > score[allowed]
        score[allowed[better]] = value[better]
        where[allowed[better]] = shift
    return score, where


def _start(inputs: int, hidden: int, rng) -> list[np.ndarray]:
    layers = [rng.normal(0, 0.08, (inputs, hidden)), np.zeros(hidden)]
    layers += [rng.normal(0, 0.4, hidden), np.zeros(1)]
    return [layer.astype(np.float32) for layer in layers]


def _descend(layers, x, y, *, epochs: int, rng, l2=1e-4, rate=0.004) -> list[np.ndarray]:
    """Logistic loss, Adam, falling learning rate."""
    layers = list(layers)
    first, second = [0 * v for v in layers], [0 * v for v in layers]
    step = 0
    for epoch in range(epochs):
        for batch in np.array_split(rng.permutation(len(x)), len(x) // 256 + 1):
            inputs = x[batch].astype(np.float32)
            raw = inputs @ layers[0] + layers[1]
            hidden = np.maximum(raw, 0.0)
            guess = 1 / (1 + np.exp(-np.clip(hidden @ layers[2] + layers[3], -30, 30)))
            error = ((guess - y[batch]) / len(batch)).astype(np.float32)
            back = np.outer(error, layers[2]) * (raw > 0)
            grads = [
                inputs.T @ back + l2 * layers[0],
                back.sum(0),
                hidden.T @ error + l2 * layers[2],
                np.array([error.sum()]),
            ]
            step += 1
            for i, grad in enumerate(grads):
                first[i] = 0.9 * first[i] + 0.1 * grad
                second[i] = 0.999 * second[i] + 0.001 * grad**2
                move = first[i] / (1 - 0.9**step)
                move = move / (np.sqrt(second[i] / (1 - 0.999**step)) + 1e-8)
                layers[i] = (layers[i] - rate * (1 - epoch / epochs) * move).astype(np.float32)
    return layers


def fit(strips, depths, target, *, hidden=12, rounds=4, epochs=6, seed=0) -> list[np.ndarray]:
    """
    Alternate between placing the model on every line end and refitting it.

    Every place where a source end looked like an arrowhead is kept as a counter-example.
    """
    rng = np.random.default_rng(seed)
    at_border = _windows(strips, np.zeros(len(strips), int))
    layers = _start(at_border.shape[1], hidden, rng)
    layers = _descend(layers, at_border, target, epochs=epochs, rng=rng)
    heads, tails = np.flatnonzero(target == 1), np.flatnonzero(target == 0)
    counter: list[np.ndarray] = []
    for _ in range(rounds):
        _, where = best_match(layers, strips, depths)
        counter.append(_windows(strips[tails], where[tails]))
        anywhere = _windows(strips[tails], rng.integers(0, depths[tails] + 1))
        x = np.concatenate([_windows(strips[heads], where[heads]), *counter, anywhere])
        y = np.zeros(len(x), np.float32)
        y[: len(heads)] = 1
        layers = _descend(layers, x, y, epochs=epochs, rng=rng)
    return layers


def save(layers: list[np.ndarray], path: Path) -> None:
    names = ("hidden_weights", "hidden_bias", "output_weights", "output_bias")
    values = [np.round(v.astype(float), 3).tolist() for v in (layers[0].T, *layers[1:])]
    lines = [f'"{n}": {json.dumps(v)}' for n, v in zip(names, values, strict=True)]
    text = "{\n" + ",\n".join(lines).replace("], [", "],\n[") + "\n}\n"
    path.write_text(text, encoding="utf-8")


def collect(roots: list[Path], split: str, every: int, jobs: int):
    samples = [s for root in roots for s in load_dataset(root).samples(split)[::every]]
    with ProcessPoolExecutor(jobs) as pool:
        ends = [e for part in pool.map(line_ends, samples, chunksize=8) for e in part]
    strips = np.stack([e[0] for e in ends])
    return strips, np.array([e[1] for e in ends]), np.array([e[2] for e in ends], np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", dest="datasets", action="append", required=True, type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--every", type=int, default=1, help="Use every Nth picture only.")
    parser.add_argument("--jobs", type=int, default=1, help="Pictures to read at the same time.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    strips, depths, target = collect(args.datasets, args.split, args.every, args.jobs)
    layers = fit(strips, depths, target, seed=args.seed)
    score, _ = best_match(layers, strips, depths)
    print(f"{len(target)} line ends, {((score > 0) == (target == 1)).mean():.3f} read correctly")
    save(layers, args.out)


if __name__ == "__main__":
    main()
