"""Fit the model that names flowchart symbols, on charts from `build_shape_dataset.py`.

Generated handwriting is not real handwriting, so photos from Diagram2code V8 can be added. Their
annotation only tells boxes, diamonds and ellipses apart. Any shape of that kind counts as right.
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from diagram2code.datasets.loader import load_dataset
from diagram2code.predictors.image_evidence import load_gray
from diagram2code.vision.node_model import views
from diagram2code.vision.shape_model import INPUTS, MARGIN, SIDE, logits

KINDS = {"box": ("process", "round"), "diamond": ("decision",), "ellipse": ("circle", "oval")}
SHIFT = 0.035  # how far a detected box may be off, as a part of its short side


def seen_shapes(copies: int, picture: tuple[Path, list, str]) -> np.ndarray:
    """Views of the nodes in one picture, in place and slightly off."""
    path, boxes, name = picture
    gray = load_gray(path)
    boxes = np.array(boxes, np.float32)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    seen = []
    for copy in range(copies):
        reach = np.minimum(SHIFT * boxes[:, 2:].min(axis=1, keepdims=True), 6) * (copy > 0)
        off = (boxes + reach * rng.normal(0, 1, boxes.shape)).astype(np.float32)
        seen.append(views(gray, off, SIDE, MARGIN))
    return np.concatenate(seen).astype(np.float16)


def generated(root: Path, split: str) -> tuple[list, list[list[tuple[str, ...]]]]:
    pictures, answers = [], []
    for sample in load_dataset(root).samples(split):
        nodes = sample.load_graph_json()["nodes"]
        shapes = Path(sample.graph_path).parents[1] / "shapes" / f"{sample.sample_id}.json"
        named = json.loads(shapes.read_text(encoding="utf-8"))
        pictures.append((sample.image_path, [n["bbox"] for n in nodes], str(sample.sample_id)))
        answers.append([(named[n["id"]],) for n in nodes])
    return pictures, answers


def photographed(root: Path, split: str) -> tuple[list, list[list[tuple[str, ...]]]]:
    """Pages from Diagram2code V8. Only its paper pages have a clear licence, CC BY 4.0."""
    pictures, answers = [], []
    with open(root / "pairs.csv", encoding="utf-8", newline="") as table:
        rows = [r for r in csv.DictReader(table) if (r["split"], r["category"]) == (split, "paper")]
    for row in rows:
        nodes = json.loads((root / row["original_graph"]).read_text(encoding="utf-8"))["nodes"]
        drawn = json.loads((root / row["routes"]).read_text(encoding="utf-8"))["nodes"]
        pictures.append((root / row["original"], [n["bbox"] for n in nodes], row["id"]))
        answers.append([KINDS[drawn[n["id"]]["shape"]] for n in nodes])
    return pictures, answers


def collect(found, copies: int, jobs: int) -> tuple[np.ndarray, list[tuple[str, ...]]]:
    pictures, answers = found
    with ProcessPoolExecutor(jobs) as pool:
        parts = list(pool.map(partial(seen_shapes, copies), pictures, chunksize=8))
    return np.concatenate(parts), [a for page in answers for a in page * copies]


def fit(x, right, *, hidden: int, epochs: int, seed: int) -> list[np.ndarray]:
    """
    Softmax loss, Adam with weight decay, falling learning rate.

    `right` marks all shapes that are a correct answer for each example.
    """
    rng = np.random.default_rng(seed)
    count = right.shape[1]
    layers = [
        rng.normal(0, 0.05, (INPUTS, hidden)).astype(np.float32),
        np.zeros(hidden, np.float32),
        rng.normal(0, 0.15, (hidden, count)).astype(np.float32),
        np.zeros(count, np.float32),
    ]
    first, second = [0 * v for v in layers], [0 * v for v in layers]
    step = 0
    for epoch in range(epochs):
        rate = 0.003 * (1 - epoch / epochs)
        for batch in np.array_split(rng.permutation(len(x)), len(x) // 256 + 1):
            inputs = x[batch].astype(np.float32)
            raw = inputs @ layers[0] + layers[1]
            active = np.maximum(raw, 0.0)
            score = active @ layers[2] + layers[3]
            guess = np.exp(score - score.max(axis=1, keepdims=True))
            good = guess * right[batch]
            error = guess / guess.sum(axis=1, keepdims=True)
            error = (error - good / good.sum(axis=1, keepdims=True)) / len(batch)
            back = (error @ layers[2].T) * (raw > 0)
            grads = [inputs.T @ back, back.sum(axis=0), active.T @ error, error.sum(axis=0)]
            step += 1
            for i, grad in enumerate(grads):
                first[i] = 0.9 * first[i] + 0.1 * grad
                second[i] = 0.999 * second[i] + 0.001 * grad**2
                move = first[i] / (1 - 0.9**step)
                move = move / (np.sqrt(second[i] / (1 - 0.999**step)) + 1e-8)
                layers[i] = ((1 - 0.02 * rate) * layers[i] - rate * move).astype(np.float32)
    return layers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--photos", type=Path, help="Folder of Diagram2code V8.")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1, help="Pictures to read at the same time.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    x, answers = collect(generated(args.dataset, "train"), 3, args.jobs)
    shapes = sorted({a[0] for a in answers})
    if args.photos:
        more = collect(photographed(args.photos, "train"), 6, args.jobs)
        x, answers = np.concatenate([x, more[0]]), answers + more[1]
    right = np.array([[shape in answer for shape in shapes] for answer in answers], np.float32)
    layers = fit(x, right, hidden=args.hidden, epochs=args.epochs, seed=args.seed)

    checks = [("generated", generated(args.dataset, "val"))]
    checks += [("photographed", photographed(args.photos, "val"))] if args.photos else []
    for name, found in checks:
        x, answers = collect(found, 2, args.jobs)
        guess = logits(layers, x.astype(np.float32)).argmax(axis=1)
        good = np.mean([shapes[g] in answer for g, answer in zip(guess, answers, strict=True)])
        print(f"{good:.3f} of {len(answers)} unseen {name} symbols named correctly")

    names = ("hidden_weights", "hidden_bias", "output_weights", "output_bias")
    values = [np.round(v.astype(float), 3).tolist() for v in (layers[0].T, *layers[1:])]
    lines = [f'"shapes": {json.dumps(shapes)}']
    lines += [f'"{n}": {json.dumps(v)}' for n, v in zip(names, values, strict=True)]
    text = "{\n" + ",\n".join(lines).replace("], [", "],\n[") + "\n}\n"
    args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
