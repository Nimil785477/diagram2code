"""Fit the model that tells nodes from other closed shapes.

Every candidate box that covers a reference node well is an example, boxes that do not are
counter-examples. After each round, the ones that fooled the model are added.
"""

from __future__ import annotations

import argparse
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from train_arrowhead_model import _descend, _start, save

from diagram2code.datasets.loader import load_dataset
from diagram2code.predictors.image_evidence import load_gray
from diagram2code.vision.node_model import INPUTS, candidates, logit, views

GOOD, BAD = 0.72, 0.5  # shared part of box and node. In between, a box is left out
MOST = {"good": 80, "near": 500, "far": 400}  # examples from one picture
FIRST = 250_000  # counter-examples in the first round
OTHER_SIZE = (-0.4, 1.3)  # how much larger nodes may be next to the picture, as a logarithm


def overlap(boxes: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Intersection over union of every box with every node."""
    low = np.maximum(boxes[:, None, :2], nodes[None, :, :2])
    high = np.minimum((boxes[:, :2] + boxes[:, 2:])[:, None], (nodes[:, :2] + nodes[:, 2:])[None])
    shared = np.clip(high - low, 0, None).prod(axis=2)
    return shared / (boxes[:, None, 2:].prod(axis=2) + nodes[None, :, 2:].prod(axis=2) - shared)


def examples(sample) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Views in 256 steps, shape and size, and 1 for a node, of boxes from one picture."""
    gray = load_gray(sample.image_path)
    if gray is None:
        raise ValueError(f"cannot read {sample.image_path}")
    nodes = np.array([node["bbox"] for node in sample.load_graph_json()["nodes"]], np.float32)
    boxes = candidates(gray)
    if not len(boxes) or not len(nodes):
        return np.zeros((0, INPUTS - 3), np.uint8), np.zeros((0, 3), np.float32), np.zeros(0)
    best = overlap(boxes, nodes).max(axis=1)
    rng = np.random.default_rng(zlib.crc32(str(sample.sample_id).encode()))
    groups = {"good": best >= GOOD, "near": (best < BAD) & (best > 0.05), "far": best <= 0.05}
    chosen = []
    for name, member in groups.items():
        index = np.flatnonzero(member)
        chosen.append(rng.choice(index, min(len(index), MOST[name]), replace=False))
    index = np.concatenate(chosen)
    seen = views(gray, boxes[index])
    # As if the picture showed fewer or more nodes: only their size next to it changes.
    size = seen[:, -2] + rng.uniform(*OTHER_SIZE)
    form = np.column_stack([seen[:, -3], size, size**2 / 2]).astype(np.float32)
    return np.rint(255 * seen[:, :-3]).astype(np.uint8), form, best[index] >= GOOD


def collect(samples: list, jobs: int) -> list[np.ndarray]:
    with ProcessPoolExecutor(jobs) as pool:
        parts = list(pool.map(examples, samples, chunksize=8))
    return [np.concatenate([part[i] for part in parts]) for i in range(3)]


def fit(pixels, form, good, *, hidden: int, rounds: int, seed: int) -> list[np.ndarray]:
    def inputs(index) -> np.ndarray:
        return np.hstack([pixels[index].astype(np.float32) / 255, form[index]])

    rng = np.random.default_rng(seed)
    nodes, others = np.flatnonzero(good), np.flatnonzero(~good)
    used = rng.choice(others, min(FIRST, len(others)), replace=False)
    for turn in range(rounds + 1):
        index = np.concatenate([nodes, used])
        rng = np.random.default_rng(seed + turn)
        layers = _start(INPUTS, hidden, rng)
        target = good[index].astype(np.float32)
        x = inputs(index).astype(np.float16)
        layers = _descend(layers, x, target, epochs=6 + 3 * turn, rng=rng, rate=0.002)
        score = np.concatenate(
            [
                logit(layers, inputs(part))
                for part in np.array_split(others, len(others) // 5000 + 1)
            ]
        )
        missed = (logit(layers, inputs(nodes)) <= 0).mean()
        print(f"round {turn}: {missed:.4f} of nodes missed, {(score > 0).mean():.4f} false")
        used = np.union1d(used, others[score > -2.5])
    return layers


def join(layers: list[np.ndarray], path: Path) -> list[np.ndarray]:
    """One network that gives the average of these layers and of a saved model."""
    data = json.loads(path.read_text(encoding="utf-8"))
    names = ("hidden_weights", "hidden_bias", "output_weights", "output_bias")
    old = [np.array(data[name], np.float32) for name in names]
    return [
        np.concatenate([old[0].T, layers[0]], axis=1),
        np.concatenate([old[1], layers[1]]),
        np.concatenate([old[2], layers[2]]) / 2,
        (old[3] + layers[3]) / 2,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", dest="datasets", action="append", required=True, type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--always", action="append", help="Name part of samples to use in full.")
    parser.add_argument("--every", type=int, default=1, help="Use every Nth other sample.")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--join", type=Path, help="Average the result with this saved model.")
    parser.add_argument("--jobs", type=int, default=1, help="Pictures to read at the same time.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    samples = []
    for root in args.datasets:
        found = load_dataset(root).samples(args.split)
        drawn = [s for s in found if any(name in str(s.sample_id) for name in args.always or ())]
        picked = {s.sample_id for s in drawn}
        rest = [s for s in found if s.sample_id not in picked]
        samples += [*drawn, *rest[:: args.every]]

    data = collect(samples, args.jobs)
    layers = fit(*data, hidden=args.hidden, rounds=args.rounds, seed=args.seed)
    save(join(layers, args.join) if args.join else layers, args.out)


if __name__ == "__main__":
    main()
