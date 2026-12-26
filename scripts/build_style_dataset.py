"""Redraw generated diagrams with other lines, arrowheads and shapes.

The bundled generators only draw straight, solid arrows between rectangles. This writes a Phase-3
dataset with the same graphs in more styles, for training and for regression checks.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from diagram2code.datasets.loader import load_dataset
from diagram2code.datasets.realworld_like import build_realworld_like_dataset
from diagram2code.datasets.synthflow import build_synthflow_dataset

GENERATORS = {
    "synthflow": build_synthflow_dataset,
    "realworld-like": build_realworld_like_dataset,
}
STYLES = {
    "straight-filled": ("straight", "filled"),
    "elbow-filled": ("elbow", "filled"),
    "elbow-open": ("elbow", "open"),
    "curve-filled": ("curve", "filled"),
    "straight-hollow": ("straight", "hollow"),
    "straight-open": ("straight", "open"),
}
FILLS = {"diamond": "#fff2cc", "oval": "#dae8fc", "box": "#d5e8d4"}
ZOOM = 3  # drawn this much larger, then reduced

Point = tuple[float, float]


def _border(box, shape: str, middle: Point, u: Point) -> Point:
    """Where a line from the middle in direction u leaves a shape."""
    w, h = box[2] / 2, box[3] / 2
    ax, ay = abs(u[0]), abs(u[1])
    if shape == "diamond":
        t = 1 / (ax / w + ay / h)
    elif shape == "oval":
        t = 1 / math.hypot(ax / w, ay / h)
    else:
        t = min(w / ax if ax else 1e9, h / ay if ay else 1e9)
    return middle[0] + u[0] * t, middle[1] + u[1] * t


def _path(a, b, shapes: tuple[str, str], style: str) -> list[Point]:
    p = (a[0] + a[2] / 2, a[1] + a[3] / 2)
    q = (b[0] + b[2] / 2, b[1] + b[3] / 2)
    dx, dy = q[0] - p[0], q[1] - p[1]
    if style == "straight" or min(abs(dx), abs(dy)) <= 8:
        length = math.hypot(dx, dy)
        u = (dx / length, dy / length)
        return [_border(a, shapes[0], p, u), _border(b, shapes[1], q, (-u[0], -u[1]))]
    room_x = max(b[0] - a[0] - a[2], a[0] - b[0] - b[2])
    room_y = max(b[1] - a[1] - a[3], a[1] - b[1] - b[3])
    if room_x >= room_y:
        start = (p[0] + math.copysign(a[2] / 2, dx), p[1])
        end = (q[0] - math.copysign(b[2] / 2, dx), q[1])
        middle = (start[0] + end[0]) / 2
        points = [start, (middle, start[1]), (middle, end[1]), end]
    else:
        start = (p[0], p[1] + math.copysign(a[3] / 2, dy))
        end = (q[0], q[1] - math.copysign(b[3] / 2, dy))
        middle = (start[1] + end[1]) / 2
        points = [start, (start[0], middle), (end[0], middle), end]
    if style == "elbow":
        return points
    curve = []
    for i in range(41):
        t = i / 40
        weights = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3)
        curve.append(tuple(sum(w * points[k][j] for k, w in enumerate(weights)) for j in (0, 1)))
    return curve


def render(
    graph: dict,
    size: tuple[int, int],
    style: str,
    head: str,
    *,
    width: float = 2,
    head_length: float = 10,
    head_angle: float = math.pi / 6,
    color: str = "#000",
    filled: bool = False,
) -> Image.Image:
    boxes = {node["id"]: node["bbox"] for node in graph["nodes"]}
    leaving = Counter(edge["source"] for edge in graph["edges"])
    arriving = Counter(edge["target"] for edge in graph["edges"])

    def shape_of(i: str) -> str:
        if leaving[i] > 1:
            return "diamond"
        return "box" if arriving[i] and leaving[i] else "oval"

    shapes = {i: shape_of(i) for i in boxes}
    image = Image.new("RGB", (size[0] * ZOOM, size[1] * ZOOM), "white")
    draw = ImageDraw.Draw(image)
    stroke = max(1, round(width * ZOOM))

    def scaled(points: list[Point]) -> list[Point]:
        return [(x * ZOOM, y * ZOOM) for x, y in points]

    for edge in graph["edges"]:
        a, b = edge["source"], edge["target"]
        path = _path(boxes[a], boxes[b], (shapes[a], shapes[b]), style)
        tip = path[-1]
        near = min(8, math.dist(path[0], tip))
        before = next((p for p in reversed(path[:-1]) if math.dist(p, tip) >= near), path[0])
        length = math.dist(tip, before)
        u = ((tip[0] - before[0]) / length, (tip[1] - before[1]) / length)
        angle = math.atan2(u[1], u[0])
        wings = [
            (
                tip[0] - head_length * math.cos(angle + turn),
                tip[1] - head_length * math.sin(angle + turn),
            )
            for turn in (-head_angle, head_angle)
        ]
        share = {"open": 0.0, "hollow": 0.98 * math.cos(head_angle), "filled": 0.6}[head]
        back = head_length * share
        line = [p for p in path[:-1] if math.dist(p, tip) > back or p == path[0]]
        line.append((tip[0] - u[0] * back, tip[1] - u[1] * back))
        draw.line(scaled(line), fill=color, width=stroke, joint="curve")
        if head == "open":
            for wing in wings:
                draw.line(scaled([tip, wing]), fill=color, width=stroke)
        elif head == "hollow":
            draw.polygon(scaled([tip, *wings]), fill="white")
            outline = scaled([tip, *wings, tip, wings[0]])
            draw.line(outline, fill=color, width=stroke, joint="curve")
        else:
            draw.polygon(scaled([tip, *wings]), fill=color)

    for i, (x, y, w, h) in boxes.items():
        fill = FILLS[shapes[i]] if filled else None
        corners = scaled([(x, y), (x + w, y + h)])
        if shapes[i] == "diamond":
            points = scaled(
                [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)]
            )
            if fill:
                draw.polygon(points, fill=fill)
            draw.line(points + points[:2], fill=color, width=stroke, joint="curve")
        elif shapes[i] == "oval":
            draw.ellipse(corners, outline=color, width=stroke, fill=fill)
        else:
            draw.rectangle(corners, outline=color, width=stroke, fill=fill)
    return image.resize(size, Image.LANCZOS)


def _random_look(rng: random.Random, head: str) -> dict:
    width = rng.uniform(3, 6) if rng.random() < 0.3 else rng.uniform(1, 3)
    length = rng.uniform(12, 24) if head == "hollow" else rng.uniform(8, 14)
    return {
        "width": width,
        "head_length": max(length, (4.5 if head == "hollow" else 3.2) * width),
        "head_angle": math.radians(rng.uniform(20, 32)),
        "color": rng.choice(["#000", "#000", "#333", "#777", "#999", "#1f4e79"]),
    }


def build(out: Path, plan: dict[str, tuple[list[int], int]], original_only: set[int]) -> None:
    """`plan` maps a split to (seeds, samples per generator and seed)."""
    if out.exists():
        raise SystemExit(f"{out} already exists")
    (out / "images").mkdir(parents=True)
    (out / "graphs").mkdir()
    rng = random.Random(5)
    splits: dict[str, list[str]] = {split: [] for split in plan}

    def put(split: str, name: str, image: Image.Image, graph: dict) -> None:
        image.save(out / "images" / f"{name}.png")
        (out / "graphs" / f"{name}.json").write_text(json.dumps(graph), encoding="utf-8")
        splits[split].append(name)

    with tempfile.TemporaryDirectory() as scratch:
        for split, (seeds, count) in plan.items():
            inner = "train" if split == "train" else "test"
            for generator, make in GENERATORS.items():
                for seed in seeds:
                    root = Path(scratch) / f"{generator}_{seed}_{inner}"
                    make(out=root, split=inner, num_samples=count, seed=seed)
                    for sample in load_dataset(root).samples(inner):
                        graph = sample.load_graph_json()
                        image = Image.open(sample.image_path).convert("RGB")
                        name = f"{generator[:5]}{seed}-{sample.sample_id}"
                        put(split, f"g-original_{name}", image, graph)
                        if seed in original_only:
                            continue
                        for style, (line, head) in STYLES.items():
                            if split == "train":
                                look = _random_look(rng, head)
                            else:
                                look = {"head_length": 18 if head == "hollow" else 10}
                            look["filled"] = rng.random() < 0.5
                            drawn = render(graph, image.size, line, head, **look)
                            put(split, f"g-{style}_{name}", drawn, graph)

    index = {"schema_version": "1.0", "name": "styles", "version": "1", "splits": splits}
    (out / "dataset.json").write_text(json.dumps(index), encoding="utf-8")
    print({split: len(names) for split, names in splits.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    more = [11, 12, 13, 14]
    build(args.out, {"train": ([0, *more], 128), "val": ([101, 102], 32)}, set(more))


if __name__ == "__main__":
    main()
