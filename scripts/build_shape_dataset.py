"""Draw charts with every flowchart symbol the app knows, as a Phase-3 dataset.

Half of the pictures look like the export of a drawing program, with colours. The other half are
sketched like those of `build_sketch_dataset.py`. The symbol of every node is written to `shapes/`,
next to the graphs, so that the graphs keep the frozen Phase-3 format.
"""

from __future__ import annotations

import argparse
import colorsys
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
from build_sketch_dataset import (
    FONTS,
    WORDS,
    Pen,
    _arrow,
    _bend,
    _resample,
    _route,
    photograph,
    plan,
)

Line = np.ndarray


def _arc(cx: float, cy: float, rx: float, ry: float, start: float, end: float) -> Line:
    """Part of an ellipse. Angles in degrees, clockwise from the right."""
    angle = np.radians(np.linspace(start, end, 40))
    return np.stack([cx + rx * np.cos(angle), cy + ry * np.sin(angle)], axis=1)


def _closed(*parts) -> Line:
    points = np.concatenate([np.atleast_2d(np.asarray(part, float)) for part in parts])
    return np.concatenate([points, points[:1]])


def symbol(shape: str, w: float, h: float) -> list[Line]:
    """Strokes of a symbol in a box from (0, 0) to (w, h). The first one is its outline."""
    box = _closed((0, 0), (w, 0), (w, h), (0, h))
    slant = min(0.25 * h, 0.2 * w)
    if shape == "process":
        return [box]
    if shape == "round":
        r = 0.25 * min(w, h)
        return [_rounded(w, h, r)]
    if shape == "terminator":
        return [_rounded(w, h, 0.5 * min(w, h))]
    if shape in ("oval", "circle", "sum", "or"):
        ring = _arc(w / 2, h / 2, w / 2, h / 2, 0, 360)
        if shape == "sum":
            k = math.sqrt(0.125)
            a, b = (0.5 - k), (0.5 + k)
            return [ring, *(_pts((a * w, y0 * h), (b * w, y1 * h)) for y0, y1 in ((a, b), (b, a)))]
        if shape == "or":
            return [ring, _pts((0, h / 2), (w, h / 2)), _pts((w / 2, 0), (w / 2, h))]
        return [ring]
    if shape in ("decision", "sort"):
        diamond = _closed((w / 2, 0), (w, h / 2), (w / 2, h), (0, h / 2))
        return [diamond, _pts((0, h / 2), (w, h / 2))] if shape == "sort" else [diamond]
    if shape == "data":
        return [_closed((slant, 0), (w, 0), (w - slant, h), (0, h))]
    if shape == "subroutine":
        s = 0.1 * w
        return [box, _pts((s, 0), (s, h)), _pts((w - s, 0), (w - s, h))]
    if shape == "preparation":
        return [
            _closed((slant, 0), (w - slant, 0), (w, h / 2), (w - slant, h), (slant, h), (0, h / 2))
        ]
    if shape == "manual":
        return [_closed((0, 0), (w, 0), (w - slant, h), (slant, h))]
    if shape == "input":
        return [_closed((0, 0.35 * h), (w, 0), (w, h), (0, h))]
    if shape == "display":
        r = min(0.25 * h, 0.2 * w)
        return [_closed((slant, 0), _arc(w - r, h / 2, r, h / 2, -90, 90), (slant, h), (0, h / 2))]
    if shape == "delay":
        r = min(h / 2, w / 2)
        return [_closed((0, 0), _arc(w - r, h / 2, r, h / 2, -90, 90), (0, h))]
    if shape == "document":
        return [_sheet(0, 0, w, h)]
    if shape == "documents":
        s = 0.12 * h
        back = [
            _pts(
                (k * s, (3 - k) * s),
                (k * s, (2 - k) * s),
                (w - (2 - k) * s, (2 - k) * s),
                (w - (2 - k) * s, h - (k + 0.6) * s),
            )
            for k in (1, 2)
        ]
        return [_sheet(0, 2 * s, w - 2 * s, h - 2 * s), *back]
    if shape == "database":
        r = min(0.14 * h, 0.14 * w)
        return [
            _closed(_arc(w / 2, r, w / 2, r, 180, 360), _arc(w / 2, h - r, w / 2, r, 0, 180)),
            _arc(w / 2, r, w / 2, r, 180, 0),
        ]
    if shape == "disk":
        r = min(0.12 * w, 0.2 * h)
        return [
            _closed(_arc(w - r, h / 2, r, h / 2, -90, 90), _arc(r, h / 2, r, h / 2, 90, 270)),
            _arc(w - r, h / 2, r, h / 2, 90, 270),
        ]
    if shape == "store":
        r = min(0.12 * w, 0.25 * h)
        return [
            _closed((r, 0), _arc(w, h / 2, r, h / 2, 270, 90), _arc(r, h / 2, r, h / 2, 90, 270))
        ]
    if shape == "memory":
        a, b = 0.12 * w, 0.18 * h
        return [box, _pts((a, 0), (a, h)), _pts((0, b), (w, b))]
    if shape == "card":
        c = 0.25 * min(w, h)
        return [_closed((c, 0), (w, 0), (w, h), (0, h), (0, c))]
    if shape == "tape":
        t = np.linspace(0, 1, 40)
        wave = 0.09 * h * np.sin(2 * math.pi * t)
        top = np.stack([w * t, 0.09 * h + wave], axis=1)
        return [_closed(top, (top + (0, 0.82 * h))[::-1])]
    if shape == "collate":
        return [_closed((0, 0), (w, 0), (0, h), (w, h))]
    if shape == "merge":
        return [_closed((0, 0), (w, 0), (w / 2, h))]
    if shape == "extract":
        return [_closed((w / 2, 0), (w, h), (0, h))]
    if shape == "offpage":
        return [_closed((0, 0), (w, 0), (w, 0.6 * h), (w / 2, h), (0, 0.6 * h))]
    c = 0.25 * min(w, h)
    if shape == "loop_start":
        return [_closed((c, 0), (w - c, 0), (w, c), (w, h), (0, h), (0, c))]
    if shape == "loop_end":
        return [_closed((0, 0), (w, 0), (w, h - c), (w - c, h), (c, h), (0, h - c))]
    raise ValueError(f"unknown shape: {shape}")


def _pts(*points) -> Line:
    return np.array(points, float)


def _rounded(w: float, h: float, r: float) -> Line:
    corners = ((w - r, r, -90), (w - r, h - r, 0), (r, h - r, 90), (r, r, 180))
    return _closed(*(_arc(x, y, r, r, a, a + 90) for x, y, a in corners))


def _sheet(x: float, y: float, w: float, h: float) -> Line:
    """A page with one wave along the bottom."""
    t = np.linspace(1, 0, 40)
    wave = 0.09 * h * np.sin(2 * math.pi * t)
    bottom = np.stack([x + w * t, y + 0.91 * h + wave], axis=1)
    return _closed((x, y), (x + w, y), bottom)


SHAPES = (
    "process round terminator oval circle decision data subroutine preparation manual input "
    "display document documents database disk store memory delay card tape sort collate merge "
    "extract offpage sum or loop_start loop_end"
).split()
SMALL = ("circle", "sum", "or", "collate", "merge", "extract", "sort", "offpage")
COMMON = ("process", "process", "round", "terminator", "oval", "decision", "data", "document")


def _color(rng: random.Random, light: tuple[float, float], full: tuple[float, float]) -> tuple:
    """A random colour as blue, green, red."""
    rgb = colorsys.hls_to_rgb(rng.random(), rng.uniform(*light), rng.uniform(*full))
    return tuple(255.0 * v for v in rgb[::-1])


def chart(seed: int, by_hand: bool) -> tuple[np.ndarray, dict, dict[str, str]]:
    """(picture, reference graph, shape of every node)."""
    rng = random.Random(seed)
    nodes, edges = plan(rng)
    rows = 1 + max(row for _, _, row in nodes.values())
    cell_w, cell_h = rng.uniform(200, 300), rng.uniform(125, 190)
    size = (int(cell_h * rows + 110), int(cell_w * 3 + 110))
    ink = np.zeros(size, np.uint8)
    pen = Pen(ink, rng)
    if not by_hand:
        pen.width, pen.shake, pen.sloppy = rng.choice((1, 2, 2, 3)), 0.0, 0.0
    pen_color = rng.choice(((0, 0, 0), (40, 40, 40), _color(rng, (0.2, 0.45), (0.3, 0.9))))
    filled = not by_hand and rng.random() < 0.7
    one_fill = _color(rng, (0.82, 0.95), (0.4, 1.0)) if rng.random() < 0.3 else None
    page = np.full((*size, 3), 255.0, np.float32)
    font, height = rng.choice(FONTS), rng.uniform(12, 20)
    fill_w, fill_h = rng.uniform(0.5, 0.68), rng.uniform(0.42, 0.6)

    boxes, outlines, shapes = {}, {}, {}
    for i, (planned, column, row) in nodes.items():
        shape = planned if planned in ("diamond",) else rng.choice((*SHAPES, *COMMON))
        shape = "decision" if shape == "diamond" else shape
        w = cell_w * fill_w * rng.uniform(0.85, 1.15)
        h = cell_h * fill_h * rng.uniform(0.85, 1.15)
        if shape in SMALL:
            h = min(1.15 * h, 0.72 * cell_h)
            w = h * (1.0 if shape in ("circle", "sum", "or") else rng.uniform(0.9, 1.3))
        elif shape == "decision":
            w, h = min(1.1 * w, 0.8 * cell_w), min(1.25 * h, 0.76 * cell_h)
        x = 55 + (column + 0.5) * cell_w - w / 2
        y = 55 + (row + 0.5) * cell_h - h / 2
        strokes = [line + (x, y) for line in symbol(shape, w, h)]
        if filled and rng.random() < 0.85:
            fill = one_fill or _color(rng, (0.7, 0.95), (0.3, 1.0))
            cv2.fillPoly(page, [np.rint(strokes[0] * 16).astype(np.int32)], fill, cv2.LINE_AA, 4)
        for line in strokes:
            pen.stroke(line)
        boxes[i], outlines[i], shapes[str(i)] = (x, y, w, h), strokes[0], shape
        if by_hand and rng.random() < 0.7:
            _scribble(pen, shape, boxes[i])
        elif rng.random() < 0.92:
            _write(pen, shape, boxes[i], height, font)

    head = rng.choice(("open", "filled", "filled", "hollow") if not by_hand else ("open", "filled"))
    curved = rng.random() < 0.35
    for a, b, label in edges:
        path = np.asarray(_route(boxes[a], boxes[b], rng), float)
        if not by_hand:
            path = _touching(path, boxes[a], boxes[b])
        path = _bend(path, rng) if curved else path
        _arrow(pen, path, head, rng.uniform(10, 16), False)
        if label:
            pen.write(label, _resample(path, 8.0)[:4][-1] + (16, -10), 0.85 * height, font)

    if by_hand:
        picture, matrix = photograph(ink, rng)
    else:
        cover = (ink.astype(np.float32) / 255)[:, :, None]
        picture = np.rint(page * (1 - cover) + np.array(pen_color, np.float32) * cover)
        picture, matrix = picture.astype(np.uint8), np.eye(3)
    found = []
    for i, points in outlines.items():
        seen = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix.astype(float))[:, 0]
        (x0, y0), (x1, y1) = np.rint(seen.min(0)), np.rint(seen.max(0))
        if shapes[str(i)] == "documents":  # the sheets behind stick out
            extra = 0.24 * boxes[i][3]
            y0, x1 = round(y0 - extra), round(x1 + extra)
        found.append({"id": str(i), "bbox": [int(v) for v in (x0, y0, x1 - x0, y1 - y0)]})
    arrows = [{"source": str(a), "target": str(b)} for a, b, _ in edges]
    return picture, {"nodes": found, "edges": arrows}, shapes


def _touching(path: Line, a, b) -> Line:
    """Ends moved onto the boxes: programs leave no gaps."""
    path = path.copy()
    for end, (x, y, w, h) in ((0, a), (-1, b)):
        path[end] = np.clip(path[end], (x, y), (x + w, y + h))
    return path


def _write(pen: Pen, shape: str, box, height: float, font: int) -> None:
    x, y, w, h = box
    rng = pen.rng
    if shape in ("sum", "or", "sort", "collate"):
        return
    room = w * (0.45 if shape in SMALL else 0.6 if shape == "decision" else 0.75)
    word = rng.choice(WORDS)
    for more in rng.sample(WORDS, 2):
        longer = f"{word} {more}"
        if cv2.getTextSize(longer, font, height / 21.0, 1)[0][0] < room:
            word = longer
    wide = cv2.getTextSize(word, font, height / 21.0, 1)[0][0]
    if wide > room:
        word = rng.choice("ABCP123")
    down = {"merge": 0.32, "extract": 0.68, "input": 0.62, "offpage": 0.4}.get(shape, 0.5)
    pen.write(word, (x + w / 2, y + down * h), height, font)


def _scribble(pen: Pen, shape: str, box) -> None:
    """Something like quick handwriting: lines of joined loops that may touch the outline."""
    x, y, w, h = box
    rng = pen.rng
    if shape in ("sum", "or", "sort", "collate"):
        return
    narrow = {"decision": 0.55, "merge": 0.4, "extract": 0.4, "circle": 0.6}.get(shape, 0.85)
    middle = {"merge": 0.3, "extract": 0.7, "input": 0.6, "offpage": 0.4}.get(shape, 0.5)
    lines = rng.choice((1, 1, 2, 2, 3) if narrow > 0.6 else (1, 1, 2))
    tall = min(rng.uniform(0.45, 0.85) * h * (narrow if narrow < 0.7 else 0.9) / lines, 34.0)
    width, shake = pen.width, pen.shake
    pen.width, pen.shake = max(width - rng.choice((0, 1)), 1), 0.4 * shake
    for line in range(lines):
        long = w * narrow * rng.uniform(0.45, 1.08)
        at_x = x + w / 2 - long / 2 + rng.gauss(0, 0.03 * w)
        at_y = y + middle * h + (line - (lines - 1) / 2) * 1.15 * tall
        while long > 0.4 * tall:
            word = min(long, tall * rng.uniform(0.8, 4.0))
            letters = max(int(word / (0.42 * tall)), 1)
            stroke = []
            for k in range(letters * 4 + 1):
                up = rng.choice((0.25, 0.3, 0.5)) if k % 4 == 1 else 0.0
                down = rng.choice((0.2, 0.25, 0.45)) if k % 4 == 3 else 0.0
                stroke.append(
                    (
                        at_x + word * k / (letters * 4) + rng.gauss(0, 0.09 * tall),
                        at_y - (up - down) * tall + rng.gauss(0, 0.05 * tall),
                    )
                )
            pen.stroke(stroke)
            if rng.random() < 0.35:  # a letter with a closed loop
                r = rng.uniform(0.12, 0.2) * tall
                cx, cy = at_x + rng.random() * word, at_y + rng.gauss(0, 0.1 * tall)
                pen.stroke(_arc(cx, cy, r, 1.2 * r, 0, 360))
            at_x, long = at_x + word + 0.35 * tall, long - word - 0.35 * tall
    pen.width, pen.shake = width, shake


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1200)
    parser.add_argument("--val", type=int, default=200)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists")
    for folder in ("images", "graphs", "shapes"):
        (args.out / folder).mkdir(parents=True)
    splits: dict[str, list[str]] = {}
    for split, count, first in (("train", args.train, 0), ("val", args.val, 1_000_000)):
        splits[split] = []
        for seed in range(first, first + count):
            by_hand = seed % 2 == 1
            name = f"shapes_{'hand' if by_hand else 'clean'}_{seed:07d}"
            picture, graph, shapes = chart(seed, by_hand)
            kind = "jpg" if by_hand else "png"
            cv2.imencode(f".{kind}", picture)[1].tofile(args.out / "images" / f"{name}.{kind}")
            for folder, content in (("graphs", graph), ("shapes", shapes)):
                path = args.out / folder / f"{name}.json"
                path.write_text(json.dumps(content), encoding="utf-8")
            splits[split].append(name)
    index = {"schema_version": "1.0", "name": "shapes", "version": "1", "splits": splits}
    (args.out / "dataset.json").write_text(json.dumps(index), encoding="utf-8")
    print({split: len(names) for split, names in splits.items()})


if __name__ == "__main__":
    main()
