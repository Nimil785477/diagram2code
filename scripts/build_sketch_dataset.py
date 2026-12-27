"""Draw flowcharts the way people sketch them on paper, as a Phase-3 dataset.

Everything is drawn from scratch: wobbly lines, corners that do not meet, writing that touches the
outline, ruled and squared paper, shadows and tilted phone photos. No scanned material is used, so
the pictures carry no licence but that of this project.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

WORDS = (
    "start end open close check read write send order pay wait user file data login error retry "
    "save load print count sum total next stop list item price stock mail ship lamp plug bulb "
    "repair replace buy ready done valid input output sort find add drop queue test build deploy"
).split()
FONTS = (
    cv2.FONT_HERSHEY_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv2.FONT_HERSHEY_SCRIPT_COMPLEX,
    cv2.FONT_HERSHEY_PLAIN,
)
PENS = ((40, 40, 40), (30, 30, 30), (130, 60, 25), (150, 70, 40), (110, 110, 110), (50, 40, 160))
STEPS = ("box", "box", "box", "round", "round", "slanted", "oval")
SUB = 4  # fractional bits of drawing coordinates


class Pen:
    """Draws on a sheet with an unsteady hand."""

    def __init__(self, sheet: np.ndarray, rng: random.Random) -> None:
        self.sheet, self.rng = sheet, rng
        self.width = rng.choice((2, 2, 3, 3, 4, 5))
        self.shake = rng.uniform(0.3, 2.2)
        self.sloppy = rng.uniform(0.0, 1.0)  # how badly corners meet

    def stroke(self, points, *, dashed: bool = False) -> None:
        path = _resample(np.asarray(points, float), 6.0)
        count = len(path)
        knots = max(count // 9, 2)
        for axis in (0, 1):
            noise = [self.rng.gauss(0, self.shake) for _ in range(knots)]
            path[:, axis] += np.interp(np.linspace(0, 1, count), np.linspace(0, 1, knots), noise)
        pieces = [path[i : i + 4] for i in range(0, count, 6)] if dashed else [path]
        for piece in pieces:
            fixed = np.rint(piece * 2**SUB).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(self.sheet, [fixed], False, 255, self.width, cv2.LINE_AA, SUB)

    def corner(self, at, toward) -> np.ndarray:
        """A corner that is missed a little, short of it or beyond."""
        at, toward = np.asarray(at, float), np.asarray(toward, float)
        along = (at - toward) / max(np.linalg.norm(at - toward), 1.0)
        return at + along * self.rng.gauss(0, 5.0 * self.sloppy)

    def write(self, text: str, middle, height: float, font: int) -> None:
        scale = height / 21.0
        (wide, high), _ = cv2.getTextSize(text, font, scale, 1)
        thick = max(self.width - 1, 1)
        pad = int(high + 8)
        patch = np.zeros((high + 2 * pad, wide + 2 * pad), np.uint8)
        cv2.putText(patch, text, (pad, pad + high), font, scale, 255, thick, cv2.LINE_AA)
        slant, turn = self.rng.gauss(0.05, 0.12), self.rng.gauss(0, 0.03)
        x = middle[0] - patch.shape[1] / 2 + slant * patch.shape[0] / 2
        move = np.array([[1, -slant, x], [turn, 1, middle[1] - patch.shape[0] / 2]], np.float32)
        size = self.sheet.shape[1::-1]
        np.maximum(self.sheet, cv2.warpAffine(patch, move, size), out=self.sheet)


def _resample(points: np.ndarray, step: float) -> np.ndarray:
    lengths = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    at = np.linspace(0, lengths[-1], max(int(lengths[-1] / step), 2))
    return np.stack([np.interp(at, lengths, points[:, k]) for k in (0, 1)], axis=1)


def outline(shape: str, box) -> list[np.ndarray]:
    """Strokes of a shape. Each inner list is drawn without lifting the pen."""
    x, y, w, h = box
    if shape in ("oval", "circle"):
        angle = np.linspace(-0.3, 2 * math.pi - 0.2, 60)
        half = np.array([w / 2, h / 2])
        return [np.stack([np.cos(angle), np.sin(angle)], 1) * half + (x + w / 2, y + h / 2)]
    if shape == "round":
        r = 0.25 * min(w, h)
        turn = np.linspace(0, math.pi / 2, 8)
        arcs = []
        for k, middle in enumerate(
            ((x + w - r, y + r), (x + w - r, y + h - r), (x + r, y + h - r), (x + r, y + r))
        ):
            angle = turn + (k - 1) * math.pi / 2
            arcs.append(np.stack([np.cos(angle), np.sin(angle)], 1) * r + middle)
        return [np.concatenate([*arcs, arcs[0][:1]])]
    if shape == "diamond":
        corners = [(x + w / 2, y), (x + w, y + h / 2), (x + w / 2, y + h), (x, y + h / 2)]
    else:
        lean = 0.2 * h if shape == "slanted" else 0.0
        corners = [(x + lean, y), (x + w, y), (x + w - lean, y + h), (x, y + h)]
    corners = np.array(corners, float)
    return [np.stack([a, b]) for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)]


def plan(rng: random.Random) -> tuple[dict, list]:
    """Nodes as {id: (shape, column, row)} and edges as (source, target, label)."""
    nodes: dict[int, tuple[str, int, int]] = {}
    edges: list[tuple[int, int, str]] = []
    taken = set()

    def put(shape: str, column: int, row: int) -> int:
        nodes[len(nodes)] = (shape, column, row)
        taken.add((column, row))
        return len(nodes) - 1

    steps = rng.choice((1, 2, 3, 4, 5, 6, 7, 8))
    ends = rng.choice(("oval", "oval", "circle", "box"))
    main = [put(ends, 1, 0)]
    for row in range(1, steps + 1):
        last = row == steps
        shape = ends if last else "diamond" if rng.random() < 0.35 else rng.choice(STEPS)
        main.append(put(shape, 1, row))
        words = ("yes", "no") if rng.random() < 0.5 else ("no", "yes")
        above = main[row - 1]
        asks = nodes[above][0] == "diamond"
        edges.append((above, main[row], words[0] if asks else ""))
        if not asks:
            continue
        side = rng.choice((0, 2))
        if (side, row - 1) in taken:
            side = 2 - side
        if (side, row - 1) in taken:
            continue
        branch = put(rng.choice(STEPS), side, row - 1)
        edges.append((above, branch, words[1]))
        fate = rng.random()
        if fate < 0.45 and (side, row) not in taken and row < steps:
            taken.add((side, row))
            edges.append((branch, main[row], ""))
        elif fate < 0.7 and (side, row) not in taken:
            lower = put(rng.choice((*STEPS, ends)), side, row)
            edges.append((branch, lower, ""))
    return nodes, edges


def _route(a, b, rng: random.Random) -> list[tuple[float, float]]:
    """Path between two boxes: straight when they line up, else around one corner."""
    ax, ay, bx, by = a[0] + a[2] / 2, a[1] + a[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    gap = lambda: rng.uniform(-3, 9)  # noqa: E731  pens rarely stop exactly at the outline
    if abs(ax - bx) < 0.5 * min(a[2], b[2]):
        down = 1 if by > ay else -1
        return [(ax, ay + down * (a[3] / 2 + gap())), (bx, by - down * (b[3] / 2 + gap()))]
    right = 1 if bx > ax else -1
    if abs(ay - by) < 0.5 * min(a[3], b[3]):
        return [(ax + right * (a[2] / 2 + gap()), ay), (bx - right * (b[2] / 2 + gap()), by)]
    down = 1 if by > ay else -1
    return [
        (ax, ay + down * (a[3] / 2 + gap())),
        (ax, by),
        (bx - right * (b[2] / 2 + gap()), by),
    ]


def _bend(points, rng: random.Random):
    """The same path as one curve."""
    points = np.array(points, float)
    if len(points) == 2:
        along = points[1] - points[0]
        middle = points.mean(0) + np.array([-along[1], along[0]]) * rng.uniform(-0.12, 0.12)
        points = np.stack([points[0], middle, points[1]])
    t = np.linspace(0, 1, 30)[:, None]
    return (1 - t) ** 2 * points[0] + 2 * t * (1 - t) * points[1] + t**2 * points[2]


def _arrow(pen: Pen, path, head: str, size: float, dashed: bool) -> None:
    path = np.asarray(path, float)
    pen.stroke(path, dashed=dashed)
    dense = _resample(path, 3.0)
    tip, before = dense[-1], dense[max(len(dense) - 5, 0)]
    angle = math.atan2(*(tip - before)[::-1])
    spread = pen.rng.uniform(0.4, 0.75)
    wings = []
    for turn in (-spread, spread):
        a, length = angle + turn + pen.rng.gauss(0, 0.08), size * pen.rng.uniform(0.8, 1.2)
        wings.append(tip - length * np.array([math.cos(a), math.sin(a)]))
    if head == "open":
        pen.stroke([wings[0], tip, wings[1]])
        return
    if head == "filled":
        shape = np.rint(np.array([tip, *wings])).astype(np.int32)
        cv2.fillPoly(pen.sheet, [shape], 255, cv2.LINE_AA)
    pen.stroke([tip, *wings, tip])


def draw(rng: random.Random) -> tuple[np.ndarray, dict, list]:
    """Ink of one sketch (0 to 255), its outlines and its edges."""
    nodes, edges = plan(rng)
    sideways = rng.random() < 0.35
    columns, rows = 3, 1 + max(row for _, _, row in nodes.values())
    if sideways:
        cell_w, cell_h = rng.uniform(190, 260), rng.uniform(150, 210)
        size = (int(cell_h * columns + 120), int(cell_w * rows + 120))
    else:
        cell_w, cell_h = rng.uniform(240, 320), rng.uniform(130, 200)
        size = (int(cell_h * rows + 120), int(cell_w * columns + 120))
    sheet = np.zeros(size, np.uint8)
    pen = Pen(sheet, rng)
    font, height = rng.choice(FONTS), rng.uniform(13, 24)
    fill_w, fill_h = rng.uniform(0.5, 0.68), rng.uniform(0.42, 0.62)

    boxes, outlines = {}, {}
    empty = rng.random() < 0.1
    for i, (shape, column, row) in nodes.items():
        if sideways:
            column, row = row, column
        w = cell_w * fill_w * rng.uniform(0.85, 1.15)
        h = cell_h * fill_h * rng.uniform(0.85, 1.15)
        if shape == "circle":
            w = h = 0.6 * min(w, h)
        elif shape == "diamond":
            w, h = min(w * 1.1, 0.8 * cell_w), min(h * 1.25, 0.76 * cell_h)
            if rng.random() < 0.3:
                w = h = 0.8 * min(w, h)
        x = 60 + (column + 0.5) * cell_w - w / 2 + rng.gauss(0, 4)
        y = 60 + (row + 0.5) * cell_h - h / 2 + rng.gauss(0, 4)
        boxes[i] = (x, y, w, h)
        strokes = outline(shape, boxes[i])
        outlines[i] = np.concatenate(strokes)
        for line in strokes:
            if len(line) == 2:
                line = [pen.corner(line[0], line[1]), pen.corner(line[1], line[0])]
            pen.stroke(line)
        if not empty:
            _fill_in(pen, shape, boxes[i], height, font)

    head = rng.choice(("open", "open", "open", "filled", "hollow"))
    curved, dashed = rng.random() < 0.3, rng.random() < 0.06
    head_size = rng.uniform(11, 24)
    for a, b, label in edges:
        path = _route(boxes[a], boxes[b], rng)
        path = _bend(path, rng) if curved or len(path) == 3 and rng.random() < 0.2 else path
        _arrow(pen, path, head, head_size, dashed)
        if label and rng.random() < 0.85:
            start = np.asarray(path[0], float)
            toward = np.asarray(path[1], float) - start
            toward /= max(np.linalg.norm(toward), 1.0)
            beside = np.array([abs(toward[1]), -abs(toward[0])])
            pen.write(label, start + 26 * toward + (14 + height) * beside, 0.85 * height, font)
    return sheet, outlines, edges


def _fill_in(pen: Pen, shape: str, box, height: float, font: int) -> None:
    x, y, w, h = box
    rng = pen.rng
    middle = np.array([x + w / 2, y + h / 2])
    if shape == "circle" or shape == "diamond" and w < 1.15 * h and rng.random() < 0.5:
        if shape == "diamond":
            reach = 0.17 * w
            for a in (0.25, 0.75) if rng.random() < 0.5 else (0.0, 0.5):
                u = reach * np.array([math.cos(a * math.pi), math.sin(a * math.pi)])
                pen.stroke([middle - u, middle + u])
        return
    room = (0.55 if shape == "diamond" else rng.uniform(0.8, 1.05)) * w
    lines = [""]
    for word in rng.sample(WORDS, rng.randint(1, 5)):
        longer = f"{lines[-1]} {word}".strip()
        wide = cv2.getTextSize(longer, font, height / 21.0, 1)[0][0]
        if wide <= room or not lines[-1]:
            lines[-1] = longer
        elif (len(lines) + 1) * 1.45 * height < h * (0.6 if shape == "diamond" else 0.95):
            lines.append(word)
        else:
            break
    for k, line in enumerate(lines):
        offset = (k - (len(lines) - 1) / 2) * 1.45 * height
        pen.write(line, middle + (rng.gauss(0, 4), offset + rng.gauss(0, 2)), height, font)


def _paper(size: tuple[int, int], rng: random.Random) -> np.ndarray:
    tone = np.array([rng.uniform(222, 250)] * 3) - (rng.uniform(0, 14), rng.uniform(0, 5), 0)
    sheet = np.full((*size, 3), tone, np.float32)
    kind = rng.choice(("blank", "blank", "ruled", "squared", "squared", "dotted"))
    pitch, faint = rng.uniform(17, 40), rng.uniform(12, 75)
    color = np.array((rng.uniform(0.3, 1), rng.uniform(0.6, 1), 1.0)) * faint
    ys, xs = (np.arange(rng.uniform(5, pitch), n - 1, pitch).astype(int) for n in size)
    if kind in ("ruled", "squared"):
        sheet[ys] -= color
    if kind == "squared":
        sheet[:, xs] -= color
    if kind == "dotted":
        sheet[np.ix_(ys, xs)] -= color * 1.5
    return sheet


def _field(size: tuple[int, int], coarse: int, noise: np.random.Generator) -> np.ndarray:
    """Smooth random values around 0."""
    small = noise.normal(0, 1, (coarse, coarse)).astype(np.float32)
    return cv2.resize(small, size[::-1], interpolation=cv2.INTER_CUBIC)


def photograph(ink: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """The sheet as a scan or a phone photo, and the matrix that maps sheet to picture."""
    noise = np.random.default_rng(rng.randrange(2**32))
    size = ink.shape
    pressure = np.clip(0.88 + 0.14 * _field(size, 9, noise), 0.45, 1.0)
    cover = (ink.astype(np.float32) / 255 * pressure)[:, :, None]
    picture = _paper(size, rng) * (1 - cover) + np.array(rng.choice(PENS), np.float32) * cover

    matrix = np.eye(3, dtype=np.float32)
    phone = rng.random() < 0.6
    if phone:
        height, width = size
        flat = np.array([(0, 0), (width, 0), (width, height), (0, height)], np.float32)
        margin = rng.uniform(0.0, 0.08) * max(size)
        moved = (
            flat
            + margin
            + np.array([[rng.uniform(-0.04, 0.04) * s for s in (width, height)] for _ in range(4)])
        )
        moved -= np.minimum(moved.min(0), 0)
        target = tuple(int(v) + 1 for v in np.maximum(moved.max(0), 10))
        matrix = cv2.getPerspectiveTransform(flat, moved.astype(np.float32))
        table = tuple(rng.uniform(40, 170) for _ in range(3))
        picture = cv2.warpPerspective(
            picture, matrix, target, flags=cv2.INTER_AREA, borderValue=table
        )
        light = 1 + 0.13 * _field(picture.shape[:2], 3, noise)
        if rng.random() < 0.35:  # the shadow of a hand or the phone
            edge = _field(picture.shape[:2], 4, noise)
            light *= 1 - rng.uniform(0.15, 0.4) / (1 + np.exp(-6 * edge))
        picture *= np.clip(light, 0.35, 1.15)[:, :, None]
    if rng.random() < 0.6:
        picture = cv2.GaussianBlur(picture, (0, 0), rng.uniform(0.4, 1.3))
    picture += noise.normal(0, rng.uniform(1.5, 6), picture.shape)
    picture = np.clip(picture, 0, 255).astype(np.uint8)
    quality = [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 92)]
    return cv2.imdecode(cv2.imencode(".jpg", picture, quality)[1], cv2.IMREAD_COLOR), matrix


def sketch(seed: int) -> tuple[np.ndarray, dict]:
    """One picture and its reference graph."""
    rng = random.Random(seed)
    ink, outlines, edges = draw(rng)
    picture, matrix = photograph(ink, rng)
    nodes = []
    for i, points in outlines.items():
        seen = cv2.perspectiveTransform(points.reshape(-1, 1, 2), matrix.astype(float))[:, 0]
        (x0, y0), (x1, y1) = np.rint(seen.min(0)), np.rint(seen.max(0))
        nodes.append({"id": str(i), "bbox": [int(v) for v in (x0, y0, x1 - x0, y1 - y0)]})
    return picture, {
        "nodes": nodes,
        "edges": [{"source": str(a), "target": str(b)} for a, b, _ in edges],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=400)
    parser.add_argument("--val", type=int, default=60)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists")
    for folder in ("images", "graphs"):
        (args.out / folder).mkdir(parents=True)
    splits: dict[str, list[str]] = {}
    for split, count, first in (("train", args.train, 0), ("val", args.val, 1_000_000)):
        splits[split] = []
        for seed in range(first, first + count):
            name = f"sketch_{seed:07d}"
            picture, graph = sketch(seed)
            cv2.imencode(".jpg", picture)[1].tofile(args.out / "images" / f"{name}.jpg")
            (args.out / "graphs" / f"{name}.json").write_text(json.dumps(graph), encoding="utf-8")
            splits[split].append(name)
    index = {"schema_version": "1.0", "name": "sketches", "version": "1", "splits": splits}
    (args.out / "dataset.json").write_text(json.dumps(index), encoding="utf-8")
    print({split: len(names) for split, names in splits.items()})


if __name__ == "__main__":
    main()
