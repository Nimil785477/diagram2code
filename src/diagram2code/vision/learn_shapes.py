# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

"""
Learn symbols from what one person corrects or confirms, on their own device.

A lesson is a small view of one symbol, what it was read as, and what it is. A symbol that looks
like the one in a lesson, and was read the same, gets the name from the nearest such lesson. The
trained model stays as it is, so nothing that it knows can be forgotten.

Nothing is stored here. The app keeps the lessons in the browser of the person.
"""

from __future__ import annotations

import base64
import binascii
import zlib
from typing import Any, NamedTuple

import cv2
import numpy as np

from diagram2code.vision.node_model import views
from diagram2code.vision.preprocess import is_paper
from diagram2code.vision.shape_model import BOXES, MARGIN, SIDE, corner_of, how_sure

MOST = 300  # lessons, the newest ones
MOST_STEPS = 2000  # symbols in one request
SURE = 0.8  # how sure the model is, from 0 to 1, below which a person should have a look

_ALIKE = 0.9  # how much two views agree, from 0 to 1, at least
_AS_WIDE = 0.35  # difference between their width next to their height, as the model sees it
_WORDS = (0.36, 0.3)  # part of a box on each side of its middle where the words are
_SOLID = {"bar", "dot"}  # these are told by their size, not by the model


class Symbol(NamedTuple):
    """One symbol in a picture."""

    seen: str  # its view as short text
    was: str  # what it was read as, without any lesson
    unsure: bool


def look_at(gray: np.ndarray, boxes: list, shapes: list[str]) -> list[Symbol | None]:
    """
    What a person can teach about the symbol in every box. None where nothing can be learned.

    Where the picture plainly shows a box, and someone calls it a decision, that is what it means
    to them and not how it looks. Learned from, it would make decisions of all other boxes.

    `shapes` are the names that `read_shapes` gave them.
    """
    if not len(boxes):
        return []
    seen = views(gray, np.array(boxes, np.float32), SIDE, MARGIN)
    paper = is_paper(gray)
    symbols: list[Symbol | None] = []
    for box, shape, view, sure in zip(boxes, shapes, seen, how_sure(seen, shapes), strict=True):
        unsure = bool(sure < SURE)
        is_box = not unsure and not paper and shape in BOXES and corner_of(gray, box) is not None
        is_plain = shape in _SOLID or is_box
        symbols.append(None if is_plain else Symbol(_pack(view), shape, unsure))
    return symbols


def recall(symbols: dict[str, Any], lessons: Any) -> dict[str, str]:
    """
    The names of those symbols that a lesson decides, which may be the name that they had.

    `symbols` is {key: symbol}, and a lesson is a symbol with its right name as "shape".
    """
    taught = [item for item in _items(lessons)[-MOST:] if isinstance(item.get("shape"), str)]
    known = _keys(taught)
    asked = [
        {**item, "key": key}
        for key, item in list(symbols.items())[:MOST_STEPS]
        if isinstance(item, dict)
    ]
    found: dict[str, str] = {}
    if known is None or (new := _keys(asked)) is None:
        return found
    alike = new[0] @ known[0].T
    alike[np.abs(new[1][:, None] - known[1][None]) > _AS_WIDE] = 0.0
    was = np.array([str(item.get("was")) for item in taught])
    for i, item in enumerate(asked):
        near = np.where(was == str(item.get("was")), alike[i], 0.0)
        # Of two lessons that fit as well, the newer one counts.
        best = len(near) - 1 - int(near[::-1].argmax())
        if near[best] >= _ALIKE:
            found[item["key"]] = taught[best]["shape"]
    return found


def _items(given: Any) -> list[dict]:
    return [item for item in given if isinstance(item, dict)] if isinstance(given, list) else []


def _keys(items: list[dict]) -> tuple[np.ndarray, np.ndarray] | None:
    """What is compared of every view: its strokes around the words, and its width."""
    if not items:
        return None
    middle = np.abs((np.arange(SIDE) + 0.5) / SIDE * (1 + 2 * MARGIN) - MARGIN - 0.5)
    rim = ~((middle[None, :] < _WORDS[0]) & (middle[:, None] < _WORDS[1]))
    strokes = np.zeros((len(items), SIDE * SIDE), np.float32)
    widths = np.full(len(items), np.inf)
    for i, item in enumerate(items):
        view = _unpack(item.get("seen"))
        if view is None:
            continue
        ink = cv2.GaussianBlur(view[:-3].reshape(SIDE, SIDE), (0, 0), 0.8) * rim
        strokes[i] = ink.ravel() / max(float(np.linalg.norm(ink)), 1e-6)
        widths[i] = view[-3]
    return strokes, widths


def _pack(view: np.ndarray) -> str:
    """A view as short text: its picture in 256 levels of ink, and its size."""
    ink = np.rint(255 * np.clip(view[:-3], 0, 1)).astype(np.uint8).tobytes()
    return base64.b64encode(zlib.compress(ink + view[-3:].astype("<f4").tobytes(), 9)).decode()


def _unpack(text: Any) -> np.ndarray | None:
    """The view in such a text, or None. It comes from the storage of a browser."""
    size = SIDE * SIDE + 12
    try:
        packed = base64.b64decode(text, validate=True)
        data = zlib.decompressobj().decompress(packed, size + 1)
    except (binascii.Error, zlib.error, ValueError, TypeError):
        return None
    if len(data) != size:
        return None
    ink = np.frombuffer(data[:-12], np.uint8).astype(np.float32) / 255
    rest = np.frombuffer(data[-12:], "<f4")
    return np.concatenate([ink, rest]) if np.isfinite(rest).all() else None
