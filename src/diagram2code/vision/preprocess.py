# Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

Rect = tuple[int, int, int, int]

_ONE_SHADE = 0.7  # part of a drawn image that is background of one shade
_NO_GRAIN = 0.8  # part of a drawn image where neighbouring pixels are equal
_LITTLE_GRAIN = 0.65  # the same for a drawing with three shades, saved as JPEG
_PAGE_LINE = 0.45  # part of the free page width a line of ruled paper covers at least
_MIN_PAGE_LINES = 4  # in one direction
_FAINT = 0.2  # darkness of a mark next to the typical stroke, below which it is background
_SHADE = (8, 110)  # how much darker than paper a shadow is at least, and its darkest level
_DARKER = 6  # levels by which an outline is darker than the shadow it casts, at least
_NEUTRAL = 14  # difference between the colour channels of a grey pixel, at most
_MOSTLY = 0.3  # part of the upper left corner of a shadow that is grey, at most
_MIN_SHADOWS = 2  # one alone may be anything
_PEN_SHARE = 0.8  # where to cut between printed lines and pen, 1.0 being half way
_ONE_COLOUR = 14  # levels by which pixels of one flat colour differ in a JPEG, at most
_FILLS = 10  # flat colours to look at, apart from the page
_FILL_PART = 0.004  # part of the picture that such a colour covers, at least
_FILL_SIDE = 16  # px, smallest side of a filled shape. Letters are smaller
_SMALL_FILL = 0.5  # the same, next to that of the others
_CUT = 9  # px, width of an arrow that cuts such a space in two, at most
_WORDS_FILL = 0.3  # the same for the space behind the words on an arrow
_ALL_FLAT = 0.7  # part of a drawing that flat colours cover, and of its page that is even
_RIM = 3  # px from the edge of a picture, where a thin border around it has ended
_SMALL_PAGE = 0.05  # part of a picture that its page covers, at least
_PAGE_PART = 0.2  # part of the picture that the page covers, at least
_EVEN = 3  # levels by which pixels of an even page differ
_HINT = 13  # levels between the page and the inside of a box, at least
_FILLED = 0.45  # part of its box that a filled shape covers, at least. A diamond covers half
_DARK_PAGE = 110  # level below which a page is dark, and the strokes on it are light
_STROKES_TELL = (35, 215)  # levels of a page on which strokes can be lighter or darker
_STROKE = 30  # levels between the page and a stroke on it, at least
_CLEAR_FILL = 45  # levels by which a filled shape is darker than the page, if it is easy to see
_ANY_OUTLINE = 15  # levels by which an outline is darker than page and fill, if there is one
_CLEAR_OUTLINE = 90  # levels by which an outline is darker than page and fill, if it is easy to see


@dataclass(frozen=True)
class PreprocessResult:
    original_path: Path
    output_path: Path
    image_gray: np.ndarray
    image_bin: np.ndarray


def flatten_to_bgr(image: np.ndarray) -> np.ndarray:
    """8-bit BGR on white. Diagram tools often export PNGs with a transparent background."""
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3:].astype(np.float32) / 255.0
        return np.rint(image[:, :, :3] * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return image[:, :, :3]


def read_image(path: str | Path) -> np.ndarray | None:
    """Read an image as BGR on white, or None if it cannot be decoded."""
    # imdecode instead of imread: imread fails on non-ASCII paths on Windows.
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED) if raw.size else None
    return None if image is None else flatten_to_bgr(image)


def page_color(picture: np.ndarray) -> np.ndarray:
    """
    The colour of the page, for each channel of a picture in grey or in colour.

    That is what reaches the edge. Large dark boxes can cover more of a small picture than its page
    does. Where the edge is not of one colour, as in a photo, it is the most frequent colour.
    """
    layers = picture.reshape(*picture.shape[:2], -1)
    rim = min(_RIM, (min(picture.shape[:2]) - 1) // 2)
    edge = np.concatenate(
        [layers[k].reshape(-1, layers.shape[2]) for k in (0, rim, -1 - rim, -1)]
        + [layers[:, k].reshape(-1, layers.shape[2]) for k in (0, rim, -1 - rim, -1)]
    )
    everything = layers.reshape(-1, layers.shape[2])[::7]
    for pixels in (edge, everything):
        color, share = _common(pixels)
        covered = (np.abs(everything.astype(np.int16) - color) <= _ONE_COLOUR).all(axis=1).mean()
        if share > 0.5 and covered > _SMALL_PAGE:
            return color
    return color


def _common(pixels: np.ndarray) -> tuple[np.ndarray, float]:
    """The most frequent colour, not mixed with others, and the part of the pixels that have it."""
    steps = pixels.astype(int) // 12
    keys = (steps * 64 ** np.arange(steps.shape[1])).sum(axis=1)
    values, counts = np.unique(keys, return_counts=True)
    chosen = pixels[keys == values[counts.argmax()]]
    return np.median(chosen, axis=0).astype(int), len(chosen) / len(pixels)


def dark_on_light(gray: np.ndarray) -> np.ndarray:
    """Invert images that have light strokes on a dark background."""
    if is_paper(gray):
        return 255 - gray if float(np.median(gray)) < _DARK_PAGE else gray
    return 255 - gray if _has_light_strokes(gray, float(page_color(gray)[0])) else gray


def _has_light_strokes(gray: np.ndarray, page: float) -> bool:
    """
    True if lines and words on the page are lighter than it is.

    Black lines on a strong blue are darker than a page that is dark itself, and white lines on it
    are lighter. Boxes and what is in them say nothing.
    """
    if not _STROKES_TELL[0] < page < _STROKES_TELL[1]:
        return page < _DARK_PAGE
    away = gray.astype(np.int16) - round(page)
    large = cv2.morphologyEx(
        (np.abs(away) > _ONE_COLOUR).astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)
    )
    away[cv2.dilate(large, np.ones((9, 9), np.uint8)) > 0] = 0
    lighter, darker = int((away > _STROKE).sum()), int((away < -_STROKE).sum())
    return lighter > darker if lighter + darker > _STROKE else page < _DARK_PAGE


def to_gray(bgr: np.ndarray) -> np.ndarray:
    """The picture as every reader here expects it: dark strokes on light, without shadows."""
    redrawn = _with_clear_outlines(bgr)
    if redrawn is not None:
        return redrawn
    gray = dark_on_light(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    return _without_shadows(gray, np.ptp(bgr.astype(np.int16), axis=2) <= _NEUTRAL)


def filled_boxes(bgr: np.ndarray) -> list[tuple[Rect, bool]]:
    """(box, True if it has an outline) of every filled shape in a chart of flat colours."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    found = _flat_shapes(bgr, gray, _WORDS_FILL)
    if found is None:
        return []
    _, page, _, shapes = found
    gray = dark_on_light(gray)
    boxes = [(cv2.boundingRect(c), _has_outline(gray, c, page, _ANY_OUTLINE)) for c in shapes]
    return _whole_patches(boxes)


def _whole_patches(boxes: list[tuple[Rect, bool]]) -> list[tuple[Rect, bool]]:
    """The space behind words is often cut in two by the arrow that shows through it."""
    whole: list[tuple[Rect, bool]] = []
    for (x, y, w, h), has_outline in sorted(boxes):
        for i, ((x1, y1, w1, h1), other) in enumerate(whole):
            beside = abs(y - y1) < 4 and abs(h - h1) < 6 and 0 <= x - (x1 + w1) < _CUT
            # The lid of a solid database is cut off by a curve, so it reaches into the rest.
            room = y - (y1 + h1)
            below = abs(x - x1) < 4 and abs(w - w1) < 6 and -0.5 * min(h, h1) < room < _CUT
            if not has_outline and not other and (beside or below):
                left, top = min(x, x1), min(y, y1)
                size = max(x + w, x1 + w1) - left, max(y + h, y1 + h1) - top
                whole[i] = ((left, top, *size), False)
                break
        else:
            whole.append(((x, y, w, h), has_outline))
    return whole


def _flat_shapes(
    bgr: np.ndarray, gray: np.ndarray, smallest: float = _SMALL_FILL
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]] | None:
    """The colour of the page, where it is, filled frames around shapes, and filled shapes."""
    if min(gray.shape) < 2 * _FILL_SIDE:
        return None
    areas = [_of_colour(bgr, colour) for colour in _flat_colours(bgr)]
    if len(areas) < 2 or np.any(areas, axis=0).mean() < _ALL_FLAT:
        return None
    # The page is what reaches the edge. In a small picture the boxes may cover more of it.
    # The lines of squared paper may run along it, but cover little.
    page = max(areas, key=lambda area: _on_edge(area).mean() * (area.mean() > _PAGE_PART))
    if _on_edge(page).mean() < 0.5:
        return None
    colour = np.median(bgr[page], axis=0)
    # Paper has a grain and gets darker to one side. The page of a drawn chart is one colour.
    if (np.abs(bgr[page] - colour) <= _EVEN).all(axis=1).mean() < _ALL_FLAT:
        return None
    # The space behind the words on an arrow is often a hint of another colour, too.
    shapes = [
        contour
        for area in areas
        if area is not page
        for contour in _filled_shapes(area)
        if np.abs(_colour_inside(bgr, contour) - colour).max() > _HINT
    ]
    frames = [c for c in shapes if _is_frame(c, shapes)]
    frames.sort(key=cv2.contourArea, reverse=True)
    shapes = [c for c in shapes if not any(c is frame for frame in frames)]
    if not shapes:
        return None
    # Large arrowheads are filled shapes too, but not rectangles.
    usual = np.percentile([min(cv2.boundingRect(contour)[2:]) for contour in shapes], 75)
    shapes = [
        c
        for c in shapes
        if min(cv2.boundingRect(c)[2:]) > (_WORDS_FILL if _is_full(c) else smallest) * usual
    ]
    return colour, page, frames, shapes


def _is_full(contour: np.ndarray) -> bool:
    """True for a rectangle, also with round corners."""
    _, _, w, h = cv2.boundingRect(contour)
    return cv2.contourArea(contour) > 0.8 * w * h


def _is_frame(contour: np.ndarray, others: list[np.ndarray]) -> bool:
    """True if a filled shape has others in it that are too large for letters."""
    x, y, w, h = cv2.boundingRect(contour)
    for other in others:
        x1, y1, w1, h1 = cv2.boundingRect(other)
        is_inside = x < x1 and y < y1 and x1 + w1 < x + w and y1 + h1 < y + h
        if is_inside and min(w1, h1) > 1.5 * _FILL_SIDE and w1 * h1 > 0.02 * w * h:
            # The same box again, seen with and without the soft rim of its outline.
            if w1 < 0.8 * w or h1 < 0.8 * h:
                return True
    return False


def _with_clear_outlines(bgr: np.ndarray) -> np.ndarray | None:
    """
    A chart of flat colours as dark strokes on white, or None if it is easy to read as it is.

    Boxes are often told from the page by their colour alone, with an outline that is hardly
    darker, as in the usual look of Mermaid. Here the page and the inside of such boxes become
    white, and their outline black.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    found = _flat_shapes(bgr, gray)
    if found is None:
        return None
    colour, page, frames, shapes = found
    turned = dark_on_light(gray)
    is_dark = turned is not gray
    gray = turned
    # The space behind words has none, also where it is as strong in colour as the boxes.
    outlined = [c for c in shapes if _has_outline(gray, c, page, _ANY_OUTLINE)]
    if 3 * len(outlined) >= len(shapes):
        shapes = outlined
    # Boxes that are much darker than the page stand out without one.
    light = float(np.median(gray[page])) - _CLEAR_FILL
    pale = sum(
        float(_colour_inside(gray, contour)) > light
        and not _has_outline(gray, contour, page, _CLEAR_OUTLINE)
        for contour in shapes
    )
    if is_dark:
        # Bright boxes on a dark page are clear as they are. Large letters are such shapes too.
        if 2 * sum(_is_whole(bgr, contour) for contour in shapes) <= len(shapes):
            return None
    elif not pale or 2 * pale < len(shapes):
        return None
    # In colour, since a grey line on a dark blue page is as bright as the page.
    base = np.full(bgr.shape, colour, np.int16)
    rim = np.zeros(gray.shape, np.uint8)
    for contour in [*frames, *shapes]:
        fill = _colour_inside(bgr, contour)
        cv2.drawContours(base, [contour], -1, fill.tolist(), cv2.FILLED)
        cv2.drawContours(rim, [contour], -1, 1, 5)
    marks = np.abs(bgr.astype(np.int16) - base).max(axis=2)
    marks[marks < _ONE_COLOUR] = 0
    drawn = marks[(marks > 0) & (rim == 0)]
    strong = float(np.percentile(drawn, 90)) if drawn.size else 0.0
    if strong < 60:
        return None
    clean = 255 - np.clip(marks * (215.0 / strong), 0, 255).astype(np.uint8)
    # The soft rim between fill and page goes, and one even line takes its place.
    sides = [min(cv2.boundingRect(contour)[2:]) for contour in shapes]
    thick = min(max(1, round(float(np.percentile(sides, 25)) / 40)), 4)
    cv2.drawContours(clean, [*frames, *shapes], -1, 40, thick)
    return clean


def _flat_colours(bgr: np.ndarray) -> list[np.ndarray]:
    """The colours that cover much of the picture, the page first."""
    left = bgr.reshape(-1, 3)
    size = len(left)
    colours: list[np.ndarray] = []
    for _ in range(_FILLS + 1):
        coarse = (left >> 3).astype(np.int32)
        counts = np.bincount(coarse[:, 0] << 10 | coarse[:, 1] << 5 | coarse[:, 2])
        code = int(counts.argmax())
        if counts[code] < _FILL_PART * size / 4:
            break
        near = np.array([code >> 10, code >> 5 & 31, code & 31]) * 8 + 4
        colour = np.median(left[(np.abs(left.astype(np.int16) - near) <= 8).all(axis=1)], axis=0)
        rest = left[(np.abs(left - colour) > _ONE_COLOUR).any(axis=1)]
        if len(left) - len(rest) < _FILL_PART * size:  # one colour may be counted in four parts
            break
        colours.append(colour)
        left = rest
        if not len(left):
            break
    return colours


def _on_edge(mask: np.ndarray) -> np.ndarray:
    return np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])


def _of_colour(bgr: np.ndarray, colour: np.ndarray) -> np.ndarray:
    return (np.abs(bgr.astype(np.int16) - colour) <= _ONE_COLOUR).all(axis=2)


def _filled_shapes(mask: np.ndarray) -> list[np.ndarray]:
    """The outer contours of compact shapes in a mask. Words in them do not matter."""
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    found = []
    height, width = mask.shape
    for contour in contours:
        _, _, w, h = cv2.boundingRect(contour)
        if min(w, h) < _FILL_SIDE or w > 0.9 * width and h > 0.9 * height:
            continue
        if cv2.contourArea(contour) > _FILLED * w * h:
            found.append(contour)
    return found


def _colour_inside(picture: np.ndarray, contour: np.ndarray) -> np.ndarray:
    x, y, w, h = cv2.boundingRect(contour)
    inside = np.zeros((h, w), np.uint8)
    cv2.drawContours(inside, [contour - [x, y]], -1, 1, cv2.FILLED)
    return np.median(picture[y : y + h, x : x + w][inside > 0], axis=0)


def _is_whole(bgr: np.ndarray, contour: np.ndarray) -> bool:
    """True for a filled box, False for most letters, which have bays and holes."""
    x, y, w, h = cv2.boundingRect(contour)
    if cv2.contourArea(contour) < 0.9 * cv2.contourArea(cv2.convexHull(contour)):
        return False
    inside = np.zeros((h, w), np.uint8)
    cv2.drawContours(inside, [contour - [x, y]], -1, 1, cv2.FILLED)
    pixels = bgr[y : y + h, x : x + w][inside > 0].astype(np.int16)
    fill = np.median(pixels, axis=0)
    return bool((np.abs(pixels - fill).max(axis=1) < _STROKE).mean() > 0.75)


def _has_outline(gray: np.ndarray, contour: np.ndarray, page: np.ndarray, darker: int) -> bool:
    """True if most of the line around a shape is that much darker than both of its sides."""
    x, y, w, h = cv2.boundingRect(contour)
    top, left = max(y - 6, 0), max(x - 6, 0)
    window = gray[top : y + h + 6, left : x + w + 6]
    inside = np.zeros(window.shape, np.uint8)
    cv2.drawContours(inside, [contour - [left, top]], -1, 1, cv2.FILLED)
    around = cv2.dilate(inside, np.ones((3, 3), np.uint8)) > inside
    darkest = cv2.erode(window, np.ones((5, 5), np.uint8))[around]
    if not darkest.size or not page.any():
        return True
    sides = min(int(np.median(window[inside > 0])), int(np.median(gray[page])))
    return float((sides - darkest.astype(np.int16) > darker).mean()) > 0.6


def _without_shadows(gray: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """
    The picture without the drop shadows of its boxes, which would count as part of them.

    A shadow is a narrow grey band. Up and to the left of it there is a darker outline or box, and
    down and to the right there is only paper.
    """
    if is_paper(gray):
        return gray
    paper = int(np.bincount(gray.ravel(), minlength=256).argmax())
    if paper < 200:
        return gray
    reach = int(np.clip(round(max(gray.shape) / 110), 5, 15)) | 1
    # Without thin strokes. What is left is flat colour: fills, solid marks and shadows.
    flat = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((reach, reach), np.uint8))
    flat = flat.astype(np.int16)
    level = gray.astype(np.int16)
    band = (flat < paper - _SHADE[0]) & (flat > _SHADE[1]) & (level > flat - 2 * _DARKER)
    wide = np.ones((3 * reach + 4, 3 * reach + 4), np.uint8)
    band &= neutral & (cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_OPEN, wide) == 0)
    if not band.any():
        return gray
    above, below, blank = (np.zeros_like(band) for _ in range(3))
    for step in range(1, 2 * reach + 6):
        above[step:, step:] |= level[:-step, :-step] < flat[step:, step:] - _DARKER
        below[:-step, :-step] |= level[step:, step:] < flat[:-step, :-step] - _DARKER
        blank[:-step, :-step] |= level[step:, step:] > paper - 3
    shadow = (band & above & blank & ~below).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(shadow, connectivity=8)
    big = (stats[:, 2:4].max(axis=1) > 4 * reach) & (stats[:, 4] > 6 * reach)
    # A shadow lies around the lower right of its box. Grey behind a word is there all around it.
    _, areas, bounds, _ = cv2.connectedComponentsWithStats(band.astype(np.uint8), connectivity=8)
    for i in np.flatnonzero(big):
        x, y, _w, _h, _size = stats[i]
        row = labels[y : y + stats[i, 3], x : x + stats[i, 2]] == i
        area = int(np.bincount(areas[y : y + stats[i, 3], x : x + stats[i, 2]][row]).argmax())
        x, y, w, h = bounds[area, :4]
        corner = areas[y : y + int(0.3 * h) + 1, x : x + int(0.3 * w) + 1] == area
        big[i] = corner.mean() < _MOSTLY
    big[0] = False
    if big.sum() < _MIN_SHADOWS:
        return gray
    soft = cv2.dilate(big[labels].astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    soft &= band & ~below
    return np.where(soft, paper, gray).astype(np.uint8)


def preprocess_bgr_to_bin(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure preprocessing: takes a BGR image array and returns (gray, bin_img).
    Does NOT write anything to disk. Safe to use in --dry-run.
    """
    gray = to_gray(bgr)
    return gray, binarize(gray)


def binarize(gray: np.ndarray) -> np.ndarray:
    """White strokes on black, thickened a little so that outlines close."""
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Robust to uneven lighting (phone photos)
    bin_img = cv2.adaptiveThreshold(
        gray_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7,
    )

    # Light text on a coloured box makes the colour around it look dark. Compare with the
    # surroundings once thin light strokes are gone: a real stroke is still darker, flat
    # colour is not.
    without_text = cv2.morphologyEx(gray_blur, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    surroundings = cv2.GaussianBlur(without_text, (31, 31), 0)
    bin_img[gray_blur.astype(np.int16) > surroundings.astype(np.int16) - 4] = 0

    # Close tiny gaps in strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    return cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel, iterations=1)


def is_paper(gray: np.ndarray) -> bool:
    """True for photos and scans. Drawing programs fill the background with even shades."""
    counts = np.bincount(gray.ravel(), minlength=256)
    level = int(counts.argmax())
    if counts[max(level - 1, 0) : level + 2].sum() >= _ONE_SHADE * gray.size:
        return False
    around = np.ones((3, 3), np.uint8)
    grain = cv2.subtract(cv2.dilate(gray, around), cv2.erode(gray, around))
    even = float((grain <= 1).mean())
    if even >= _NO_GRAIN:
        return False
    # A drawing with many filled boxes, saved as JPEG: a few shades, and little grain.
    few = 0
    for _ in range(3):
        level = int(counts.argmax())
        few += counts[max(level - 2, 0) : level + 3].sum()
        counts[max(level - 2, 0) : level + 3] = 0
    return even < _LITTLE_GRAIN or few < _ONE_SHADE * gray.size


def pen_strokes(gray: np.ndarray) -> np.ndarray:
    """Mask of pen strokes on paper, without shadows and printed lines, which are fainter."""
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    paper = cv2.GaussianBlur(paper, (31, 31), 0)
    darkness = cv2.subtract(paper, gray)
    marks = darkness[darkness > 12]
    if marks.size == 0:
        return np.zeros(gray.shape, dtype=bool)
    split, _ = cv2.threshold(marks.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return darkness > _PEN_SHARE * split


def page_lines(
    ink: np.ndarray, boxes: Iterable[tuple[float, float, float, float]] = ()
) -> np.ndarray:
    """
    Mask of the lines of ruled or squared paper, without strokes that cross them.

    They run from one edge of the page to the other, which connectors do not.
    """
    outside = np.ones(ink.shape, dtype=bool)
    for x, y, w, h in boxes:
        # With some room: a box may be found a little smaller than its outline.
        top, left = max(int(y) - 4, 0), max(int(x) - 4, 0)
        outside[top : int(y + h) + 5, left : int(x + w) + 5] = False
    found = []
    for lines, free in ((ink, outside), (ink.T, outside.T)):
        bare = lines & free
        inked = bare.sum(axis=1) / np.maximum(free.sum(axis=1), 1)
        edge = max(lines.shape[1] // 50, 4)
        starts, ends = bare[:, :edge].any(axis=1), bare[:, -edge:].any(axis=1)
        rows = np.flatnonzero((inked > _PAGE_LINE) & starts & ends)
        groups = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1) if len(rows) else []
        thin = [group for group in groups if len(group) <= 5]
        # Frames around steps, and an arrow between them, can look like a few such lines.
        found.append(thin if len(thin) >= _MIN_PAGE_LINES else [])

    mask = np.zeros(ink.shape, dtype=bool)
    for groups, lines, out in zip(found, (ink, ink.T), (mask, mask.T), strict=True):
        for group in groups:
            top, bottom = max(group[0] - 1, 0), min(group[-1] + 1, len(lines) - 1)
            above, below = lines[max(top - 1, 0)], lines[min(bottom + 1, len(lines) - 1)]
            out[top : bottom + 1] |= ~(above | below)
    return mask & ink


def on_blank_paper(gray: np.ndarray) -> np.ndarray:
    """The picture without marks far fainter than its strokes, such as a printed grid."""
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    darkness = cv2.subtract(paper, gray)
    strokes = darkness[darkness > 40]
    if strokes.size == 0:
        return gray
    return np.where(darkness < _FAINT * float(np.median(strokes)), paper, gray)


def fine_ink(gray: np.ndarray) -> np.ndarray:
    """
    Boolean mask of strokes at their true width, for reading lines and arrowheads.

    The binary image above blurs and closes strokes. That helps to find outlines, but it hides
    small arrowheads and joins neighbouring lines.
    """
    if is_paper(gray):
        return pen_strokes(gray)
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    return mask > 0


def preprocess_image(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    write_debug: bool = True,
) -> PreprocessResult:
    """
    File-based preprocessing: reads the image, computes binarization,
    and (optionally) writes preprocessed.png to out_dir.

    write_debug=False is used by CLI --no-debug to avoid writing debug artifacts.
    """
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = read_image(input_path) if input_path.is_file() else None
    if img is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    gray, bin_img = preprocess_bgr_to_bin(img)

    out_path = out_dir / "preprocessed.png"
    if write_debug:
        cv2.imwrite(str(out_path), bin_img)

    return PreprocessResult(
        original_path=input_path,
        output_path=out_path,
        image_gray=gray,
        image_bin=bin_img,
    )
