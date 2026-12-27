// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* Flowchart symbols as lists of strokes. The first stroke of a symbol is its outline. */

const SYMBOLS = {
  process: "Process",
  round: "Rounded box",
  terminator: "Start or end",
  oval: "Oval",
  circle: "Connector",
  stop: "Stop, double circle",
  decision: "Decision",
  data: "Input or output",
  subroutine: "Subroutine",
  preparation: "Preparation",
  manual: "Manual work",
  trapezoid: "Trapezoid",
  input: "Manual input",
  display: "Display",
  document: "Document",
  documents: "Documents",
  database: "Database",
  disk: "Disk",
  store: "Stored data",
  memory: "Memory",
  delay: "Delay",
  card: "Card",
  tape: "Paper tape",
  flag: "Flag",
  sort: "Sort",
  collate: "Collate",
  merge: "Merge",
  extract: "Extract",
  offline: "Offline storage",
  transfer: "Control transfer",
  reel: "Magnetic tape",
  offpage: "Off-page connector",
  sum: "Summing junction",
  or: "Or",
  loop_start: "Loop start",
  loop_end: "Loop end",
  bar: "Fork or join",
  parallel: "Parallel mode",
  dot: "Junction",
};

/** Part of an ellipse as points. Angles in degrees, clockwise from the right. */
function arc(cx, cy, rx, ry, from, to) {
  return Array.from({ length: 33 }, (_, i) => {
    const angle = ((from + ((to - from) * i) / 32) * Math.PI) / 180;
    return [cx + rx * Math.cos(angle), cy + ry * Math.sin(angle)];
  });
}

const closed = (points) => [...points, points[0]];

function wave(x, y, width, height) {
  return Array.from({ length: 33 }, (_, i) => [
    x + (width * i) / 32,
    y + height * Math.sin((2 * Math.PI * i) / 32),
  ]);
}

function rounded(w, h, r) {
  const corners = [[w - r, r, -90], [w - r, h - r, 0], [r, h - r, 90], [r, r, 180]];
  return closed(corners.flatMap(([x, y, a]) => arc(x, y, r, r, a, a + 90)));
}

function sheet(x, y, w, h) {
  return closed([[x, y], [x + w, y], ...wave(x, y + 0.91 * h, w, 0.09 * h).reverse()]);
}

/** A flat strip along the longer side of a box: all of it if it is flat itself. */
function barOf(w, h, share) {
  const [long, short] = [Math.max(w, h), Math.min(w, h)];
  const thick = short < 0.36 * long ? short : share * short;
  const [a, b] = [(short - thick) / 2, (short + thick) / 2];
  return closed(w >= h ? [[0, a], [w, a], [w, b], [0, b]] : [[a, 0], [b, 0], [b, h], [a, h]]);
}

/** Strokes of a symbol in a box from 0, 0 to w, h. */
function strokesOf(shape, w, h) {
  const box = closed([[0, 0], [w, 0], [w, h], [0, h]]);
  const small = Math.min(w, h);
  const slant = Math.min(0.25 * h, 0.2 * w);
  const cut = 0.25 * small;
  const [cx, cy] = [w / 2, h / 2];
  const ring = arc(cx, cy, cx, cy, 0, 360);
  const diamond = closed([[cx, 0], [w, cy], [cx, h], [0, cy]]);
  switch (shape) {
    case "round": return [rounded(w, h, 0.18 * small)];
    case "terminator": return [rounded(w, h, 0.5 * small)];
    case "oval":
    case "circle": return [ring];
    case "stop": return [ring, arc(cx, cy, 0.86 * cx, 0.86 * cy, 0, 360)];
    case "sum": {
      const [a, b] = [0.146, 0.854];
      return [ring, [[a * w, a * h], [b * w, b * h]], [[a * w, b * h], [b * w, a * h]]];
    }
    case "or": return [ring, [[0, cy], [w, cy]], [[cx, 0], [cx, h]]];
    case "decision": return [diamond];
    case "sort": return [diamond, [[0, cy], [w, cy]]];
    case "data": return [closed([[slant, 0], [w, 0], [w - slant, h], [0, h]])];
    case "subroutine": return [box, [[0.1 * w, 0], [0.1 * w, h]], [[0.9 * w, 0], [0.9 * w, h]]];
    case "preparation":
      return [closed([[slant, 0], [w - slant, 0], [w, cy], [w - slant, h], [slant, h], [0, cy]])];
    case "manual": return [closed([[0, 0], [w, 0], [w - slant, h], [slant, h]])];
    case "trapezoid": return [closed([[slant, 0], [w - slant, 0], [w, h], [0, h]])];
    case "input": return [closed([[0, 0.35 * h], [w, 0], [w, h], [0, h]])];
    case "display":
      return [closed([[slant, 0], ...arc(w - slant, cy, slant, cy, -90, 90), [slant, h], [0, cy]])];
    case "delay": {
      const r = Math.min(cy, cx);
      return [closed([[0, 0], ...arc(w - r, cy, r, cy, -90, 90), [0, h]])];
    }
    case "document": return [sheet(0, 0, w, h)];
    case "documents": {
      const s = 0.12 * h;
      const behind = (k) => [
        [k * s, (3 - k) * s], [k * s, (2 - k) * s], [w - (2 - k) * s, (2 - k) * s],
        [w - (2 - k) * s, h - (k + 0.6) * s],
      ];
      return [sheet(0, 2 * s, w - 2 * s, h - 2 * s), behind(1), behind(2)];
    }
    case "database": {
      const r = Math.min(0.14 * h, 0.14 * w);
      const body = closed([...arc(cx, r, cx, r, 180, 360), ...arc(cx, h - r, cx, r, 0, 180)]);
      return [body, arc(cx, r, cx, r, 180, 0)];
    }
    case "disk": {
      const r = Math.min(0.12 * w, 0.2 * h);
      const body = closed([...arc(w - r, cy, r, cy, -90, 90), ...arc(r, cy, r, cy, 90, 270)]);
      return [body, arc(w - r, cy, r, cy, 90, 270)];
    }
    case "store": {
      const r = Math.min(0.12 * w, 0.25 * h);
      return [closed([[r, 0], ...arc(w, cy, r, cy, 270, 90), ...arc(r, cy, r, cy, 90, 270)])];
    }
    case "memory": return [box, [[0.12 * w, 0], [0.12 * w, h]], [[0, 0.18 * h], [w, 0.18 * h]]];
    case "card": return [closed([[cut, 0], [w, 0], [w, h], [0, h], [0, cut]])];
    case "tape": {
      const below = wave(0, 0.91 * h, w, 0.09 * h).reverse();
      return [closed([...wave(0, 0.09 * h, w, 0.09 * h), ...below])];
    }
    case "flag": return [closed([[0, 0], [w, 0], [w, h], [0, h], [slant, cy]])];
    case "collate": return [closed([[0, 0], [w, 0], [0, h], [w, h]])];
    case "merge": return [closed([[0, 0], [w, 0], [cx, h]])];
    case "extract": return [closed([[cx, 0], [w, h], [0, h]])];
    case "offpage": return [closed([[0, 0], [w, 0], [w, 0.6 * h], [cx, h], [0, 0.6 * h]])];
    case "loop_start":
      return [closed([[cut, 0], [w - cut, 0], [w, cut], [w, h], [0, h], [0, cut]])];
    case "loop_end":
      return [closed([[0, 0], [w, 0], [w, h - cut], [w - cut, h], [cut, h], [0, h - cut]])];
    case "offline":
      return [closed([[0, 0], [w, 0], [cx, h]]), [[0.15 * w, 0.3 * h], [0.85 * w, 0.3 * h]]];
    case "transfer": return [closed([[0, 0], [w, cy], [0, h]])];
    case "reel": {
      const r = small / 2;
      return [arc(r, cy, r, r, 0, 360), [[r, cy + r], [w, cy + r]]];
    }
    case "bar": return [barOf(w, h, 0.2)];
    case "parallel": {
      // The outline is only there to click on and for arrows to end at. It is not drawn.
      const rim = barOf(w, h, 0.24);
      return w >= h ? [rim, rim.slice(0, 2), rim.slice(2, 4)] : [rim, rim.slice(1, 3), rim.slice(3, 5)];
    }
    case "dot": return [arc(cx, cy, small / 2, small / 2, 0, 360)];
    default: return [box];
  }
}

/** Where the text sits in a symbol: how far down, and how much of the width it may use. */
function roomFor(shape) {
  const places = {
    decision: [0.5, 0.62], sort: [0.32, 0.4], merge: [0.3, 0.5], extract: [0.7, 0.5],
    input: [0.62, 0.92], offpage: [0.4, 0.88], data: [0.5, 0.76], manual: [0.5, 0.78],
    trapezoid: [0.5, 0.78], subroutine: [0.5, 0.74], preparation: [0.5, 0.74],
    database: [0.58, 0.88], disk: [0.5, 0.72], memory: [0.58, 0.8], document: [0.45, 0.92],
    documents: [0.56, 0.82], circle: [0.5, 0.74], oval: [0.5, 0.8], collate: [1.22, 1.2],
    sum: [1.22, 1.6], or: [1.22, 1.6], offline: [0.62, 0.36], transfer: [0.5, 0.5], reel: [0.5, 0.55], delay: [0.5, 0.78], display: [0.5, 0.72],
  };
  return places[shape] || [0.5, 0.92];
}
