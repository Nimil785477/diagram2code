// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const page = {
  flow: null, // what the diagram shows
  language: "python",
  picture: null, // { url, size } of the opened image
  drafts: {}, // code per language, with the shape of the flow it belongs to
  here: null, // the step the caret is in
  styled: null, // what the look controls change: { step: id } or { arrow: [from, to] }
  problemLine: 0,
  turn: 0, // only the newest answer counts
  known: "", // the code that the engine was last asked to read
  fresh: new Set(), // lines that changed while another language was open
};

// -- Talking to the engine -------------------------------------------------------------------

const ask = engine.ask;

function say(where, message, isWrong = false) {
  const note = $(where);
  note.textContent = message;
  note.classList.toggle("is-wrong", isWrong);
}

const count = (n, one) => `${n} ${one}${n === 1 ? "" : "s"}`;

function describe(flow) {
  return `${count(flow.nodes.length, "step")}, ${count(flow.edges.length, "arrow")}.`;
}

// -- Opening a picture -----------------------------------------------------------------------

/** Any image the browser can show, as a PNG on white. */
async function toPng(file) {
  const url = URL.createObjectURL(file);
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
  } catch {
    URL.revokeObjectURL(url);
    throw new Error("This file is not an image that can be read. Try a PNG or JPEG.");
  }
  const width = image.naturalWidth || 1200;
  const height = image.naturalHeight || 900;
  const scale = Math.min(1, 3000 / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const pen = canvas.getContext("2d");
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.drawImage(image, 0, 0, canvas.width, canvas.height);
  URL.revokeObjectURL(url);
  return new Promise((done) => canvas.toBlob(done, "image/png"));
}

/** Leave the picture that was open, and everything that belongs to it. */
function forgetPicture() {
  if (page.picture) URL.revokeObjectURL(page.picture.url);
  page.picture = null;
  page.drafts = {};
  page.here = page.styled = null;
  view.part = null;
  learned.forgetPicture();
}

/** Read a picture and show it. Only a newer picture, chart or version can take its place. */
async function openPicture(file, isExample = false) {
  const waited = waitFor.begin(file);
  const isNewest = () => waited === waitFor.turn;
  try {
    const png = await toPng(file);
    // What was typed a moment ago still belongs to the diagram that is open.
    if (page.flow && input.value !== page.known) await readCode();
    const found = await ask("detect", png);
    const known = await learned.apply(found);
    let language, written;
    do {
      if (!isNewest()) return;
      language = waitFor.language || page.language;
      written = await ask("write", { flow: found.flow, language });
    } while (language !== (waitFor.language || page.language)); // a tab was clicked meanwhile
    if (!isNewest()) return;
    page.turn++; // nothing that was asked about the old diagram counts any more
    clearTimeout(waiting);
    lessons.finish();
    page.language = language;
    forgetPicture();
    tabs.forget();
    page.picture = { id: crypto.randomUUID(), url: URL.createObjectURL(png), size: found.size, png };
    learned.begin(found);
    setCode(written.code);
    show(written.flow);
    if (hasLook(written.flow)) say("code-note", LIMITS[page.language]);
    const taught = known ? ` ${count(known, "symbol")} read the way you taught it.` : "";
    say("diagram-note", `${describe(written.flow)}${taught} Double-click a step to name it.`);
    lessons.begin(png, written.flow, isExample);
  } catch (error) {
    if (isNewest()) {
      say("diagram-note", error.message, true);
      say("code-note", page.flow ? "This is still the diagram from before." : "");
    }
  } finally {
    waitFor.end(waited);
  }
}

// -- Drawing the diagram ---------------------------------------------------------------------

function make(tag, attributes = {}, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

const middle = ([x, y, w, h]) => [x + w / 2, y + h / 2];

/** Where a ray from a point crosses the outline of a step first. Null if it misses. */
function meet(step, [px, py], [dx, dy]) {
  const [x, y] = step.bbox;
  let nearest = null;
  for (let i = 1; i < step.rim.length; i++) {
    const [ax, ay] = [step.rim[i - 1][0] + x, step.rim[i - 1][1] + y];
    const [ex, ey] = [step.rim[i][0] + x - ax, step.rim[i][1] + y - ay];
    const cross = dx * ey - dy * ex;
    if (Math.abs(cross) < 1e-9) continue;
    const along = ((ax - px) * ey - (ay - py) * ex) / cross;
    const beside = ((ax - px) * dy - (ay - py) * dx) / cross;
    if (along > 0 && beside >= 0 && beside <= 1 && (nearest === null || along < nearest)) nearest = along;
  }
  return nearest === null ? null : [px + dx * nearest, py + dy * nearest];
}

/** Where the line from a point to the middle of a step reaches its outline. */
function edgeOf(step, from) {
  const [cx, cy] = middle(step.bbox);
  return meet(step, from, [cx - from[0], cy - from[1]]) || [cx, cy];
}

/** The end of a way through the picture, moved from the box of a step onto its outline. */
function endAt(step, end, before) {
  const found = meet(step, before, [end[0] - before[0], end[1] - before[1]]);
  const isNear = found && Math.hypot(found[0] - end[0], found[1] - end[1]) < 0.8 * Math.max(...step.bbox.slice(2));
  return isNear ? found : edgeOf(step, before);
}

function crosses([ax, ay], [bx, by], [x, y, w, h]) {
  for (let i = 1; i < 40; i++) {
    const [px, py] = [ax + ((bx - ax) * i) / 40, ay + ((by - ay) * i) / 40];
    if (px > x - 4 && px < x + w + 4 && py > y - 4 && py < y + h + 4) return true;
  }
  return false;
}

/** A smooth line through all points. */
function smooth(points) {
  const at = (i) => points[Math.min(Math.max(i, 0), points.length - 1)];
  let d = `M${points[0]}`;
  for (let i = 0; i < points.length - 1; i++) {
    const [p, a, b, q] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    d += ` C${a[0] + (b[0] - p[0]) / 6},${a[1] + (b[1] - p[1]) / 6} ${b[0] - (q[0] - a[0]) / 6},${b[1] - (q[1] - a[1]) / 6} ${b}`;
  }
  return d;
}

/** The point halfway along a line of points. */
function halfway(points) {
  const lengths = points.slice(1).map((p, i) => Math.hypot(p[0] - points[i][0], p[1] - points[i][1]));
  let left = lengths.reduce((a, b) => a + b, 0) / 2;
  for (let i = 0; i < lengths.length; i++) {
    if (left <= lengths[i] && lengths[i]) {
      const share = left / lengths[i];
      return [0, 1].map((k) => points[i][k] + (points[i + 1][k] - points[i][k]) * share);
    }
    left -= lengths[i];
  }
  return points[0];
}

/** An arrow with square corners between two steps. */
function squareWay(from, to) {
  const [a, b] = [middle(from.bbox), middle(to.bbox)];
  const gapX = Math.abs(b[0] - a[0]) - (from.bbox[2] + to.bbox[2]) / 2;
  const gapY = Math.abs(b[1] - a[1]) - (from.bbox[3] + to.bbox[3]) / 2;
  if (gapX > 20 && gapY > -10 && gapY < 20) {
    const x = (a[0] + b[0]) / 2;
    return [a, [x, a[1]], [x, b[1]], b];
  }
  if (gapX > 0 && gapY > 0) return [a, [b[0], a[1]], b];
  const y = (a[1] + b[1]) / 2;
  return [a, [a[0], y], [b[0], y], b];
}

/** Points along a line, about `step` apart. */
function pointsOn(d, step = 6) {
  const path = make("path", { d });
  const length = path.getTotalLength();
  const count = Math.max(2, Math.ceil(length / step));
  return Array.from({ length: count + 1 }, (_, i) => {
    const { x, y } = path.getPointAtLength((length * i) / count);
    return [x, y];
  });
}

/** Where two lines of points cross, as [index in the first, point], or null. */
function crossingOf(first, second) {
  for (let i = 2; i < first.length - 2; i++) {
    const [[ax, ay], [bx, by]] = [first[i - 1], first[i]];
    for (let j = 2; j < second.length - 2; j++) {
      const [[cx, cy], [dx, dy]] = [second[j - 1], second[j]];
      const cross = (bx - ax) * (dy - cy) - (by - ay) * (dx - cx);
      if (Math.abs(cross) < 1e-9) continue;
      const s = ((cx - ax) * (dy - cy) - (cy - ay) * (dx - cx)) / cross;
      const t = ((cx - ax) * (by - ay) - (cy - ay) * (bx - ax)) / cross;
      if (s >= 0 && s <= 1 && t >= 0 && t <= 1) return [i, [ax + s * (bx - ax), ay + s * (by - ay)]];
    }
  }
  return null;
}

/** The same line with a small arch over every other line that it crosses. */
function withJumps(line, others, size) {
  const points = pointsOn(line.d);
  const r = 0.7 * size;
  const hops = others.map((d) => crossingOf(points, pointsOn(d))).filter(Boolean).sort((a, b) => a[0] - b[0]);
  if (!hops.length) return line;
  const far = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]) > r;
  let d = `M${points[0]}`;
  let at = 1;
  for (const [index, spot] of hops) {
    for (; at < index; at++) if (far(points[at], spot)) d += ` L${points[at]}`;
    const [p, q] = [points[index - 1], points[index]];
    const length = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1;
    const [ux, uy] = [((q[0] - p[0]) / length) * r, ((q[1] - p[1]) / length) * r];
    d += ` L${spot[0] - ux},${spot[1] - uy} A${r},${r} 0 0 ${ux >= 0 ? 1 : 0} ${spot[0] + ux},${spot[1] + uy}`;
    while (at < points.length - 1 && !far(points[at], spot)) at++;
  }
  for (; at < points.length; at++) d += ` L${points[at]}`;
  return { ...line, d };
}

/** A flash halfway along a straight line. */
function flash(a, b) {
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  const [u, v] = [(b[0] - a[0]) / length, (b[1] - a[1]) / length];
  const [mx, my] = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const r = Math.min(16, length / 5);
  return [a, [mx + u * r * 0.7 - v * r, my + v * r * 0.7 + u * r], [mx - u * r * 0.7 + v * r, my - v * r * 0.7 - u * r], b];
}

/** An arrow: the way it takes in the picture, or a clear one if there is no picture. */
function route(edge, from, to, flow) {
  const [a, b] = [middle(from.bbox), middle(to.bbox)];
  if (from === to) {
    const [x, y, w] = from.bbox;
    const right = x + w;
    return { d: `M${right - 24},${y} C${right - 24},${y - 44} ${right + 44},${y - 20} ${right},${y + 18}`, at: [right + 14, y - 26] };
  }
  let points = edge.path?.length > 1 ? edge.path : edge.kind === "elbow" ? squareWay(from, to) : null;
  if (!points && edge.kind === "zigzag") points = flash(edgeOf(from, b), edgeOf(to, a));
  if (points) {
    points = points.map((p) => [...p]);
    const last = points.length - 1;
    points[0] = endAt(from, points[0], points[1]);
    points[last] = endAt(to, points[last], points[last - 1]);
    const d = edge.kind === "curved" ? smooth(points) : `M${points.join(" L")}`;
    return { d, at: edge.at || halfway(points) };
  }
  const others = flow.nodes.filter((n) => n !== from && n !== to);
  const runsBack = flow.edges.some((e) => e.from === to.id && e.to === from.id);
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  const normal = [-(b[1] - a[1]) / length, (b[0] - a[0]) / length];
  const bend = (amount) => [
    (a[0] + b[0]) / 2 + normal[0] * amount,
    (a[1] + b[1]) / 2 + normal[1] * amount,
  ];
  const isClear = (point) =>
    !others.some((n) => crosses(a, point, n.bbox) || crosses(point, b, n.bbox));
  let via = runsBack ? bend(34) : edge.kind === "curved" ? bend(Math.min(0.35 * length, 90)) : null;
  if (!via && others.some((n) => crosses(a, b, n.bbox))) {
    const tries = [70, -70, 120, -120, 180, -180, 250, -250].map(bend);
    via = tries.find(isClear) || tries[0];
  }
  const start = edgeOf(from, via || b);
  const end = edgeOf(to, via || a);
  if (!via) {
    return { d: `M${start} L${end}`, at: [(start[0] + end[0]) / 2, (start[1] + end[1]) / 2] };
  }
  const at = [0, 1].map((i) => start[i] / 4 + via[i] / 2 + end[i] / 4);
  return { d: `M${start} Q${via} ${end}`, at };
}

/** A CSS colour as [r, g, b], or null. */
const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
function rgb(color) {
  if (!color || !CSS.supports("color", color)) return null;
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = color;
  probe.fillRect(0, 0, 1, 1);
  return [...probe.getImageData(0, 0, 1, 1).data.slice(0, 3)];
}
const isDark = (color) => {
  const parts = rgb(color);
  return parts !== null && 0.3 * parts[0] + 0.59 * parts[1] + 0.11 * parts[2] < 120;
};
const toHex = (color) => {
  const parts = rgb(color);
  return parts && `#${parts.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
};

function wrap(label, limit) {
  const lines = [""];
  for (const word of label.split(" ")) {
    const last = lines[lines.length - 1];
    if (last && (last + " " + word).length > limit) lines.push(word);
    else lines[lines.length - 1] = last ? `${last} ${word}` : word;
  }
  if (lines.length > 3) lines.splice(3, Infinity, lines.splice(2, 1)[0].slice(0, limit - 1) + "…");
  return lines.slice(0, 3);
}

function show(flow) {
  const known = new Set((page.flow?.nodes || []).map((n) => n.id));
  const isFirst = !page.flow;
  page.flow = flow;
  const canvas = $("canvas");
  const focused = document.activeElement?.closest?.(".step")?.dataset.id;
  const byId = Object.fromEntries(flow.nodes.map((n) => [n.id, n]));
  const exits = (id) => flow.edges.filter((e) => e.from === id).length;
  const look = flow.look || {};
  flow.nodes.forEach((n) => {
    n.drawn = n.shape || (exits(n.id) > 1 ? "decision" : "process");
    n.strokes = strokesOf(n.drawn, n.bbox[2], n.bbox[3]);
    n.rim = n.strokes[0];
  });

  const frames = (flow.frames || []).filter((f) => f.bbox);
  const corners = [
    ...frames.flatMap(({ bbox: [x, y, w, h] }) => [[x, y], [x + w, y + h]]),
    ...flow.nodes.filter((n) => n.note).flatMap(({ bbox: [x, y, w, h] }) => [[x + w + 220, y + h]]),
    ...flow.nodes.flatMap(({ bbox: [x, y, w, h] }) => [[x, y], [x + w, y + h]]),
    ...flow.edges.flatMap((e) => e.path || []),
    ...flow.edges.filter((e) => e.at).flatMap(({ at: [x, y] }) => [[x - 20, y], [x + 20, y]]),
  ];
  const [xs, ys] = [corners.map((p) => p[0]), corners.map((p) => p[1])];
  let [left, right] = [Math.min(...xs) - 50, Math.max(...xs) + 50];
  let [top, bottom] = [Math.min(...ys) - 60, Math.max(...ys) + 40];
  if (page.picture && ($("compare").checked || view.isBeside)) {
    // All of the picture, also where nothing was found in it.
    const [width, height] = page.picture.size;
    const rim = view.isBeside ? 0.03 * Math.max(width, height) : 0;
    [left, top] = [Math.min(left + 40, -rim), Math.min(top + 50, -rim)];
    [right, bottom] = [Math.max(right - 40, width + rim), Math.max(bottom - 30, height + rim)];
  }
  view.fit([left, top, right - left, bottom - top]);

  const heights = flow.nodes.map((n) => n.bbox[3]).sort((a, b) => a - b);
  const size = Math.max(9, Math.min(heights[heights.length >> 1] * 0.27, 40));
  canvas.style.setProperty("--pen", Math.max(1.5, size * 0.125));
  const parts = [make("defs")];
  const tips = new Map();
  /** An arrowhead in the colour of its line. */
  const tipFor = (color) => {
    if (!tips.has(color)) {
      const id = `tip${tips.size}`;
      const tip = make("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" });
      tip.append(make("path", { class: "tip", d: "M0,0 L10,5 L0,10 z" }));
      if (color || isDark(look.page)) tip.firstChild.style.fill = color || "white";
      parts[0].append(tip);
      tips.set(color, id);
    }
    return `url(#${tips.get(color)})`;
  };
  canvas.style.setProperty("--back", look.page || "");
  canvas.classList.toggle("has-page", Boolean(look.page));
  canvas.classList.toggle("on-dark", isDark(look.page));
  if (page.picture) {
    const [width, height] = page.picture.size;
    parts.push(make("image", { class: "picture", href: page.picture.url, width, height }));
  }

  for (const frame of frames) parts.push(drawFrame(frame, size));
  const glow = make("g");
  parts.push(glow);
  const lines = new Map(flow.edges.map((e) => [e, route(e, byId[e.from], byId[e.to], flow)]));
  for (const edge of flow.edges) {
    let line = lines.get(edge);
    if (edge.jump) {
      const others = flow.edges.filter((e) => e !== edge && !e.omitted && !e.continued);
      line = withJumps(line, others.map((e) => lines.get(e).d), size);
    }
    const name = `${byId[edge.from].label} to ${byId[edge.to].label}`;
    const way = make("g", { class: "way", tabindex: 0, role: "button", "aria-label": `Arrow from ${name}` });
    way.dataset.from = edge.from;
    way.dataset.to = edge.to;
    const color = edge.stroke || look.arrow;
    if (color) way.style.setProperty("--line-color", color);
    way.append(make("path", { class: "grip", d: line.d }));
    if (edge.omitted) {
      way.append(...dotsAt(line, edge, byId, size));
    } else if (edge.continued) {
      // The line goes on elsewhere, so it is only hinted at.
      way.append(make("path", { class: "line is-hint", d: line.d, "stroke-dasharray": "1 8" }));
    } else {
      const drawn = make("path", { class: "line", d: line.d, "marker-end": tipFor(color) });
      if (edge.dashed) drawn.setAttribute("stroke-dasharray", "7 5");
      way.append(drawn);
    }
    if (edge.label) {
      wrap(edge.label, 18).forEach((text, i, all) =>
        way.append(make("text", { x: line.at[0], y: line.at[1] + (i - (all.length - 1) / 2) * size, "font-size": size * 0.88 }, text)),
      );
    }
    parts.push(way);
  }

  for (const node of flow.nodes) {
    const [x, y, w, h] = node.bbox;
    const cx = x + (node.drawn === "reel" ? Math.min(w, h) : w) / 2; // the tail of a reel is empty
    const [down, wide] = roomFor(node.drawn);
    if (node.note) parts.push(drawNote(node, flow, size));
    const isMark = ["bar", "dot", "parallel"].includes(node.drawn);
    const step = make("g", { class: `step${isMark ? ` is-${node.drawn}` : ""}`, tabindex: 0, role: "button", "aria-label": `${node.label}. Press Enter to rename.` });
    step.dataset.id = node.id;
    if (!isFirst && !known.has(node.id)) step.classList.add("is-new");
    const [fill, stroke] = [node.fill || look.fill, node.stroke || look.stroke];
    const text = node.text || look.text || (isDark(fill) ? "white" : "");
    for (const [name, value] of [["--fill", fill], ["--stroke", stroke], ["--text", down < 1 ? text : ""]]) {
      if (value) step.style.setProperty(name, value);
    }
    const line = (stroke, close) => stroke.map(([px, py], i) => `${i ? "L" : "M"}${(px + x).toFixed(1)},${(py + y).toFixed(1)}`).join(" ") + (close ? " z" : "");
    const halo = make("path", { class: "halo", d: line(node.rim, true) }); // under all arrows
    halo.dataset.id = node.id;
    if (step.classList.contains("is-new")) halo.classList.add("is-new");
    glow.append(halo);
    step.append(make("path", { class: "shape", d: line(node.rim, true) }));
    node.strokes.slice(1).forEach((s) => step.append(make("path", { class: "inner", d: line(s) })));
    if (isMark) {
      step.append(make("title", {}, node.label));
      parts.push(step);
      continue;
    }
    const room = (w * wide) / (size * 0.52);
    const lines = wrap(node.label, Math.max(6, Math.floor(room)));
    const longest = Math.max(...lines.map((l) => l.length));
    const fit = Math.min(size, size * (Math.max(3, room) / longest), (h * 0.9) / lines.length);
    lines.forEach((l, i) =>
      step.append(make("text", { x: cx, y: y + h * down + (i - (lines.length - 1) / 2) * fit * 1.18, "font-size": fit }, l)),
    );
    parts.push(step);
  }
  canvas.replaceChildren(...parts, ...learned.mark(size));
  $("empty").hidden = true;
  $("stage").hidden = false;
  $("compare-field").hidden = !page.picture;
  $("diagram").classList.remove("is-stale", "is-empty");
  view.showOriginal();
  for (const id of ["copy", "check", "share", "export"]) $(id).disabled = false;
  if (focused) canvas.querySelector(`.step[data-id="${CSS.escape(focused)}"]`)?.focus();
  showStyler();
  followCaret();
  keepVersion();
  tabs.follow();
}

/** A group, a lane or a legend behind the steps, with its name. */
function drawFrame({ kind, label, bbox: [x, y, w, h] }, size) {
  const frame = make("g", { class: `frame is-${kind}` });
  frame.append(make("rect", { x, y, width: w, height: h, rx: kind === "group" ? 4 : 0 }));
  const words = wrap(kind === "key" ? label || "Key" : label || "", Math.max(8, Math.floor(w / (0.5 * size))));
  const middleY = kind === "key" ? y + h / 2 - ((words.length - 1) / 2) * size * 1.2 : y - size * 0.55;
  if (label || kind === "key") {
    words.forEach((text, i) => {
      const lift = kind === "key" ? 0 : words.length - 1;
      const at = kind === "group" ? { x: x + 2, "text-anchor": "start" } : { x: x + w / 2, "text-anchor": "middle" };
      frame.append(make("text", { ...at, y: middleY + (i - lift) * size * 1.2, "font-size": size * 0.95 }, text));
    });
  }
  return frame;
}

/** A remark in an open bracket, on the side of its step where there is room. */
function drawNote(node, flow, size) {
  const [x, y, w, h] = node.bbox;
  const words = wrap(node.note, 22);
  const wide = Math.max(...words.map((l) => l.length)) * size * 0.52 + 14;
  const gap = 34;
  const cy = y + h / 2;
  const isTaken = (left) =>
    flow.nodes.some((n) => n !== node && left < n.bbox[0] + n.bbox[2] && n.bbox[0] < left + wide + gap && y < n.bbox[1] + n.bbox[3] && n.bbox[1] < y + h);
  const isLeft = isTaken(x + w) && !isTaken(x - wide - gap);
  const at = isLeft ? x - gap : x + w + gap;
  const tick = isLeft ? -9 : 9;
  const half = Math.max(0.62 * size * words.length + 4, 0.3 * h);
  const note = make("g", { class: "note-mark" });
  note.append(make("path", { class: "leader", d: `M${isLeft ? x : x + w},${cy} L${at},${cy}` }));
  note.append(make("path", { d: `M${at + tick},${cy - half} L${at},${cy - half} L${at},${cy + half} L${at + tick},${cy + half}` }));
  words.forEach((text, i) =>
    note.append(make("text", { x: at + tick, y: cy + (i - (words.length - 1) / 2) * size * 1.18, "font-size": size * 0.95, "text-anchor": isLeft ? "end" : "start" }, text)),
  );
  return note;
}

/** Three dots for steps that were left out. */
function dotsAt(line, edge, byId, size) {
  const [a, b] = [middle(byId[edge.from].bbox), middle(byId[edge.to].bbox)];
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  return [-1, 0, 1].map((k) =>
    make("circle", { class: "dots", r: size * 0.17, cx: line.at[0] + ((b[0] - a[0]) / length) * k * size * 0.75, cy: line.at[1] + ((b[1] - a[1]) / length) * k * size * 0.75 }),
  );
}

// -- Shapes and colours ----------------------------------------------------------------------

/** What this language cannot say itself. */
const LIMITS = {
  python: "Python has no shapes or colours. They are kept in comments that start with @.",
  javascript: "JavaScript has no shapes or colours. They are kept in comments that start with @.",
  mermaid: "Mermaid places steps itself, so another program shows these shapes and colours in its own layout.",
};
const hasLook = (flow) =>
  Boolean(
    flow.look ||
      flow.frames ||
      flow.nodes.some((n) => n.fill || n.stroke || n.text || n.shape || n.note) ||
      flow.edges.some((e) => e.kind || e.dashed || e.stroke || e.jump || e.omitted || e.continued),
  );

function styledItem() {
  const { step, arrow } = page.styled || {};
  if (step) return page.flow.nodes.find((n) => n.id === step);
  if (arrow) return page.flow.edges.find((e) => e.from === arrow[0] && e.to === arrow[1]);
  return null;
}

function showStyler() {
  const item = page.flow && styledItem();
  const isStep = Boolean(page.styled?.step);
  $("styler").hidden = !item;
  document.querySelectorAll(".way").forEach((w) =>
    w.classList.toggle("is-here", Boolean(item) && !isStep && w.dataset.from === item.from && w.dataset.to === item.to),
  );
  if (!item) return;
  $("styler").querySelectorAll("[data-for]").forEach((f) => (f.hidden = f.dataset.for !== (isStep ? "step" : "arrow")));
  const look = page.flow.look || {};
  $("doubt").hidden = !isStep || !learned.of(item)?.unsure;
  if (isStep) {
    $("shape").value = item.drawn;
    $("fill").value = toHex(item.fill || look.fill) || "#ffffff";
    $("stroke").value = toHex(item.stroke || look.stroke) || "#16233b";
    $("text").value = toHex(item.text || look.text) || (isDark(item.fill || look.fill) ? "#ffffff" : "#16233b");
  } else {
    $("kind").value = item.kind || "straight";
    $("dashed").checked = Boolean(item.dashed);
    $("line").value = toHex(item.stroke || look.arrow) || "#16233b";
    if (document.activeElement !== $("arrow-text")) $("arrow-text").value = item.label || "";
  }
}

/** Change some of the look of the chosen step or arrow, in the code and so in the diagram. Returns whether it worked. */
async function restyle(changes, isTaught = false) {
  const item = styledItem();
  if (!item || waitFor.isBusy) return;
  if (page.problemLine) {
    say("diagram-note", "Fix the marked line first, then change how it looks.", true);
    return;
  }
  const { shape, fill, stroke, text, kind, dashed, label } = item;
  const { step, arrow } = page.styled;
  const look = step ? { shape: shape || item.drawn, fill, stroke, text } : { kind, dashed, stroke, label };
  const turn = ++page.turn;
  try {
    const done = await ask("restyle", {
      code: input.value,
      language: page.language,
      target: step || arrow,
      look: changes ? { ...look, ...changes } : step ? {} : { label },
      previous: page.flow,
    });
    if (turn !== page.turn) return;
    if (done.problem) throw new Error(done.problem.message);
    if (done.code !== input.value) setCode(done.code, true);
    clearTimeout(waiting);
    show(done.flow);
    say("code-note", LIMITS[page.language]);
    if (changes?.shape && !isTaught) {
      await learned.correct(styledItem(), changes.shape);
      show(page.flow);
    }
    return true;
  } catch (error) {
    if (turn === page.turn) say("diagram-note", error.message, true);
  }
}

for (const [value, name] of Object.entries(SYMBOLS)) $("shape").append(new Option(name, value));
for (const id of ["shape", "fill", "stroke", "text", "kind"]) {
  $(id).addEventListener("change", (event) => restyle({ [id]: event.target.value }));
}
$("line").addEventListener("change", (event) => restyle({ stroke: event.target.value }));
$("dashed").addEventListener("change", (event) => restyle({ dashed: event.target.checked }));
$("arrow-text").addEventListener("change", (event) => restyle({ label: event.target.value.trim() }));
$("plain").addEventListener("click", () => restyle(null));
$("turn").addEventListener("click", turnArrow);

/** Make the chosen arrow point the other way. */
async function turnArrow() {
  const { arrow } = page.styled || {};
  if (!arrow || waitFor.isBusy || page.problemLine) return;
  const turn = ++page.turn;
  try {
    const done = await ask("turn", { code: input.value, language: page.language, arrow, previous: page.flow });
    if (turn !== page.turn) return;
    setCode(done.code, true);
    clearTimeout(waiting);
    page.styled = { arrow: [arrow[1], arrow[0]] };
    show(done.flow);
    say("diagram-note", `${describe(done.flow)} The arrow points the other way now.`);
  } catch (error) {
    if (turn === page.turn) say("diagram-note", error.message, true);
  }
}
$("styler").addEventListener("submit", (event) => event.preventDefault());

// -- The editor ------------------------------------------------------------------------------

const input = $("code");
const WORDS = {
  python: "def|return|if|elif|else|for|while|in|is|not|and|or|None|True|False|import|from|class|try|except|finally|with|as|match|case|pass|break|continue|lambda|async|await|raise",
  javascript: "function|return|if|else|for|while|of|in|null|undefined|true|false|const|let|var|new|class|switch|case|default|try|catch|finally|throw|break|continue|async|await|import|export|typeof",
  mermaid: "flowchart|graph|subgraph|end|direction|TD|TB|LR|RL|BT|classDef|class|style|linkStyle|click",
};
const REMARKS = {
  python: '"""[\\s\\S]*?"""|#[^\\n]*',
  javascript: "//[^\\n]*|/\\*[\\s\\S]*?\\*/",
  mermaid: "%%[^\\n]*",
};
const FILES = { python: "flow.py", javascript: "flow.js", mermaid: "flow.mmd" };

const escape = (text) => text.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);

function colour(code) {
  const quoted = `"(?:\\\\.|[^"\\\\\\n])*"`;
  // In Mermaid an apostrophe is just a letter.
  const strings = page.language === "mermaid" ? quoted : `${quoted}|'(?:\\\\.|[^'\\\\\\n])*'|\`[^\`]*\``;
  const pattern = new RegExp(`(${REMARKS[page.language]})|(${strings})|\\b(${WORDS[page.language]})\\b`, "g");
  let html = "";
  let end = 0;
  for (const match of code.matchAll(pattern)) {
    const kind = match[1] ? "remark" : match[2] ? "text" : "word";
    // Close the colour at every line end, so lines can be marked one by one.
    const inside = escape(match[0]).split("\n").map((l) => `<span class="${kind}">${l}</span>`);
    html += escape(code.slice(end, match.index)) + inside.join("\n");
    end = match.index + match[0].length;
  }
  return html + escape(code.slice(end));
}

function paint() {
  const here = page.flow?.nodes.find((n) => n.id === page.here);
  const lines = colour(input.value).split("\n");
  $("paint").innerHTML =
    lines
      .map((line, i) => {
        if (i + 1 === page.problemLine) return `<span class="wrong">${line || " "}</span>`;
        if (page.fresh.has(i + 1)) return `<span class="fresh">${line || " "}</span>`;
        return here && i + 1 === here.line && !page.problemLine ? `<span class="here">${line}</span>` : line;
      })
      .join("\n") + "\n ";
  $("gutter").innerHTML =
    lines.map((_, i) => (i + 1 === page.problemLine ? `<span class="is-wrong">${i + 1}</span>` : i + 1)).join("\n") + "\n ";
  keepScroll();
}

function keepScroll() {
  $("paint").scrollTop = $("gutter").scrollTop = input.scrollTop;
  $("paint").scrollLeft = input.scrollLeft;
}

function setCode(code, canUndo = false) {
  if (canUndo) {
    const active = document.activeElement;
    input.focus();
    input.select();
    if (!document.execCommand("insertText", false, code)) input.value = code;
    if (active === document.body) input.blur();
    else active?.focus?.();
  } else {
    input.value = code;
    input.setSelectionRange(0, 0);
    input.scrollTop = input.scrollLeft = 0;
  }
  page.known = code;
  page.problemLine = 0;
  say("code-note", "Change the code and the diagram follows.");
  paint();
}

/** Which step the caret is in: the last one that starts at or above it. */
function followCaret() {
  const line = input.value.slice(0, input.selectionStart).split("\n").length;
  const steps = [...(page.flow?.nodes || [])].filter((n) => n.line).sort((a, b) => a.line - b.line);
  const above = steps.filter((n) => n.line - 1 <= line);
  page.here = above.length && document.activeElement === input ? above[above.length - 1].id : page.here;
  document.querySelectorAll(".step, .halo").forEach((s) => s.classList.toggle("is-here", s.dataset.id === page.here));
  view.mark();
  paint();
}

/** Put the caret at the start of a line. */
function showLine(line) {
  if (!line) return;
  const start = input.value.split("\n").slice(0, line - 1).join("\n").length + (line > 1 ? 1 : 0);
  input.setSelectionRange(start, start);
  input.scrollTop = Math.max(0, (line - 4) * 21);
}

function goTo(id) {
  const step = page.flow.nodes.find((n) => n.id === id);
  page.here = id;
  page.styled = step ? { step: id } : null;
  showStyler();
  showLine(step?.line);
  document.querySelectorAll(".step, .halo").forEach((s) => s.classList.toggle("is-here", s.dataset.id === id));
  view.mark();
  paint();
}

let waiting;
async function readCode(previous = page.flow) {
  const turn = ++page.turn;
  page.known = input.value;
  try {
    const found = await ask("read", { code: input.value, language: page.language, previous });
    if (turn !== page.turn) return;
    if (found.problem) {
      page.problemLine = found.problem.line;
      $("diagram").classList.add("is-stale");
      say("code-note", `Line ${found.problem.line}. ${found.problem.message}`, true);
      say("diagram-note", page.flow ? "Showing the last version that could be read." : "");
      paint();
      tabs.draw();
      return;
    }
    page.problemLine = 0;
    show(found.flow);
    say("code-note", "The diagram matches the code.");
    say("diagram-note", describe(found.flow));
    tabs.draw();
  } catch (error) {
    if (turn === page.turn) say("code-note", error.message, true);
  }
}

// -- Naming a step ---------------------------------------------------------------------------

let naming = null;
function startNaming(id) {
  if (page.problemLine) {
    say("diagram-note", "Fix the marked line first, then name the step.", true);
    return;
  }
  const step = $("canvas").querySelector(`.step[data-id="${CSS.escape(id)}"]`);
  const shape = step.querySelector(".shape").getBoundingClientRect();
  const pane = $("diagram").getBoundingClientRect();
  naming = id;
  const form = $("namer");
  const width = Math.max(150, shape.width);
  form.style.left = `${shape.left - pane.left + (shape.width - width) / 2}px`;
  form.style.top = `${shape.top - pane.top + shape.height / 2 - 18}px`;
  form.style.width = `${width}px`;
  form.style.height = "36px";
  form.hidden = false;
  $("name").value = page.flow.nodes.find((n) => n.id === id).label;
  $("name").focus();
  $("name").select();
}

async function finishNaming(keep) {
  const id = naming;
  naming = null;
  $("namer").hidden = true;
  const label = $("name").value.trim();
  const step = page.flow.nodes.find((n) => n.id === id);
  if (!keep || !id || !label || label === step.label || waitFor.isBusy) return;
  const turn = ++page.turn;
  try {
    const done = await ask("rename", { code: input.value, language: page.language, node_id: id, label, previous: page.flow });
    if (turn !== page.turn) return;
    if (done.problem) throw new Error(done.problem.message);
    setCode(done.code, true);
    clearTimeout(waiting);
    page.here = done.flow.nodes.find((n) => n.label === label)?.id || null;
    show(done.flow);
    goTo(page.here);
    say("diagram-note", describe(done.flow));
  } catch (error) {
    say("diagram-note", error.message, true);
  }
}

// -- Languages -------------------------------------------------------------------------------

const shapeOf = (flow) =>
  JSON.stringify([
    flow.nodes.map((n) => [n.id, n.label, n.drawn, n.fill, n.stroke, n.text, n.note, Boolean(n.every)]).sort(),
    flow.edges
      .map((e) => [e.from, e.to, e.label, e.kind, ...[e.dashed, e.jump, e.omitted, e.continued].map(Boolean), e.stroke])
      .sort(),
    flow.look,
    (flow.frames || []).map((f) => [f.kind, f.label, f.steps]),
  ]);

async function changeLanguage(language) {
  if (waitFor.isBusy) {
    waitFor.language = language; // for the picture that is being read
    tabs.draw();
    return;
  }
  if (page.problemLine) {
    say("code-note", `Fix line ${page.problemLine} before you change the language.`, true);
    return;
  }
  const was = page.language;
  if (!page.flow) {
    page.language = language;
    paint();
    tabs.draw();
    return;
  }
  clearTimeout(waiting);
  const turn = ++page.turn;
  const left = { code: input.value, shape: shapeOf(page.flow), isOwn: await hasOwnCode(was) };
  if (turn !== page.turn) return;
  page.drafts[was] = left;
  const draft = page.drafts[language];
  const isCurrent = draft?.shape === shapeOf(page.flow);
  const next = isCurrent
    ? { code: draft.code, ...(await ask("read", { code: draft.code, language, previous: page.flow })) }
    : await ask("write", { flow: page.flow, language });
  if (turn !== page.turn) return;
  const seen = tabs.seen[language];
  const fresh = seen === undefined || seen === next.code ? [] : newLines(seen, next.code);
  tabs.seen[was] = page.drafts[was].code;
  tabs.written[was] = page.drafts[was];
  page.language = language;
  setCode(next.code);
  show(next.flow);
  markLines(fresh);
  tabs.draw();
  paint();
  const parts = [
    fresh.length ? `${count(fresh.length, "line")} changed since you last looked at ${LANGUAGES[language]}.` : "Written from the same diagram.",
    page.drafts[was].isOwn ? `Code you added inside steps stays in ${LANGUAGES[was]}.` : "",
    hasLook(next.flow) && !fresh.length ? LIMITS[language] : "",
  ];
  say("code-note", parts.filter(Boolean).join(" "));
}

/** True if there is more in the code than the diagram says, such as what a step does. */
async function hasOwnCode(language) {
  if (language === "mermaid") return false;
  const plain = await ask("write", { flow: page.flow, language });
  return newLines(plain.code, input.value).length > 0;
}

/** Run the code and compare every way through it with the diagram. */
async function testCode() {
  if (waitFor.isBusy) return;
  clearTimeout(waiting);
  await readCode();
  if (page.problemLine || !page.flow) return;
  const turn = page.turn;
  $("check").disabled = true;
  say("code-note", "Testing the code…");
  try {
    const found = await ask("check", { code: input.value, language: page.language, flow: page.flow });
    if (turn === page.turn) say("code-note", found.message, !found.right);
  } catch (error) {
    if (turn === page.turn) say("code-note", error.message, true);
  } finally {
    $("check").disabled = false;
  }
}
$("check").addEventListener("click", testCode);

// -- Wiring ----------------------------------------------------------------------------------

$("open").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => {
  if ($("file").files[0]) openPicture($("file").files[0]);
  $("file").value = "";
});
$("compare").addEventListener("change", (event) => {
  $("diagram").classList.toggle("is-comparing", event.target.checked);
  if (page.flow) show(page.flow);
});

/** The chart in a mermaid.live link. It is packed into the link itself, so nothing is fetched. */
async function unpackLink(text) {
  const packed = /^https:\/\/(?:www\.)?mermaid\.live\/\S*#(pako|base64):([\w+/=-]+)\s*$/.exec(text.trim());
  if (!packed) return null;
  const raw = atob(packed[2].replace(/-/g, "+").replace(/_/g, "/"));
  let stream = new Blob([Uint8Array.from(raw, (c) => c.charCodeAt(0))]).stream();
  if (packed[1] === "pako") stream = stream.pipeThrough(new DecompressionStream("deflate"));
  return JSON.parse(await new Response(stream).text()).code;
}

const isLink = (text) => /^\s*https:\/\/(?:www\.)?mermaid\.live\//.test(text);
const isChart = (text) => /^\s*(?:---[\s\S]*?\n---\s*|%%[^\n]*\s*|```mermaid\s*)*(?:flowchart|graph)\b/.test(text);

/** Show a pasted Mermaid chart in place of what was there. */
async function openChart(text) {
  try {
    const chart = isLink(text) ? await unpackLink(text) : text;
    if (!chart) throw new Error();
    waitFor.stop();
    page.language = "mermaid";
    lessons.beginText();
    forgetPicture();
    tabs.forget();
    page.flow = null;
    setCode(chart.replace(/\s+$/, "\n"), true);
    clearTimeout(waiting);
    await readCode();
  } catch {
    say("code-note", "This mermaid.live link has no chart in it that can be read.", true);
  }
}

const isBoxOpen = () => Boolean(document.querySelector("dialog[open]"));

document.addEventListener("paste", (event) => {
  if (isBoxOpen()) return;
  const text = event.clipboardData.getData("text/plain");
  const target = event.target.closest?.("input, textarea");
  // A chart pasted into the middle of other Mermaid text is an ordinary edit.
  const replaces = target !== input || page.language !== "mermaid" || !input.value.trim();
  if (target !== $("name") && (isLink(text) || (isChart(text) && replaces))) {
    event.preventDefault();
    openChart(text);
    return;
  }
  const file = [...event.clipboardData.files].find((f) => f.type.startsWith("image/"));
  if (!file) return;
  event.preventDefault();
  openPicture(file);
});
let drags = 0;
document.addEventListener("dragenter", () => $("diagram").classList.toggle("is-over", ++drags > 0));
document.addEventListener("dragleave", () => $("diagram").classList.toggle("is-over", --drags > 0));
document.addEventListener("dragover", (event) => event.preventDefault());
document.addEventListener("drop", (event) => {
  event.preventDefault();
  drags = 0;
  $("diagram").classList.remove("is-over");
  if (event.dataTransfer.files[0] && !isBoxOpen()) openPicture(event.dataTransfer.files[0]);
});

input.addEventListener("input", () => {
  page.fresh.clear();
  lessons.edited();
  paint();
  page.turn++; // an answer about older code no longer counts
  clearTimeout(waiting);
  waiting = setTimeout(() => readCode(), 180);
});
input.addEventListener("scroll", keepScroll);
document.addEventListener("selectionchange", () => {
  if (document.activeElement === input) followCaret();
});
let leaveNext = false;
input.addEventListener("keydown", (event) => {
  if (event.key === "Escape") leaveNext = true; // Escape, then Tab, moves out of the editor
  else if (event.key === "Tab" && !event.shiftKey && !leaveNext) {
    event.preventDefault();
    const spaces = page.language === "javascript" ? "  " : "    ";
    document.execCommand("insertText", false, spaces);
  } else leaveNext = false;
});

function chooseArrow(way) {
  page.styled = { arrow: [way.dataset.from, way.dataset.to] };
  showLine(styledItem()?.line);
  showStyler();
  say("diagram-note", way.getAttribute("aria-label") + ".");
}

$("canvas").addEventListener("click", (event) => {
  const step = event.target.closest(".step");
  const way = event.target.closest(".way");
  if (step) goTo(step.dataset.id);
  else if (way) chooseArrow(way);
  else {
    page.styled = null;
    showStyler();
  }
});
$("canvas").addEventListener("dblclick", (event) => {
  const step = event.target.closest(".step");
  if (step) startNaming(step.dataset.id);
  else if (event.target.closest(".way")) $("arrow-text").focus();
  else view.all();
});
$("canvas").addEventListener("keydown", (event) => {
  const step = event.target.closest(".step");
  if (step && (event.key === "Enter" || event.key === "F2")) {
    event.preventDefault();
    startNaming(step.dataset.id);
  }
});
$("canvas").addEventListener("focusin", (event) => {
  const step = event.target.closest(".step");
  const way = event.target.closest(".way");
  if (step) goTo(step.dataset.id);
  else if (way) chooseArrow(way);
});
$("namer").addEventListener("submit", (event) => {
  event.preventDefault();
  finishNaming(true);
});
$("name").addEventListener("blur", () => finishNaming(true));
$("name").addEventListener("keydown", (event) => {
  if (event.key === "Escape") finishNaming(false);
});

$("copy").addEventListener("click", async () => {
  await navigator.clipboard.writeText(input.value);
  say("code-note", "Code copied.");
  lessons.ask("The code is copied.");
});
const divider = $("divider");
const split = (percent) =>
  $("panes").style.setProperty("--split", `${Math.min(75, Math.max(25, percent))}%`);
divider.addEventListener("pointerdown", (event) => divider.setPointerCapture(event.pointerId));
divider.addEventListener("pointermove", (event) => {
  if (divider.hasPointerCapture(event.pointerId)) split((event.clientX / window.innerWidth) * 100);
});
divider.addEventListener("keydown", (event) => {
  const move = { ArrowLeft: -3, ArrowRight: 3 }[event.key];
  if (move) split((divider.getBoundingClientRect().left / window.innerWidth) * 100 + move);
});
