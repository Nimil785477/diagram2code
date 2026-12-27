// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* Zoom and move. The diagram is an SVG, so this only changes which part of it shows. */

const view = {
  whole: null, // [x, y, width, height] of all of the diagram
  part: null, // what shows now, or null for all of it
  moved: false, // the pointer moved the diagram, so its click means nothing

  /** The size of the diagram has changed. */
  fit(box) {
    view.whole = box;
    view.apply();
  },
  apply() {
    $("canvas").setAttribute("viewBox", (view.part || view.whole).join(" "));
    $("canvas").classList.toggle("is-zoomed", Boolean(view.part));
    $("zoom-fit").disabled = !view.part;
  },
  all() {
    view.part = null;
    if (view.whole) view.apply();
  },
  /** Zoom by a factor around a point of the diagram, or around the middle. */
  zoom(factor, point) {
    if (!view.whole) return;
    const [x, y, w, h] = view.part || view.whole;
    const size = Math.min(Math.max(w / factor, view.whole[2] / 40), view.whole[2] * 1.5);
    const scale = size / w;
    const [px, py] = point || [x + w / 2, y + h / 2];
    view.part = [px - (px - x) * scale, py - (py - y) * scale, w * scale, h * scale];
    if (Math.abs(view.part[2] / view.whole[2] - 1) < 0.01 && !point) view.part = null;
    view.apply();
  },
  /** The place in the diagram under a point of the screen. */
  under(event) {
    const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform($("canvas").getScreenCTM().inverse());
    return [x, y];
  },
};

$("zoom-in").addEventListener("click", () => view.zoom(1.3));
$("zoom-out").addEventListener("click", () => view.zoom(1 / 1.3));
$("zoom-fit").addEventListener("click", view.all);
$("full").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $("diagram").requestFullscreen?.();
});
document.addEventListener("fullscreenchange", () => {
  $("full").setAttribute("aria-pressed", String(Boolean(document.fullscreenElement)));
});

$("canvas").addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    const lines = event.deltaMode === 1 ? 24 : 1;
    view.zoom(Math.exp(-0.0016 * lines * Math.max(-250, Math.min(250, event.deltaY))), view.under(event));
  },
  { passive: false },
);

// Pressing the mouse may be the start of a move, so it does not choose anything yet.
$("canvas").addEventListener("mousedown", (event) => {
  event.preventDefault();
  document.activeElement?.blur();
});

let grabbed = null;
$("canvas").addEventListener("pointerdown", (event) => {
  view.moved = false;
  if (event.button === 0 && view.whole) grabbed = { id: event.pointerId, x: event.clientX, y: event.clientY, box: view.part || view.whole };
});
$("canvas").addEventListener("pointermove", (event) => {
  if (grabbed?.id !== event.pointerId) return;
  const [dx, dy] = [event.clientX - grabbed.x, event.clientY - grabbed.y];
  if (!view.moved && Math.hypot(dx, dy) < 5) return;
  if (!view.moved) $("canvas").setPointerCapture(event.pointerId);
  view.moved = true;
  const scale = $("canvas").getScreenCTM().a;
  const [x, y, w, h] = grabbed.box;
  view.part = [x - dx / scale, y - dy / scale, w, h];
  view.apply();
});
for (const name of ["pointerup", "pointercancel"]) $("canvas").addEventListener(name, () => (grabbed = null));
// The click that ends a move must not choose a step.
$("canvas").addEventListener(
  "click",
  (event) => {
    if (view.moved) event.stopImmediatePropagation();
    view.moved = false;
  },
  true,
);
