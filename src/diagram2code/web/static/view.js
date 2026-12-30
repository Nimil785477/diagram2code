// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* Zoom and move. The diagram is an SVG, so this only changes which part of it shows. The original
   picture can stand next to it. Both have the same coordinates, so they always show the same part. */

const view = {
  sheets: [$("canvas"), $("original")],
  whole: null, // [x, y, width, height] of all of the diagram
  part: null, // what shows now, or null for all of it
  moved: false, // the pointer moved the diagram, so its click means nothing
  wantsBeside: false, // the original stands next to the diagram, whenever there is one
  splitBefore: "", // how wide the diagram was before that

  get isBeside() {
    return view.wantsBeside && Boolean(page.picture);
  },

  /** The size of the diagram has changed. */
  fit(box) {
    view.whole = box;
    view.apply();
  },
  apply() {
    for (const sheet of view.sheets) {
      sheet.setAttribute("viewBox", (view.part || view.whole).join(" "));
      sheet.classList.toggle("is-zoomed", Boolean(view.part));
    }
    $("zoom-fit").disabled = !view.part;
    view.moveGrid();
    placeEditor();
  },
  /** The dots behind the diagram move along with it. */
  moveGrid() {
    const place = $("canvas").getScreenCTM();
    if (!place || $("stage").hidden) return;
    const { left, top } = $("canvas").getBoundingClientRect();
    $("stage").style.setProperty("--grid-x", `${(place.e - left).toFixed(1)}px`);
    $("stage").style.setProperty("--grid-y", `${(place.f - top).toFixed(1)}px`);
  },
  /** Draw the original again, or hide it if there is none. */
  showOriginal() {
    $("beside").hidden = !page.picture;
    $("beside").setAttribute("aria-pressed", String(view.isBeside));
    $("original-side").hidden = !view.isBeside;
    $("stage").classList.toggle("is-beside", view.isBeside);
    if (view.isBeside) {
      const [width, height] = page.picture.size;
      $("original").replaceChildren(make("image", { href: page.picture.url, width, height }), make("rect", { class: "spot" }));
      view.mark();
    } else $("original").replaceChildren();
    if (view.whole) view.apply();
  },
  /** Point out the chosen step in the original too. */
  mark() {
    const spot = $("original").querySelector(".spot");
    const step = page.flow?.nodes.find((n) => n.id === page.here);
    spot?.classList.toggle("is-here", Boolean(step));
    if (!spot || !step) return;
    const [x, y, width, height] = step.bbox;
    for (const [name, value] of Object.entries({ x: x - 4, y: y - 4, width: width + 8, height: height + 8 })) spot.setAttribute(name, value);
  },
  toggleBeside() {
    view.wantsBeside = !view.wantsBeside;
    view.part = null;
    // Two pictures need more room than one. The code gets it back afterwards.
    const panes = $("panes").style;
    if (view.wantsBeside) {
      view.splitBefore = panes.getPropertyValue("--split");
      if ((parseFloat(view.splitBefore) || 50) < 66) split(66);
    } else if (panes.getPropertyValue("--split") === "66%") panes.setProperty("--split", view.splitBefore);
    show(page.flow);
  },
  all() {
    view.part = null;
    if (view.whole) view.apply();
  },
  /** Show one step and what is around it. */
  near([x, y, w, h]) {
    const [, , width, height] = view.whole;
    const wide = Math.max(4.5 * w, 6 * h * (width / height));
    if (wide >= width) return view.all();
    const high = (wide * height) / width;
    view.part = [x + w / 2 - wide / 2, y + h / 2 - high / 2, wide, high];
    view.apply();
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
  /** The place in the diagram, or in the original, under a point of the screen. */
  under(event) {
    const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(event.currentTarget.getScreenCTM().inverse());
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

$("beside").addEventListener("click", view.toggleBeside);
new ResizeObserver(() => {
  view.moveGrid();
  placeEditor();
}).observe($("canvas"));

let grabbed = null;
for (const sheet of view.sheets) {
  sheet.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const lines = event.deltaMode === 1 ? 24 : 1;
      view.zoom(Math.exp(-0.0016 * lines * Math.max(-250, Math.min(250, event.deltaY))), view.under(event));
    },
    { passive: false },
  );

  // Pressing the mouse may be the start of a move, so it does not choose anything yet.
  sheet.addEventListener("mousedown", (event) => {
    event.preventDefault();
    document.activeElement?.blur();
  });

  sheet.addEventListener("pointerdown", (event) => {
    view.moved = false;
    if (event.button === 0 && view.whole) grabbed = { id: event.pointerId, x: event.clientX, y: event.clientY, box: view.part || view.whole };
  });
  sheet.addEventListener("pointermove", (event) => {
    if (grabbed?.id !== event.pointerId) return;
    const [dx, dy] = [event.clientX - grabbed.x, event.clientY - grabbed.y];
    if (!view.moved && Math.hypot(dx, dy) < 5) return;
    if (!view.moved) sheet.setPointerCapture(event.pointerId);
    view.moved = true;
    const scale = sheet.getScreenCTM().a;
    const [x, y, w, h] = grabbed.box;
    view.part = [x - dx / scale, y - dy / scale, w, h];
    view.apply();
  });
  for (const name of ["pointerup", "pointercancel"]) sheet.addEventListener(name, () => (grabbed = null));
}
$("original").addEventListener("dblclick", view.all);
// The click that ends a move must not choose a step.
$("canvas").addEventListener(
  "click",
  (event) => {
    if (view.moved) event.stopImmediatePropagation();
    view.moved = false;
  },
  true,
);
