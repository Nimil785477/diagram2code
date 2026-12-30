// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* The edit box beside a chosen step, arrow or frame: shape, colours, text, arrows, delete. Every
   change is made in the code, so the diagram, the code and the other languages stay the same. */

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

const KINDS = {
  straight: ["Straight", "M3 15 21 5"],
  elbow: ["Square corners", "M3 16h9V5h9"],
  curved: ["Curved", "M3 16c10 0 7-11 18-11"],
  zigzag: ["Zigzag, sent far", "M3 15 13 8 11 13 21 5"],
};
const TEXTLESS = ["bar", "dot", "parallel"]; // symbols that show no text
const isUnnamed = (label) => /^(Step \d+|Fork|Join|Junction)$/.test(label); // named by the app

// -- What is chosen --------------------------------------------------------------------------

function itemOf({ step, arrow, frame } = {}) {
  if (step) return page.flow.nodes.find((n) => n.id === step);
  if (arrow) return page.flow.edges.find((e) => e.from === arrow[0] && e.to === arrow[1]);
  return frame === undefined ? null : page.flow.frames?.[frame];
}
const styledItem = () => itemOf(page.styled || {});
const kindOf = (styled) => (styled?.step ? "step" : styled?.arrow ? "arrow" : "frame");
const labelOf = (id) => page.flow.nodes.find((n) => n.id === id).label;

function chooseFrame(at) {
  page.styled = { frame: at };
  showEditor();
}

function unchoose() {
  page.styled = null;
  showEditor();
}

/** The colours of the chosen part as they are drawn now, with those of the whole chart. */
function colorsOf(item, kind) {
  const look = page.flow.look || {};
  if (kind === "arrow") return { line: toHex(item.stroke || look.arrow) || "#16233b" };
  const fill = item.fill || look.fill;
  return {
    fill: toHex(fill) || "#ffffff",
    stroke: toHex(item.stroke || look.stroke) || "#16233b",
    text: toHex(item.text || look.text) || (isDark(fill) ? "#ffffff" : "#16233b"),
  };
}

function showEditor() {
  const item = page.flow && styledItem();
  const kind = kindOf(page.styled);
  $("editor").hidden = !item;
  document.querySelectorAll(".way").forEach((w) =>
    w.classList.toggle("is-here", Boolean(item) && kind === "arrow" && w.dataset.from === item.from && w.dataset.to === item.to),
  );
  document.querySelectorAll(".frame").forEach((f) => f.classList.toggle("is-here", Boolean(item) && kind === "frame" && Number(f.dataset.at) === page.styled.frame));
  if (!item) return;
  $("editor").querySelectorAll("[data-for]").forEach((part) => (part.hidden = !part.dataset.for.split(" ").includes(kind)));
  $("doubt").hidden = kind !== "step" || !learned.of(item)?.unsure;
  if (kind !== "frame") {
    for (const [name, value] of Object.entries(colorsOf(item, kind))) $(name).style.setProperty("--swatch", value);
  }
  if (kind === "step") {
    $("shape").firstElementChild.replaceWith(symbolIcon(item.drawn));
    $("shape").setAttribute("aria-label", `Shape: ${SYMBOLS[item.drawn]}`);
    $("words").hidden = TEXTLESS.includes(item.drawn);
    $("words-name").textContent = isUnnamed(item.label) ? "Add text" : "Edit text";
    $("labels").hidden = !page.flow.edges.some((e) => e.from === item.id);
    $("labels-name").textContent = "Labels";
  } else if (kind === "arrow") {
    $("kind-line").setAttribute("d", KINDS[item.kind || "straight"][1]);
    $("kind").setAttribute("aria-label", `Line: ${KINDS[item.kind || "straight"][0]}`);
    $("dashed").setAttribute("aria-pressed", String(Boolean(item.dashed)));
    $("labels-name").textContent = item.label ? "Edit text" : "Add text";
  }
  $("remove").setAttribute("aria-label", `Delete this ${kind}`);
  placeEditor();
}

/** Put the box above what is chosen, or below it if there is no room. On a phone it lies at the bottom. */
function placeEditor() {
  const box = $("editor");
  if (box.hidden || !page.flow) return;
  const { step, arrow, frame } = page.styled || {};
  const find = (query) => $("canvas").querySelector(query)?.getBoundingClientRect();
  const id = (name) => CSS.escape(name);
  const spot = step
    ? find(`.step[data-id="${id(step)}"] .shape`)
    : arrow
      ? find(`.way[data-from="${id(arrow[0])}"][data-to="${id(arrow[1])}"] .grip`)
      : find(`.frame[data-at="${frame}"] .rim`);
  if (!spot) return;
  const pane = $("diagram").getBoundingClientRect();
  const canvas = $("canvas").getBoundingClientRect();
  const isLow = pane.width < 520;
  box.classList.toggle("is-low", isLow);
  if (isLow) {
    box.style.left = box.style.top = "";
    return;
  }
  const [wide, high, gap] = [box.offsetWidth, box.offsetHeight, 12];
  const above = spot.top - canvas.top - high - gap;
  const below = spot.bottom - canvas.top + gap;
  const most = canvas.height - high - 10;
  const top = above >= 52 ? above : below <= most ? below : Math.max(above, 8);
  // Next to the original picture it stays on its own side, so that both can be compared.
  const least = Math.max(8, Math.min(canvas.left - pane.left + 8, pane.width - wide - 8));
  const left = (spot.left + spot.right) / 2 - pane.left - wide / 2;
  box.style.left = `${Math.max(least, Math.min(left, pane.width - wide - 8))}px`;
  box.style.top = `${canvas.top - pane.top + Math.max(8, Math.min(top, most))}px`;
}

// -- Changing it -----------------------------------------------------------------------------

/** Diagrams from before the last changes. Typing in the code starts anew: Ctrl+Z works there. */
const undo = {
  past: [],
  future: [],
  isOurs: false, // the app writes the code, not the person

  now: () => ({ code: input.value, flow: page.flow }),
  keep(before) {
    undo.past = [...undo.past, before].slice(-100);
    undo.future = [];
    undo.draw();
  },
  forget() {
    undo.past = [];
    undo.future = [];
    undo.draw();
  },
  draw() {
    $("undo").disabled = !undo.past.length;
    $("redo").disabled = !undo.future.length;
  },
  go(from, to) {
    if (!from.length || waitFor.isBusy) return;
    to.push(undo.now());
    const { code, flow } = from.pop();
    page.turn++; // nothing that was asked before counts any more
    page.styled = null;
    learned.tell(null);
    setCode(code, true);
    clearTimeout(waiting);
    show(flow);
    say("diagram-note", describe(flow));
    undo.draw();
  },
  back: () => undo.go(undo.past, undo.future),
  again: () => undo.go(undo.future, undo.past),
};

/** Let the engine change the code. Returns its answer, or nothing if that did not work. */
async function change(call, details) {
  if (!page.flow || waitFor.isBusy) return;
  if (page.problemLine) {
    say("diagram-note", "Fix the marked line first, then change the diagram.", true);
    return;
  }
  const before = undo.now();
  const turn = ++page.turn;
  try {
    const done = await ask(call, { code: input.value, language: page.language, previous: page.flow, ...details });
    if (turn !== page.turn) return;
    if (done.problem) throw new Error(done.problem.message);
    if (done.code !== input.value) {
      setCode(done.code, true);
      undo.keep(before);
    }
    clearTimeout(waiting);
    return done;
  } catch (error) {
    if (turn === page.turn) say("diagram-note", error.message, true);
  }
}

/** Change some of the look of a step or arrow, or reset it. Returns whether it worked. */
async function restyle(changes, isTaught = false, styled = page.styled) {
  const item = page.flow && itemOf(styled || {});
  if (!item || styled.frame !== undefined) return;
  const { shape, fill, stroke, text, kind, dashed, label } = item;
  const { step, arrow } = styled;
  const look = step ? { shape: shape || item.drawn, fill, stroke, text } : { kind, dashed, stroke, label };
  const done = await change("restyle", {
    target: step || arrow,
    look: changes ? { ...look, ...changes } : step ? {} : { label },
  });
  if (!done) {
    if (page.flow) show(page.flow); // without what was only tried
    return;
  }
  show(done.flow);
  say("code-note", LIMITS[page.language]);
  if (changes?.shape && !isTaught) {
    await learned.correct(styledItem(), changes.shape);
    show(page.flow);
  }
  return true;
}

/** Make the chosen arrow point the other way. */
async function turnArrow() {
  const { arrow } = page.styled || {};
  const done = arrow && (await change("turn", { arrow }));
  if (!done) return;
  page.styled = { arrow: [arrow[1], arrow[0]] };
  show(done.flow);
  say("diagram-note", `${describe(done.flow)} The arrow points the other way now.`);
}

/** Delete what is chosen. */
async function removeChosen() {
  const { styled } = page;
  const item = page.flow && styledItem();
  if (!item) return;
  const kind = kindOf(styled);
  const target = styled.step || styled.arrow || { frame: styled.frame };
  const done = await change("remove", { target });
  if (!done) return;
  page.styled = null;
  if (page.here === styled.step) page.here = null;
  learned.tell(null);
  show(done.flow);
  const what = { step: `“${item.label}”`, arrow: "The arrow", frame: "The frame" }[kind];
  const [from, to] = (done.joined || []).map(labelOf);
  say("diagram-note", `${what} is deleted.${from ? ` “${from}” leads to “${to}” now.` : ""} Undo brings it back.`);
}

// -- Text ------------------------------------------------------------------------------------

let naming = null;
function startNaming(id) {
  if (page.problemLine) {
    say("diagram-note", "Fix the marked line first, then change the text.", true);
    return;
  }
  const step = page.flow.nodes.find((n) => n.id === id);
  if (TEXTLESS.includes(step.drawn)) return;
  const drawn = $("canvas").querySelector(`.step[data-id="${CSS.escape(id)}"] .shape`).getBoundingClientRect();
  const pane = $("diagram").getBoundingClientRect();
  naming = id;
  const form = $("namer");
  const width = Math.max(170, drawn.width);
  form.style.left = `${Math.max(8, drawn.left - pane.left + (drawn.width - width) / 2)}px`;
  form.style.top = `${drawn.top - pane.top + drawn.height / 2 - 19}px`;
  form.style.width = `${width}px`;
  form.hidden = false;
  $("name").value = isUnnamed(step.label) ? "" : step.label;
  $("name").focus();
  $("name").select();
}

async function finishNaming(keep) {
  const id = naming;
  naming = null;
  $("namer").hidden = true;
  const label = $("name").value.trim();
  const step = page.flow.nodes.find((n) => n.id === id);
  if (!keep || !id || !label || label === step.label) return;
  const done = await change("rename", { node_id: id, label });
  if (!done) return;
  const place = step.bbox.join();
  page.here = done.flow.nodes.find((n) => n.bbox.join() === place)?.id || null;
  show(done.flow);
  goTo(page.here);
  say("diagram-note", describe(done.flow));
}

/** The text on the arrow that is chosen, or on all arrows that leave the chosen step. */
function fillLabels() {
  const { step, arrow } = page.styled || {};
  const ways = step ? page.flow.edges.filter((e) => e.from === step) : [itemOf({ arrow })];
  $("label-rows").replaceChildren(
    ...ways.map((edge) => {
      const row = document.createElement("div");
      row.className = "label-row";
      const name = document.createElement("span");
      name.textContent = step ? `To ${labelOf(edge.to)}` : `${labelOf(edge.from)} to ${labelOf(edge.to)}`;
      const field = Object.assign(document.createElement("input"), { type: "text", maxLength: 48, value: edge.label || "", placeholder: "Text on the arrow", autocomplete: "off" });
      field.setAttribute("aria-label", `Text on the arrow, ${name.textContent}`);
      const put = () => {
        const label = field.value.trim();
        if (label !== (itemOf({ arrow: [edge.from, edge.to] })?.label || "")) restyle({ label }, false, { arrow: [edge.from, edge.to] });
      };
      field.addEventListener("change", put);
      field.addEventListener("keydown", (event) => {
        if (event.key !== "Enter") return;
        put();
        $("labels-menu").hidePopover();
      });
      const quick = ["Yes", "No"].map((word) => {
        const button = Object.assign(document.createElement("button"), { type: "button", className: "chip", textContent: word });
        button.addEventListener("click", () => {
          field.value = word;
          put();
        });
        return button;
      });
      row.append(name, field, ...quick);
      return row;
    }),
  );
}

function openLabels() {
  if (!$("labels-menu").matches(":popover-open")) $("labels").click();
}

// -- Wiring ----------------------------------------------------------------------------------

/** A small drawing of a flowchart symbol. */
function symbolIcon(shape) {
  const [w, h] = ["circle", "stop", "sum", "or", "dot", "reel", "collate"].includes(shape) ? [18, 18] : ["bar", "parallel"].includes(shape) ? [24, 7] : [24, 16];
  const icon = make("svg", { viewBox: `-2 ${h / 2 - 11} ${w + 4} 22`, class: `symbol-icon${["bar", "dot"].includes(shape) ? " is-solid" : ""}`, "aria-hidden": "true" });
  for (const stroke of strokesOf(shape, w, h)) icon.append(make("path", { d: `M${stroke.map((p) => p.map((v) => v.toFixed(1))).join(" L")}` }));
  return icon;
}

const choice = (icon, name, choose) => {
  const button = document.createElement("button");
  button.type = "button";
  button.append(icon, Object.assign(document.createElement("span"), { textContent: name }));
  button.addEventListener("click", choose);
  return button;
};
$("shape-choices").append(
  ...Object.entries(SYMBOLS).map(([shape, name]) => {
    const button = choice(symbolIcon(shape), name, () => {
      $("shape-menu").hidePopover();
      restyle({ shape });
    });
    button.dataset.shape = shape;
    return button;
  }),
);
$("kind-menu").append(
  ...Object.entries(KINDS).map(([kind, [name, d]]) => {
    const icon = make("svg", { viewBox: "0 0 24 21", "aria-hidden": "true" });
    icon.append(make("path", { d }));
    const button = choice(icon, name, () => {
      $("kind-menu").hidePopover();
      restyle({ kind });
    });
    button.dataset.kind = kind;
    return button;
  }),
);
/** Show in a menu which of its choices is the one now. */
const markChoice = (menu, name, value) =>
  $(menu).querySelectorAll(`[data-${name}]`).forEach((button) => button.setAttribute("aria-pressed", String(button.dataset[name] === value)));
$("shape").addEventListener("click", () => markChoice("shape-menu", "shape", styledItem().drawn));
$("kind").addEventListener("click", () => markChoice("kind-menu", "kind", styledItem().kind || "straight"));
$("labels").addEventListener("click", fillLabels);
$("labels-menu").addEventListener("toggle", (event) => {
  if (event.newState === "open") $("label-rows").querySelector("input")?.select();
});
$("words").addEventListener("click", () => startNaming(page.styled.step));
$("dashed").addEventListener("click", () => restyle({ dashed: !styledItem().dashed }));
$("turn").addEventListener("click", turnArrow);
$("plain").addEventListener("click", () => restyle(null));
$("remove").addEventListener("click", removeChosen);
$("undo").addEventListener("click", undo.back);
$("redo").addEventListener("click", undo.again);

$("namer").addEventListener("submit", (event) => {
  event.preventDefault();
  finishNaming(true);
});
$("name").addEventListener("blur", () => finishNaming(true));
$("name").addEventListener("keydown", (event) => {
  if (event.key === "Escape") finishNaming(false);
});

// Keys for the diagram. In a text field and in the code they keep their usual meaning.
document.addEventListener("keydown", (event) => {
  if (event.target.closest?.("input, textarea, select, [popover]") || isBoxOpen()) return;
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && (key === "z" || key === "y")) {
    event.preventDefault();
    if (key === "y" || event.shiftKey) undo.again();
    else undo.back();
  } else if ((key === "delete" || key === "backspace") && page.styled) {
    event.preventDefault();
    removeChosen();
  } else if (key === "escape" && page.styled && !document.fullscreenElement) {
    // The same key closes an open menu first.
    if (!document.querySelector(":popover-open") && performance.now() - menuClosed > 300) unchoose();
  }
});
let menuClosed = -1000;
document.addEventListener("beforetoggle", (event) => event.newState === "closed" && (menuClosed = performance.now()), true);
