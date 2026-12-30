// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/*
 * Learning on this device. When a person corrects or confirms a symbol that was read from a
 * picture, a small view of it is kept in this browser. Symbols that look like it are then read the
 * same way, in this picture and in later ones. Nothing of this is sent anywhere.
 */

const MOST_LESSONS = 300;

const learned = {
  seen: new Map(), // the symbols of the open picture, by the place of their step
  last: null, // the lesson that was just learned, and the steps that look the same

  get isOn() {
    return memory.read("teach", true);
  },
  get lessons() {
    const kept = memory.read("taught", []);
    return Array.isArray(kept) ? kept.filter((l) => typeof l?.seen === "string" && l.was in SYMBOLS && l.shape in SYMBOLS) : [];
  },
  /** What is known about the symbol of a step. Steps keep their place when they get another name. */
  of(node) {
    return node && learned.seen.get(node.bbox.join());
  },

  /** Name the symbols in a picture that were taught before. Changes `flow`, and returns how many. */
  async apply({ flow, seen = {} }) {
    const { lessons } = learned;
    if (!learned.isOn || !lessons.length || !Object.keys(seen).length) return 0;
    const { shapes } = await ask("recall", { symbols: seen, lessons }).catch(() => ({ shapes: {} }));
    let changed = 0;
    for (const node of flow.nodes) {
      const shape = shapes[node.id];
      if (!shape) continue;
      seen[node.id].unsure = false;
      if (shape !== node.shape) changed++;
      node.shape = shape;
    }
    return changed;
  },
  /** A picture was read. From now on its symbols can be corrected. */
  begin({ flow, seen = {} }) {
    learned.seen = new Map(flow.nodes.filter((n) => seen[n.id]).map((n) => [n.bbox.join(), { ...seen[n.id] }]));
  },
  forgetPicture() {
    learned.seen = new Map();
    learned.tell(null);
  },

  add(symbols) {
    const known = (lesson) => symbols.some((s) => s.seen === lesson.seen && s.was === lesson.was);
    const kept = learned.lessons.filter((lesson) => !known(lesson));
    const all = [...kept, ...symbols.map(({ seen, was, shape }) => ({ seen, was, shape }))].slice(-MOST_LESSONS);
    while (all.length && !memory.write("taught", all)) all.splice(0, 20); // no room for more
    learned.count();
  },
  drop(test) {
    const left = learned.lessons.filter((lesson) => !test(lesson));
    memory.write("taught", left.length ? left : undefined);
    learned.count();
  },

  /** The person gave a step another symbol. */
  async correct(node, shape) {
    const symbol = learned.of(node);
    if (!symbol) return;
    Object.assign(symbol, { shape, unsure: false });
    if (!learned.isOn) return;
    learned.add([symbol]);
    const others = {};
    for (const n of page.flow.nodes) {
      const other = learned.of(n);
      if (other && other !== symbol && !other.shape && n.drawn !== shape) others[n.id] = other;
    }
    const found = await ask("recall", { symbols: others, lessons: [symbol] });
    learned.tell(symbol, Object.keys(found.shapes));
  },
  /** The person says that a symbol was read right. */
  confirm(node) {
    const symbol = learned.of(node);
    Object.assign(symbol, { shape: node.drawn, unsure: false });
    if (learned.isOn) learned.add([symbol]);
  },
  /**
   * The person says that all of a picture is right. That matters where something else was taught
   * about symbols that were read the same.
   */
  confirmAll() {
    if (!learned.isOn || !page.flow) return;
    const symbols = page.flow.nodes.map((n) => [n, learned.of(n)]).filter(([, symbol]) => symbol);
    const taught = new Set(learned.lessons.filter((l) => l.shape !== l.was).map((l) => l.was));
    const rest = symbols.filter(([node, symbol]) => !symbol.shape && node.drawn === symbol.was && taught.has(symbol.was));
    if (rest.length) learned.add(rest.map(([node, symbol]) => Object.assign(symbol, { shape: node.drawn })));
  },

  // -- What the page says about it --
  /** Say what was just learned, and offer to change the steps that look the same. */
  tell(symbol, alike = []) {
    learned.last = symbol && { symbol, places: alike.map((id) => page.flow.nodes.find((n) => n.id === id).bbox.join()) };
    $("taught").hidden = !symbol;
    if (!symbol) return;
    $("taught-what").textContent = `Learned for next time: ${SYMBOLS[symbol.shape]}.`;
    $("taught-alike").hidden = !alike.length;
    $("taught-alike").textContent = alike.length === 1 ? "1 more looks the same. Change it too" : `${alike.length} more look the same. Change them too`;
  },
  get unsure() {
    return (page.flow?.nodes || []).filter((node) => learned.of(node)?.unsure);
  },
  /** Mark what should be looked at, and how much of it is left. */
  mark(size) {
    const { unsure } = learned;
    $("unsure").hidden = !unsure.length;
    $("unsure-count").textContent = unsure.length;
    $("unsure").setAttribute("aria-label", `Check ${count(unsure.length, "symbol")} that may be wrong`);
    return unsure.map(({ bbox: [x, y, w] }) => {
      const mark = make("g", { class: "unsure-mark", "aria-hidden": "true" });
      mark.append(
        make("circle", { cx: x + w, cy: y, r: size * 0.72 }),
        make("text", { x: x + w, y, "font-size": size }, "?"),
      );
      return mark;
    });
  },
  count() {
    const right = learned.lessons.filter((l) => l.shape !== l.was).length;
    $("learned").textContent = right ? `What it learned (${right})` : "What it learned";
  },
  list() {
    const { lessons, isOn } = learned;
    const kinds = new Map();
    for (const { was, shape } of lessons) {
      const key = `${was} ${shape}`;
      kinds.set(key, { was, shape, times: (kinds.get(key)?.times || 0) + 1 });
    }
    $("learned-list").replaceChildren(
      ...[...kinds.values()].reverse().map(({ was, shape, times }) => {
        const row = document.createElement("div");
        row.className = "lesson";
        const what = document.createElement("span");
        const name = (kind) => SYMBOLS[kind] || "Other";
        what.textContent = was === shape ? `${name(shape)} is right` : `Not ${name(was)} but ${name(shape)}`;
        const often = document.createElement("span");
        often.className = "small";
        often.textContent = count(times, "example");
        const forget = document.createElement("button");
        Object.assign(forget, { type: "button", className: "link", textContent: "Forget" });
        forget.setAttribute("aria-label", `Forget: ${what.textContent}`);
        forget.addEventListener("click", () => {
          learned.drop((l) => l.was === was && l.shape === shape);
          learned.list();
        });
        row.append(what, often, forget);
        return row;
      }),
    );
    $("nothing-learned").hidden = lessons.length > 0;
    $("forget-learned").disabled = !lessons.length;
    $("teach").checked = isOn;
  },
};

/** Show the next symbol that may be wrong. */
function nextUnsure() {
  const { unsure } = learned;
  const at = unsure.findIndex((n) => n.id === page.styled?.step);
  const next = unsure[(at + 1) % unsure.length];
  if (!next) return;
  // Only the original can tell what is right, so it stands next to it, close enough to see.
  if (!view.wantsBeside) view.toggleBeside();
  view.near(next.bbox);
  goTo(next.id);
  $("doubt-yes").focus();
}
$("unsure").addEventListener("click", nextUnsure);
$("doubt-yes").addEventListener("click", () => {
  learned.confirm(styledItem());
  show(page.flow);
  if (learned.unsure.length) {
    nextUnsure();
    return;
  }
  view.all();
  say("diagram-note", "Thank you. That was the last one.");
});

$("taught-no").addEventListener("click", () => {
  const { symbol } = learned.last;
  learned.drop((l) => l.seen === symbol.seen && l.was === symbol.was);
  delete symbol.shape;
  learned.tell(null);
  say("diagram-note", "Changed here only. Nothing was learned from it.");
});
$("taught-alike").addEventListener("click", async () => {
  const { symbol, places } = learned.last;
  learned.tell(null);
  const steps = page.flow.nodes.filter((n) => places.includes(n.bbox.join())).map((n) => n.id);
  for (const id of steps) {
    page.styled = { step: id };
    if (!(await restyle({ shape: symbol.shape }, true))) return;
    Object.assign(learned.of(styledItem()), { shape: symbol.shape, unsure: false });
  }
  show(page.flow);
  say("diagram-note", `${count(steps.length, "more step")} changed.`);
});

$("learned").addEventListener("click", () => {
  learned.list();
  $("learned-box").showModal();
});
$("teach").addEventListener("change", (event) => {
  memory.write("teach", event.target.checked);
  if (!event.target.checked) learned.tell(null);
});
$("forget-learned").addEventListener("click", () => {
  learned.drop(() => true);
  learned.list();
});
learned.count();
