"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const page = {
  flow: null, // what the diagram shows
  language: "python",
  picture: null, // { url, size } of the opened image
  drafts: {}, // code per language, with the shape of the flow it belongs to
  here: null, // the step the caret is in
  problemLine: 0,
  turn: 0, // only the newest answer counts
};

// -- Talking to the engine -------------------------------------------------------------------

async function ask(name, body) {
  const isImage = body instanceof Blob;
  let answer;
  try {
    answer = await fetch(`/api/${name}`, {
      method: "POST",
      headers: { "X-Diagram2code": "1", "Content-Type": isImage ? "image/png" : "application/json" },
      body: isImage ? body : JSON.stringify(body),
    });
  } catch {
    throw new Error("The app has stopped. Start it again with: diagram2code web");
  }
  const data = await answer.json();
  if (!answer.ok) throw new Error(data.error);
  return data;
}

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

async function openPicture(file) {
  const turn = ++page.turn;
  say("diagram-note", "Reading the diagram…");
  try {
    const png = await toPng(file);
    const found = await ask("detect", png);
    const written = await ask("write", { flow: found.flow, language: page.language });
    if (turn !== page.turn) return;
    if (page.picture) URL.revokeObjectURL(page.picture.url);
    page.picture = { url: URL.createObjectURL(png), size: found.size };
    page.drafts = {};
    page.here = null;
    setCode(written.code);
    show(written.flow);
    say("diagram-note", `${describe(written.flow)} Double-click a step to name it.`);
  } catch (error) {
    if (turn === page.turn) say("diagram-note", error.message, true);
  }
}

/** A small order flow, drawn here and then read like any other picture. */
function examplePicture() {
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = 620;
  const pen = canvas.getContext("2d");
  pen.fillStyle = "#fff";
  pen.fillRect(0, 0, 640, 620);
  pen.strokeStyle = pen.fillStyle = "#111";
  pen.lineWidth = 2;
  pen.font = "17px Arial, sans-serif";
  pen.textAlign = "center";
  pen.textBaseline = "middle";
  const box = (x, y, label) => {
    pen.strokeRect(x, y, 150, 62);
    pen.fillText(label, x + 75, y + 31);
  };
  const arrow = (...points) => {
    pen.beginPath();
    points.forEach(([x, y], i) => (i ? pen.lineTo(x, y) : pen.moveTo(x, y)));
    pen.stroke();
    const [[x0, y0], [x1, y1]] = points.slice(-2);
    const angle = Math.atan2(y1 - y0, x1 - x0);
    pen.beginPath();
    pen.moveTo(x1, y1);
    for (const side of [-0.5, 0.5]) {
      pen.lineTo(x1 - 11 * Math.cos(angle + side), y1 - 11 * Math.sin(angle + side));
    }
    pen.fill();
  };
  box(245, 30, "Order received");
  pen.beginPath();
  [[320, 150], [410, 200], [320, 250], [230, 200]].forEach(([x, y], i) =>
    i ? pen.lineTo(x, y) : pen.moveTo(x, y),
  );
  pen.closePath();
  pen.stroke();
  pen.fillText("In stock?", 320, 200);
  box(60, 320, "Reorder item");
  box(430, 320, "Pack order");
  box(430, 470, "Ship order");
  arrow([320, 92], [320, 150]);
  arrow([230, 200], [135, 200], [135, 320]);
  arrow([410, 200], [505, 200], [505, 320]);
  arrow([505, 382], [505, 470]);
  arrow([135, 382], [135, 501], [430, 501]);
  return new Promise((done) => canvas.toBlob(done, "image/png"));
}

// -- Drawing the diagram ---------------------------------------------------------------------

function make(tag, attributes = {}, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

const middle = ([x, y, w, h]) => [x + w / 2, y + h / 2];

/** Where the line from the middle of a step towards a point leaves its outline. */
function edgeOf(step, [px, py]) {
  const [cx, cy] = middle(step.bbox);
  const [dx, dy] = [px - cx, py - cy];
  const [w, h] = [step.bbox[2] / 2, step.bbox[3] / 2];
  if (!dx && !dy) return [cx, cy];
  const reach = step.isChoice
    ? 1 / (Math.abs(dx) / w + Math.abs(dy) / h)
    : Math.min(dx ? w / Math.abs(dx) : Infinity, dy ? h / Math.abs(dy) : Infinity);
  return [cx + dx * reach, cy + dy * reach];
}

function crosses([ax, ay], [bx, by], [x, y, w, h]) {
  for (let i = 1; i < 40; i++) {
    const [px, py] = [ax + ((bx - ax) * i) / 40, ay + ((by - ay) * i) / 40];
    if (px > x - 4 && px < x + w + 4 && py > y - 4 && py < y + h + 4) return true;
  }
  return false;
}

/** An arrow: straight if it can be, bent if a step is in the way or an arrow runs back. */
function route(from, to, flow) {
  const [a, b] = [middle(from.bbox), middle(to.bbox)];
  if (from === to) {
    const [x, y, w] = from.bbox;
    const right = x + w;
    return { d: `M${right - 24},${y} C${right - 24},${y - 44} ${right + 44},${y - 20} ${right},${y + 18}`, at: [right + 14, y - 26] };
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
  let via = runsBack ? bend(34) : null;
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
  flow.nodes.forEach((n) => (n.isChoice = exits(n.id) > 1));

  const left = Math.min(...flow.nodes.map((n) => n.bbox[0])) - 50;
  const top = Math.min(...flow.nodes.map((n) => n.bbox[1])) - 60;
  const right = Math.max(...flow.nodes.map((n) => n.bbox[0] + n.bbox[2])) + 50;
  const bottom = Math.max(...flow.nodes.map((n) => n.bbox[1] + n.bbox[3])) + 40;
  canvas.setAttribute("viewBox", `${left} ${top} ${right - left} ${bottom - top}`);

  const heights = flow.nodes.map((n) => n.bbox[3]).sort((a, b) => a - b);
  const size = Math.max(9, Math.min(heights[heights.length >> 1] * 0.27, 40));
  const parts = [make("defs")];
  const tip = make("marker", { id: "tip", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" });
  tip.append(make("path", { class: "tip", d: "M0,0 L10,5 L0,10 z" }));
  parts[0].append(tip);
  if (page.picture) {
    const [width, height] = page.picture.size;
    parts.push(make("image", { class: "picture", href: page.picture.url, width, height }));
  }

  for (const edge of flow.edges) {
    const line = route(byId[edge.from], byId[edge.to], flow);
    const way = make("g", { class: "way" });
    way.append(make("path", { d: line.d, "marker-end": "url(#tip)" }));
    if (edge.label) {
      way.append(make("text", { x: line.at[0], y: line.at[1], "font-size": size * 0.88 }, edge.label));
    }
    parts.push(way);
  }

  for (const node of flow.nodes) {
    const [x, y, w, h] = node.bbox;
    const [cx, cy] = middle(node.bbox);
    const step = make("g", { class: "step", tabindex: 0, role: "button", "aria-label": `${node.label}. Press Enter to rename.` });
    step.dataset.id = node.id;
    if (!isFirst && !known.has(node.id)) step.classList.add("is-new");
    step.append(
      node.isChoice
        ? make("path", { class: "shape", d: `M${cx},${y} L${x + w},${cy} L${cx},${y + h} L${x},${cy} z` })
        : make("rect", { class: "shape", x, y, width: w, height: h, rx: 2 }),
    );
    const room = (node.isChoice ? w * 0.62 : w * 0.92) / (size * 0.52);
    const lines = wrap(node.label, Math.max(6, Math.floor(room)));
    const longest = Math.max(...lines.map((l) => l.length));
    const fit = Math.min(size, size * (Math.max(6, room) / longest));
    lines.forEach((line, i) =>
      step.append(make("text", { x: cx, y: cy + (i - (lines.length - 1) / 2) * fit * 1.18, "font-size": fit }, line)),
    );
    parts.push(step);
  }
  canvas.replaceChildren(...parts);
  $("empty").hidden = true;
  canvas.toggleAttribute("hidden", false);
  $("compare-field").hidden = !page.picture;
  $("diagram").classList.remove("is-stale");
  $("copy").disabled = $("download").disabled = false;
  if (focused) canvas.querySelector(`[data-id="${CSS.escape(focused)}"]`)?.focus();
  followCaret();
}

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
    active?.focus?.();
  } else {
    input.value = code;
    input.setSelectionRange(0, 0);
    input.scrollTop = input.scrollLeft = 0;
  }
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
  document.querySelectorAll(".step").forEach((s) => s.classList.toggle("is-here", s.dataset.id === page.here));
  paint();
}

function goTo(id) {
  const step = page.flow.nodes.find((n) => n.id === id);
  page.here = id;
  if (step?.line) {
    const start = input.value.split("\n").slice(0, step.line - 1).join("\n").length + (step.line > 1 ? 1 : 0);
    input.setSelectionRange(start, start);
    input.scrollTop = Math.max(0, (step.line - 4) * 21);
  }
  document.querySelectorAll(".step").forEach((s) => s.classList.toggle("is-here", s.dataset.id === id));
  paint();
}

let waiting;
async function readCode() {
  const turn = ++page.turn;
  try {
    const found = await ask("read", { code: input.value, language: page.language, previous: page.flow });
    if (turn !== page.turn) return;
    if (found.problem) {
      page.problemLine = found.problem.line;
      $("diagram").classList.add("is-stale");
      say("code-note", `Line ${found.problem.line}. ${found.problem.message}`, true);
      say("diagram-note", page.flow ? "Showing the last version that could be read." : "");
      paint();
      return;
    }
    page.problemLine = 0;
    show(found.flow);
    say("code-note", "The diagram matches the code.");
    say("diagram-note", describe(found.flow));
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
  const step = $("canvas").querySelector(`[data-id="${CSS.escape(id)}"]`);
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
  if (!keep || !id || !label || label === step.label) return;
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
    flow.nodes.map((n) => [n.id, n.label]).sort(),
    flow.edges.map((e) => [e.from, e.to, e.label]).sort(),
  ]);

async function changeLanguage(language) {
  if (page.problemLine) {
    $("language").value = page.language;
    say("code-note", `Fix line ${page.problemLine} before you change the language.`, true);
    return;
  }
  const was = page.language;
  if (!page.flow) {
    page.language = language;
    return;
  }
  page.drafts[was] = { code: input.value, shape: shapeOf(page.flow) };
  const draft = page.drafts[language];
  const turn = ++page.turn;
  const isCurrent = draft?.shape === shapeOf(page.flow);
  const next = isCurrent
    ? { code: draft.code, ...(await ask("read", { code: draft.code, language, previous: page.flow })) }
    : await ask("write", { flow: page.flow, language });
  if (turn !== page.turn) return;
  page.language = language;
  setCode(next.code);
  show(next.flow);
  if (!isCurrent) {
    const isCode = was !== "mermaid";
    say("code-note", isCode ? "Written from the diagram. Code you added inside steps stays in the other language." : "Written from the diagram.");
  }
}

// -- Wiring ----------------------------------------------------------------------------------

$("open").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => {
  if ($("file").files[0]) openPicture($("file").files[0]);
  $("file").value = "";
});
$("example").addEventListener("click", async () => openPicture(await examplePicture()));
$("language").addEventListener("change", (event) => changeLanguage(event.target.value));
$("compare").addEventListener("change", (event) =>
  $("diagram").classList.toggle("is-comparing", event.target.checked),
);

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
    page.language = $("language").value = "mermaid";
    page.drafts = {};
    page.flow = page.here = null;
    if (page.picture) URL.revokeObjectURL(page.picture.url);
    page.picture = null;
    setCode(chart.replace(/\s+$/, "\n"), true);
    clearTimeout(waiting);
    await readCode();
  } catch {
    say("code-note", "This mermaid.live link has no chart in it that can be read.", true);
  }
}

document.addEventListener("paste", (event) => {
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
  if (event.dataTransfer.files[0]) openPicture(event.dataTransfer.files[0]);
});

input.addEventListener("input", () => {
  paint();
  page.turn++; // an answer about older code no longer counts
  clearTimeout(waiting);
  waiting = setTimeout(readCode, 180);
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

$("canvas").addEventListener("click", (event) => {
  const step = event.target.closest(".step");
  if (step) goTo(step.dataset.id);
});
$("canvas").addEventListener("dblclick", (event) => {
  const step = event.target.closest(".step");
  if (step) startNaming(step.dataset.id);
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
  if (step) goTo(step.dataset.id);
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
});
$("download").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([input.value], { type: "text/plain" }));
  link.download = FILES[page.language];
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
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

paint();
