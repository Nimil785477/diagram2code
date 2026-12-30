// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* Links, earlier versions, and the diagram as a file. All of it is made in this browser. */

// -- Small helpers ---------------------------------------------------------------------------

const MOST = 400_000; // characters in a link or an earlier version, when unpacked

/** Bytes as letters that can stand in a link. */
function toLetters(bytes) {
  let text = "";
  for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}
const toBytes = (letters) =>
  Uint8Array.from(atob(letters.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));

async function squeeze(text) {
  const stream = new Blob([text]).stream().pipeThrough(new CompressionStream("deflate"));
  return toLetters(new Uint8Array(await new Response(stream).arrayBuffer()));
}

/** The text again. It stops at a length that no diagram needs, so a small link cannot fill the memory. */
async function unsqueeze(letters) {
  const reader = new Blob([toBytes(letters)]).stream().pipeThrough(new DecompressionStream("deflate")).getReader();
  const words = new TextDecoder();
  let text = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return text;
    text += words.decode(value, { stream: true });
    if (text.length > MOST) throw new Error("This link is too large.");
  }
}

// -- What is kept of a diagram ---------------------------------------------------------------

/** Code, and where everything is. Shapes, colours and words are in the code already. */
function pack() {
  const round = (v) => Math.round(v);
  const { nodes, edges, frames = [] } = page.flow;
  return {
    v: 1,
    language: page.language,
    code: input.value,
    places: {
      nodes: nodes.map(({ id, bbox }) => ({ id, bbox: bbox.map(round) })),
      edges: edges.filter((e) => e.path).map(({ from, to, kind, path, at }) => ({ from, to, kind, path: path.map((p) => p.map(round)), at: at?.map(round) })),
      frames: frames.filter((f) => f.bbox).map(({ kind, steps, bbox }) => ({ kind, steps, bbox: bbox.map(round) })),
    },
  };
}

/** Only what a diagram can have. A link can be written by anyone. */
function checked(packed) {
  const isNumbers = (list, length) => Array.isArray(list) && list.length === length && list.every((v) => Number.isFinite(v) && Math.abs(v) < 1e6);
  const isName = (name) => typeof name === "string" && name.length < 200;
  const list = (items) => (Array.isArray(items) ? items.slice(0, 2000) : []);
  const { language, code, places = {} } = packed || {};
  if (!["python", "javascript", "mermaid"].includes(language) || typeof code !== "string" || code.length > MOST) {
    throw new Error("This link has no diagram in it that can be read.");
  }
  return {
    language,
    code,
    places: {
      nodes: list(places.nodes).filter((n) => isName(n.id) && isNumbers(n.bbox, 4)).map(({ id, bbox }) => ({ id, bbox })),
      edges: list(places.edges)
        .filter((e) => isName(e.from) && isName(e.to) && Array.isArray(e.path) && e.path.length > 1 && e.path.length < 500 && e.path.every((p) => isNumbers(p, 2)))
        .map(({ from, to, kind, path, at }) => ({ from, to, path, ...(isName(kind) && { kind }), ...(isNumbers(at, 2) && { at }) })),
      frames: list(places.frames)
        .filter((f) => isName(f.kind) && Array.isArray(f.steps) && f.steps.every(isName) && isNumbers(f.bbox, 4))
        .map(({ kind, steps, bbox }) => ({ kind, steps, bbox })),
    },
  };
}

/** Put a kept diagram in both panes. */
async function openPacked(packed, picture = null) {
  const { language, code, places } = checked(packed);
  waitFor.stop();
  // It does not belong to the picture that is open now.
  if (picture) lessons.again(packed.lesson);
  else lessons.beginText();
  forgetPicture();
  page.picture = picture;
  tabs.forget();
  page.language = language;
  page.flow = null;
  setCode(code);
  clearTimeout(waiting);
  await readCode(places);
}

// -- Links -----------------------------------------------------------------------------------

async function makeLink() {
  const base = /^https:/.test(location.protocol) ? location.origin + location.pathname : SETTINGS.site;
  return `${base}#diagram:${await squeeze(JSON.stringify(pack()))}`;
}

async function openLink() {
  const chart = /^#chart:([\w-]{1,20000})$/.exec(location.hash); // from the page of symbols
  if (chart) {
    history.replaceState(null, "", location.pathname + location.search);
    await openChart(new TextDecoder().decode(toBytes(chart[1])));
    return;
  }
  const found = /^#diagram:([\w-]+)$/.exec(location.hash);
  if (!found) return;
  history.replaceState(null, "", location.pathname + location.search);
  try {
    let packed;
    try {
      packed = JSON.parse(await unsqueeze(found[1]));
    } catch {
      throw new Error("This link is not complete. Ask for it again.");
    }
    await openPacked(packed);
  } catch (error) {
    say("diagram-note", error.message, true);
  }
}

$("share").addEventListener("click", async () => {
  const link = await makeLink();
  $("link").value = link;
  $("link-note").textContent = link.length > 8000 ? "This diagram is large. Some chat apps cut off links this long." : "";
  $("share-box").showModal();
  $("link").select();
});
$("copy-link").addEventListener("click", async () => {
  await navigator.clipboard.writeText($("link").value);
  $("link-note").textContent = "Link copied.";
});
$("share-box").addEventListener("close", () => lessons.ask("You are sharing this diagram."));

// -- The diagram as a file -------------------------------------------------------------------

const LOOKS = ["fill", "fill-opacity", "stroke", "stroke-width", "stroke-dasharray", "stroke-linecap", "stroke-linejoin", "opacity", "paint-order", "font-size", "text-anchor", "dominant-baseline"];

/** The diagram as an SVG that stands on its own. */
function drawing() {
  const canvas = $("canvas");
  const pane = $("diagram");
  const isComparing = pane.classList.contains("is-comparing");
  pane.classList.remove("is-comparing");
  pane.classList.add("is-export"); // words on arrows have the colour of the page around them
  const copy = canvas.cloneNode(true);
  const [from, to] = [canvas.querySelectorAll("*"), copy.querySelectorAll("*")];
  from.forEach((element, i) => {
    if (element.closest("defs") && element.tagName !== "path") return;
    const look = getComputedStyle(element);
    to[i].removeAttribute("style");
    if (element.tagName === "g") return;
    for (const name of LOOKS) {
      const value = look.getPropertyValue(name);
      if (value && value !== "none" && value !== "normal" && !(name.endsWith("opacity") && value === "1")) to[i].setAttribute(name, value);
      else if (name === "fill") to[i].setAttribute(name, "none");
    }
  });
  pane.classList.remove("is-export");
  if (isComparing) pane.classList.add("is-comparing");
  copy.querySelectorAll(".halo, .grip, .picture, .unsure-mark").forEach((element) => element.remove());
  for (const element of [copy, ...copy.querySelectorAll("*")]) {
    for (const { name } of [...element.attributes]) {
      if (/^(class|tabindex|role|aria-|data-|style$|hidden)/.test(name)) element.removeAttribute(name);
    }
  }
  const [x, y, width, height] = view.whole.map((v) => Math.round(v));
  copy.setAttribute("xmlns", SVG);
  copy.setAttribute("viewBox", `${x} ${y} ${width} ${height}`);
  copy.setAttribute("width", width);
  copy.setAttribute("height", height);
  copy.setAttribute("font-family", "Segoe UI, Helvetica, Arial, sans-serif");
  copy.prepend(make("rect", { x, y, width, height, fill: toHex(page.flow.look?.page) || "#ffffff" }));
  return { text: new XMLSerializer().serializeToString(copy), width, height };
}

async function toPicture() {
  const { text, width, height } = drawing();
  const image = new Image();
  const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" }));
  image.src = url;
  await image.decode();
  const scale = Math.min(Math.max(2, 1200 / Math.max(width, height)), 6000 / Math.max(width, height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  URL.revokeObjectURL(url);
  return new Promise((done) => canvas.toBlob(done, "image/png"));
}

function save(blob, name) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

/** The diagram as a Mermaid chart, whatever the language of the editor. */
async function toMermaid() {
  if (page.language === "mermaid") return input.value;
  return (await ask("write", { flow: page.flow, language: "mermaid" })).code;
}

const EXPORTS = {
  code: () => save(new Blob([input.value], { type: "text/plain" }), FILES[page.language]),
  png: async () => save(await toPicture(), "flowchart.png"),
  svg: () => save(new Blob([drawing().text], { type: "image/svg+xml" }), "flowchart.svg"),
  "copy-picture": async () => {
    await navigator.clipboard.write([new ClipboardItem({ "image/png": toPicture() })]);
    say("diagram-note", "Picture copied.");
  },
  "copy-markdown": async () => {
    await navigator.clipboard.writeText(`\`\`\`mermaid\n${(await toMermaid()).trim()}\n\`\`\`\n`);
    say("diagram-note", "Mermaid copied for Markdown. GitHub, GitLab and Notion draw it.");
  },
  // The chart is packed into the part of the link after #, which browsers do not send.
  live: async () => {
    const tab = window.open("", "_blank");
    const state = JSON.stringify({ code: await toMermaid(), mermaid: '{"theme":"default"}', autoSync: true, updateDiagram: true });
    const address = `https://mermaid.live/edit#pako:${await squeeze(state)}`;
    if (tab) {
      tab.opener = null;
      tab.location = address;
    } else location.href = address;
  },
};
$("export-menu").addEventListener("click", async (event) => {
  const name = event.target.closest("button")?.dataset.export;
  if (!name) return;
  $("export-menu").hidePopover();
  try {
    await EXPORTS[name]();
    lessons.ask("You are taking this diagram with you.");
  } catch {
    say("diagram-note", "This browser does not allow that here. Try a download instead.", true);
  }
});

/** Menus open right under their button, or above it if there is no room below. */
for (const button of document.querySelectorAll("[popovertarget]")) {
  const menu = $(button.getAttribute("popovertarget"));
  button.addEventListener("click", () => (menu.opener = button));
  if (menu.isPlaced) continue;
  menu.isPlaced = true;
  menu.addEventListener("beforetoggle", () => {
    const { left, bottom } = (menu.opener || button).getBoundingClientRect();
    menu.style.left = `${left}px`;
    menu.style.top = `${bottom + 6}px`;
  });
  menu.addEventListener("toggle", (event) => {
    if (event.newState !== "open") return;
    const { left, top, bottom } = (menu.opener || button).getBoundingClientRect();
    const { width, height } = menu.getBoundingClientRect();
    const isBelow = bottom + 6 + height <= window.innerHeight - 8;
    menu.style.left = `${Math.max(8, Math.min(left, window.innerWidth - width - 8))}px`;
    menu.style.top = `${Math.max(8, isBelow ? bottom + 6 : top - height - 6 > 8 ? top - height - 6 : window.innerHeight - height - 8)}px`;
  });
}
