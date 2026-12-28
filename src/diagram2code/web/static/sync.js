// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/*
 * The languages beside each other. All of them are written from the same diagram, so a change in
 * one is a change in all. This shows it: every tab says how many of its lines followed.
 */

const LANGUAGES = { python: "Python", javascript: "JavaScript", mermaid: "Mermaid" };
const others = () => Object.keys(LANGUAGES).filter((l) => l !== page.language);
const inWords = (names) => names.join(" and ");

const tabs = {
  written: {}, // per language: { code, shape }, written from the diagram as it is now
  seen: {}, // per language: the code that was there when the person last looked
  turn: 0,
  soon: 0,

  /** A new diagram: nothing has changed in it yet. */
  forget() {
    tabs.written = {};
    tabs.seen = {};
    tabs.turn++;
    tabs.draw();
  },
  /** The diagram has changed. Write the other languages too, once it is quiet for a moment. */
  follow() {
    clearTimeout(tabs.soon);
    tabs.seen[page.language] = input.value;
    tabs.soon = setTimeout(tabs.write, 250);
  },
  async write() {
    const { flow } = page;
    if (!flow || page.problemLine) return;
    const turn = ++tabs.turn;
    const shape = shapeOf(flow);
    try {
      for (const language of others()) {
        if (tabs.written[language]?.shape === shape) continue;
        const draft = page.drafts[language];
        const code = draft?.shape === shape ? draft.code : (await ask("write", { flow, language })).code;
        if (turn !== tabs.turn) return;
        tabs.written[language] = { code, shape, isLeft: Boolean(draft?.isOwn) && draft.shape !== shape };
        tabs.seen[language] ??= code;
      }
    } catch {
      return; // the pane with the problem says what is wrong
    }
    tabs.draw();
  },
  draw() {
    const changed = [];
    const here = waitFor.language || page.language;
    for (const button of $("languages").children) {
      const { language } = button.dataset;
      const isHere = language === here;
      const { code } = tabs.written[language] || {};
      const isNew = !isHere && code !== undefined && code !== tabs.seen[language];
      const lines = isNew ? newLines(tabs.seen[language], code).length : 0;
      const isWaiting = !isHere && Boolean(page.problemLine) && Boolean(tabs.written[language]);
      button.setAttribute("aria-selected", String(isHere));
      button.tabIndex = isHere ? 0 : -1;
      button.classList.toggle("has-news", isNew && !isWaiting);
      button.querySelector(".tab-sign").textContent = isWaiting ? "waits" : lines ? `${lines} new` : isNew ? "updated" : "";
      if (isNew && !isWaiting) changed.push(LANGUAGES[language]);
    }
    const names = others().filter((l) => tabs.written[l]).map((l) => LANGUAGES[l]);
    const left = others().filter((l) => tabs.written[l]?.isLeft).map((l) => LANGUAGES[l]);
    let message = "";
    if (page.problemLine && names.length) message = `${inWords(names)} wait until line ${page.problemLine} is right.`;
    else if (left.length) message = `${inWords(left)} is written anew. What you had added there is in History.`;
    else if (changed.length) message = `${inWords(changed)} updated too.`;
    else if (names.length) message = "All three say the same.";
    if ($("sync").textContent !== message) $("sync").textContent = message;
    $("sync").classList.toggle("is-new", changed.length > 0 && !page.problemLine);
  },
};

/** The numbers of the lines, from 1, that are in `code` but not in `before`, in their order. */
function newLines(before, code) {
  const [a, b] = [before.split("\n"), code.split("\n")];
  if (a.length * b.length > 4_000_000) return [];
  // The longest run of lines that both have. What is not in it is new.
  const best = Array.from({ length: a.length + 1 }, () => new Uint16Array(b.length + 1));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let k = b.length - 1; k >= 0; k--) {
      best[i][k] = a[i] === b[k] ? best[i + 1][k + 1] + 1 : Math.max(best[i + 1][k], best[i][k + 1]);
    }
  }
  const found = [];
  let i = 0;
  for (let k = 0; k < b.length; k++) {
    while (i < a.length && a[i] !== b[k] && best[i + 1][k] >= best[i][k + 1] && best[i + 1][k] === best[i][k]) i++;
    if (i < a.length && a[i] === b[k]) i++;
    else if (b[k].trim()) found.push(k + 1);
  }
  return found;
}

let fading;
/** Mark lines for a moment, so that the eye finds what is new. */
function markLines(lines) {
  clearTimeout(fading);
  page.fresh = new Set(lines);
  if (!lines.length) return;
  showLine(lines[0]);
  fading = setTimeout(() => {
    page.fresh = new Set();
    paint();
  }, 6000);
}

for (const [language, name] of Object.entries(LANGUAGES)) {
  const button = document.createElement("button");
  Object.assign(button, { type: "button", className: "tab", tabIndex: -1 });
  button.dataset.language = language;
  button.setAttribute("role", "tab");
  const sign = document.createElement("span");
  sign.className = "tab-sign";
  button.append(name, sign);
  button.addEventListener("click", () => {
    if (language !== page.language || waitFor.isBusy) changeLanguage(language);
  });
  $("languages").append(button);
}
$("languages").addEventListener("keydown", (event) => {
  const move = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (!move) return;
  event.preventDefault();
  const all = [...$("languages").children];
  const next = all[(all.indexOf(document.activeElement) + move + all.length) % all.length];
  next.focus();
  next.click();
});
tabs.draw();
