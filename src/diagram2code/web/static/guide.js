// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

const $ = (id) => document.getElementById(id);
const groups = TERMS.filter((t) => t.group).map((t) => t.group);
let last = "";
const terms = [];
for (const term of TERMS) {
  if (term.group) last = term.group;
  else terms.push({ ...term, group: last });
}
const byId = Object.fromEntries(terms.map((t) => [t.id, t]));

// -- Drawing a symbol ------------------------------------------------------------------------

/* Words inside the drawings. All of this is our own text, so it can be put together as SVG. */
const WORDS = {
  start: "Start", end: "End", process: "Pack order", io: "Read qty", decision: "Qty > 0?", sub: "Get tax", on: "A", off: "P3-B",
  branch: "≥ 10", transfer: "Call", loopin: "Rows", loopout: "Rows", prep: "i = 0", delay: "5 min", entry: "Type ID", manual: "Wrap",
  db: "Orders", doc: "Receipt", display: "Total", alternate: "Email copy",
};
const OPEN = ["omit", "note", "tele", "parallel", "group"]; // drawn without a fill
let drawn = 0;

const write = (text, x, y, size = 13) => `<text x="${x}" y="${y}" font-size="${size}">${text.replace(">", "&gt;")}</text>`;

function draw({ id, path, name }, isHidden = false) {
  const tip = `tip${drawn++}`;
  const end = `marker-end="url(#${tip})"`;
  const isLine = /^[!@]/.test(path);
  let d = path.replace(/^[!@]/, "");
  let extra = "";
  if (path[0] === "@") {
    extra = '<rect class="solid" x="16" y="35" width="148" height="10" rx="2"/>';
    const many = id === "fork" ? ["M28 45V85", "M90 45V85", "M152 45V85"] : ["M28 5V35", "M90 5V35", "M152 5V35"];
    extra += many.map((line) => `<path d="${line}" ${end}/>`).join("");
    d = id === "fork" ? "M90 5V35" : "M90 45V89";
  }
  if (id === "dot") extra = '<circle class="solid" cx="90" cy="50" r="6"/>';
  if (id === "group") extra = `<rect class="paper" x="23" y="35" width="47" height="30"/><rect class="paper" x="110" y="35" width="47" height="30"/><path d="M70 50H109" ${end}/>`;
  if (id === "lane") extra = `${write("Sales", 51, 27, 11)}${write("Packing", 129, 27, 11)}<rect class="paper" x="28" y="51" width="44" height="24"/><rect class="paper" x="108" y="51" width="44" height="24"/><path d="M72 63H107" ${end}/>`;
  const word = WORDS[id];
  if (word && (!isHidden || ["on", "off", "branch"].includes(id))) {
    extra += write(word, id === "transfer" ? 74 : 90, id === "branch" ? 44 : id === "off" ? 50 : 55, id === "on" ? 20 : 13);
  }
  const kinds = [isLine || OPEN.includes(id) ? "" : "paper", id === "omit" ? "dots" : "", ["group", "dash"].includes(id) ? "dashed" : ""].join(" ");
  const ends = (isLine && id !== "dash" ? end : "") + (id === "double" ? ` marker-start="url(#${tip})"` : "");
  return `<svg class="symbol" viewBox="0 0 180 100" role="img" aria-label="${isHidden ? "A symbol to name" : name}"><defs><marker id="${tip}" orient="auto-start-reverse" markerWidth="6" markerHeight="6" refX="5.6" refY="3"><path class="tip" d="M0 0L6 3 0 6Z"/></marker></defs><path class="${kinds.trim()}" d="${d}" ${ends}/>${extra}</svg>`;
}

// -- The sheet of symbols --------------------------------------------------------------------

/* Other words people search for. */
const ALSO = {
  start: "terminator begin terminal", end: "terminator finish terminal", io: "input output i/o parallelogram", sub: "function procedure",
  flow: "arrow connector link", on: "continuation", off: "continuation", db: "cylinder sql", curve: "curvy arrow bezier", return: "cycle while for loop",
  doc: "paper file", or: "boolean", fork: "concurrent", join: "synchronize", prep: "initialise hexagon", entry: "keyboard", note: "comment", cross: "intersection",
};
let chosen = null;

function letters(text) {
  let all = "";
  for (const byte of new TextEncoder().encode(text)) all += String.fromCharCode(byte);
  return btoa(all).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function choose(id, isByPerson = false) {
  const term = byId[id];
  chosen = id;
  document.querySelectorAll(".tile").forEach((tile) => tile.setAttribute("aria-current", String(tile.dataset.id === id)));
  $("one-picture").innerHTML = draw(term);
  $("one-name").textContent = term.name;
  $("one-meaning").textContent = term.meaning;
  $("one-look").textContent = term.look;
  $("one-link").textContent = term.link;
  $("one-example").textContent = term.example;
  $("one-code").textContent = term.code;
  $("one-open").href = `index.html#chart:${letters(term.chart)}`;
  if (isByPerson) history.replaceState(null, "", `#${id}`);
}

function list() {
  const words = $("search").value.toLowerCase().trim().split(/\s+/);
  const fits = (t) => words.every((w) => [t.name, t.meaning, t.look, t.link, t.example, t.code, ALSO[t.id], t.group].join(" ").toLowerCase().includes(w));
  const found = terms.filter(fits);
  $("count").textContent = found.length ? `${found.length} of ${terms.length}` : "Nothing found. Try a shorter word, such as wavy or wait.";
  $("sheet").replaceChildren(
    ...groups
      .filter((group) => found.some((t) => t.group === group))
      .map((group) => {
        const section = document.createElement("section");
        const title = document.createElement("h3");
        title.textContent = group;
        const tiles = document.createElement("div");
        tiles.className = "tiles";
        for (const term of found.filter((t) => t.group === group)) {
          const tile = document.createElement("button");
          tile.type = "button";
          tile.className = "tile";
          tile.dataset.id = term.id;
          tile.setAttribute("aria-current", String(term.id === chosen));
          tile.innerHTML = draw(term);
          const name = document.createElement("span");
          name.textContent = term.name;
          tile.append(name);
          tile.addEventListener("click", () => choose(term.id, true));
          tiles.append(tile);
        }
        section.append(title, tiles);
        return section;
      }),
  );
  if (found.length && !found.some((t) => t.id === chosen)) choose(found[0].id);
}
$("search").addEventListener("input", list);
list();
if (byId[location.hash.slice(1)]) choose(location.hash.slice(1));

// -- The walk through an example -------------------------------------------------------------

const STEPS = [
  ["Start", "M130 12H210A19 19 0 0 1 210 50H130A19 19 0 0 1 130 12Z", 31],
  ["Read quantity", "M100 78H262L240 122H78Z", 100],
  ["Qty &gt; 0?", "M170 151L256 203 170 255 84 203Z", 203],
  ["Total = qty × $5", "M83 290H257V334H83Z", 312],
  ["Show total", "M100 364H262L240 408H78Z", 386],
  ["End", "M130 440H210A19 19 0 0 1 210 478H130A19 19 0 0 1 130 440Z", 459],
];
const WAYS = ["M170 50V77", "M170 122V150", "M170 255V289", "M170 334V363", "M170 408V439", "M256 203C377 203 377 100 252 100"];
const walk = { hasMistake: true, at: 0 };

function showWalk() {
  const order = walk.hasMistake ? [0, 1, 2, 1, 2, 3, 4, 5] : [0, 1, 2, 3, 4, 5];
  const here = order[walk.at];
  const isZero = walk.hasMistake && walk.at < 3;
  const before = order[walk.at - 1];
  const way = walk.at === 0 ? -1 : before === 2 && here === 1 ? 5 : before;
  $("walk-chart").innerHTML =
    `<svg class="symbol" viewBox="0 0 390 494" role="img" aria-label="Flowchart that checks a quantity. Now at ${STEPS[here][0]}"><defs><marker id="walk-tip" orient="auto" markerWidth="6" markerHeight="6" refX="5.7" refY="3"><path class="tip" d="M0 0L6 3 0 6Z"/></marker></defs>` +
    WAYS.map((d, i) => `<path d="${d}" class="${i === way ? "is-here" : ""}" marker-end="url(#walk-tip)"/>`).join("") +
    STEPS.map(([name, d, y], i) => `<path class="paper ${i === here ? "is-here" : ""}" d="${d}"/>${write(name, 170, y + 5, 15)}`).join("") +
    `${write("Yes", 188, 278, 15)}${write("No", 300, 220, 15)}</svg>`;
  $("walk-text").textContent = [
    "The order starts.",
    `Read ${isZero ? "0" : "3"} as the quantity.`,
    isZero ? "Zero is not enough. Follow No, back to the input." : "Three is fine. Follow Yes to the price.",
    "3 times $5 is $15.",
    "Show $15 to the customer.",
    "Done.",
  ][here];
  $("walk-count").textContent = `Step ${walk.at + 1} of ${order.length}`;
  $("walk-back").disabled = walk.at === 0;
  $("walk-next").disabled = walk.at === order.length - 1;
  $("walk-right").setAttribute("aria-pressed", String(!walk.hasMistake));
  $("walk-wrong").setAttribute("aria-pressed", String(walk.hasMistake));
}
const move = (by) => () => {
  walk.at += by;
  showWalk();
};
const begin = (hasMistake) => () => {
  Object.assign(walk, { hasMistake, at: 0 });
  showWalk();
};
$("walk-next").addEventListener("click", move(1));
$("walk-back").addEventListener("click", move(-1));
$("walk-right").addEventListener("click", begin(false));
$("walk-wrong").addEventListener("click", begin(true));
showWalk();
$("crossings").innerHTML = [["dot", "Joined"], ["cross", "Not joined"], ["bridge", "Not joined"]].map(([id, words]) => `<figure>${draw(byId[id])}<figcaption>${words}</figcaption></figure>`).join("");

// -- The quiz --------------------------------------------------------------------------------

const shuffled = (items) => {
  const list = [...items];
  for (let i = list.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [list[i], list[j]] = [list[j], list[i]];
  }
  return list;
};
const ROUND = 8;
let quiz;

function askNext() {
  const term = quiz.deck[quiz.at];
  $("quiz-score").textContent = `Question ${quiz.at + 1} of ${ROUND}, ${quiz.right} right`;
  $("quiz-picture").innerHTML = draw(term, true);
  $("quiz-clue").textContent = term.meaning;
  $("quiz-answer").textContent = "";
  $("quiz-next").disabled = true;
  $("quiz-next").textContent = quiz.at === ROUND - 1 ? "See the result" : "Next question";
  const others = shuffled(terms.filter((t) => t !== term)).slice(0, 3);
  $("quiz-options").replaceChildren(
    ...shuffled([term, ...others]).map((option) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button";
      button.textContent = option.name;
      button.addEventListener("click", () => {
        const isRight = option === term;
        quiz.right += Number(isRight);
        $("quiz-answer").textContent = `${isRight ? "Right." : `It is ${term.name}.`} ${term.look}`;
        for (const other of $("quiz-options").children) {
          other.disabled = true;
          other.classList.toggle("is-right", other.textContent === term.name);
        }
        $("quiz-score").textContent = `Question ${quiz.at + 1} of ${ROUND}, ${quiz.right} right`;
        $("quiz-next").disabled = false;
      });
      return button;
    }),
  );
}
function newRound() {
  quiz = { deck: shuffled(terms), at: 0, right: 0 };
  askNext();
}
$("quiz-next").addEventListener("click", () => {
  quiz.at++;
  if (quiz.at < ROUND) {
    askNext();
    return;
  }
  $("quiz-score").textContent = `You named ${quiz.right} of ${ROUND}`;
  $("quiz-clue").textContent = "Start a new round to practise other symbols.";
  $("quiz-options").replaceChildren();
  $("quiz-answer").textContent = "";
  $("quiz-next").disabled = true;
});
$("quiz-again").addEventListener("click", newRound);
newRound();
