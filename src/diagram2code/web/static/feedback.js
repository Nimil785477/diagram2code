// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/*
 * The rule of diagram2code: everything that people send in, be it a diagram, a correction or an
 * idea, is used to make it read better.
 *
 * Nothing is sent before a person has said yes to that, and everything that was sent can be taken
 * back. What is sent, and for how long it is kept, is in privacy.html.
 */

const lessons = {
  /** What was read from the picture that is open now, before anyone corrected it. */
  current: null,

  get isOn() {
    return Boolean(SETTINGS.collector) && memory.read("learn", null) === "yes";
  },

  /** A picture was read. Call finish() before the page shows it, or this graph is sent for the last picture. */
  async begin(picture, flow, isExample) {
    clearTimeout(lessons.waiting); // what was changed in the picture before is no reason to ask
    lessons.current = { id: crypto.randomUUID(), picture, read: structuredClone(flow), size: page.picture?.size, isExample, sent: null, isPictureSent: false };
    lessons.invite();
    await lessons.sendPicture();
  },
  /** Something is made without a picture. Call this before the page shows it. */
  beginText() {
    clearTimeout(lessons.waiting);
    lessons.finish();
    lessons.current = { id: crypto.randomUUID(), picture: null, read: null, isExample: false, sent: null, isPictureSent: true };
  },

  async sendPicture() {
    const { current } = lessons;
    if (!lessons.isOn || !current || current.isExample || current.isPictureSent || !current.picture) return;
    current.isPictureSent = true;
    const picture = await smaller(current.picture);
    current.isStored = true;
    await send({ part: "picture", id: current.id, picture, size: current.size, read: current.read });
  },
  /** The number under which the open picture was sent, if it was. */
  get number() {
    return lessons.current?.isStored ? lessons.current.id : undefined;
  },
  /** A version with its picture is opened again. What is corrected now still belongs to that picture. */
  again(id) {
    lessons.beginText();
    if (id) Object.assign(lessons.current, { id, isStored: true });
  },

  /** What the person made of it. Only sent if it is new. */
  finish() {
    const { current } = lessons;
    if (!lessons.isOn || !current || current.isExample || !page.flow || page.problemLine) return;
    const code = $("code").value;
    if (!code.trim() || current.sent === code) return;
    current.sent = code;
    send({ part: "result", id: current.id, flow: page.flow, language: page.language, code }, true);
  },

  // -- Did it come out right? --
  waiting: 0,

  /** Ask whether the diagram is right: once for each diagram, and never while something is open. */
  ask(about) {
    clearTimeout(lessons.waiting);
    if (!page.flow || page.problemLine || memory.read("ask", null) === "never") return;
    if (!lessons.current) lessons.beginText();
    if (lessons.current.isAsked || document.querySelector("dialog[open]")) return;
    lessons.current.isAsked = true;
    $("ask-about").textContent = `${about} If diagram2code made a mistake, tell us in a few words or with a screenshot. That is how it gets better.`;
    $("ask-box").showModal();
  },
  /** The person changes the code of a picture that was read. Ask when the changes are done. */
  edited() {
    clearTimeout(lessons.waiting);
    const { current } = lessons;
    if (!current?.read || current.isAsked) return;
    lessons.waiting = setTimeout(() => {
      const isCorrected = page.flow && !page.problemLine && meaningOf(page.flow) !== meaningOf(current.read);
      if (isCorrected) lessons.ask("You changed what was read from the picture.");
    }, QUIET);
  },

  /** Ask once whether diagram2code may learn from what is made here. */
  invite() {
    $("invite").hidden = !SETTINGS.collector || memory.read("learn", null) !== null;
  },
  choose(answer) {
    memory.write("learn", answer);
    $("invite").hidden = true;
    lessons.sendPicture();
    showChoice();
  },
};

const QUIET = 12_000; // ms without a change before a correction counts as done

/** What a diagram says, without how it looks. */
const meaningOf = (flow) =>
  JSON.stringify([
    flow.nodes.map((n) => n.label).sort(),
    flow.edges.map((e) => [flow.nodes.find((n) => n.id === e.from)?.label, flow.nodes.find((n) => n.id === e.to)?.label, e.label || ""]).sort(),
  ]);

/** The picture at a size that is enough to learn from. Only its pixels are kept, not where or when it was taken. */
async function smaller(picture) {
  const image = await createImageBitmap(picture);
  const scale = Math.min(1, 1800 / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/webp", 0.85);
}

/** Send one part of a lesson. Returns whether it arrived. */
async function send(part, isLast = false) {
  const body = JSON.stringify({ schema: 1, app: SETTINGS.version, terms: SETTINGS.terms, ...part });
  try {
    const answer = await fetch(SETTINGS.collector, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
      credentials: "omit",
      referrerPolicy: "no-referrer",
      keepalive: isLast && body.length < 60_000, // also when the page is being closed
    });
    if (!answer.ok) return false;
  } catch {
    return false;
  }
  const sent = memory.read("sent", []);
  if (!sent.includes(part.id)) memory.write("sent", [part.id, ...sent].slice(0, 500));
  showChoice();
  return true;
}
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") lessons.finish();
});

$("invite-yes").addEventListener("click", () => lessons.choose("yes"));
$("invite-no").addEventListener("click", () => lessons.choose("no"));

$("ask-right").addEventListener("click", () => {
  $("ask-box").close();
  learned.confirmAll();
  const { current } = lessons;
  if (lessons.isOn && current && !current.isExample) send({ part: "verdict", id: current.id, right: true });
  say("diagram-note", "Good to know. Thank you.");
});
$("ask-wrong").addEventListener("click", () => {
  $("ask-box").close();
  openFeedback("reading", "What went wrong?");
});
$("ask-later").addEventListener("click", () => $("ask-box").close());
$("ask-never").addEventListener("click", () => {
  memory.write("ask", "never");
  $("ask-box").close();
  say("diagram-note", "You will not be asked again. Give feedback is always at the bottom of the page.");
});

// -- A screenshot with the feedback ----------------------------------------------------------

const shot = {
  png: null,

  async take(file) {
    if (!file) return;
    try {
      shot.png = await toPng(file);
    } catch (error) {
      $("feedback-note").textContent = error.message;
      return;
    }
    shot.draw();
  },
  drop() {
    shot.png = null;
    shot.draw();
  },
  draw() {
    const view = $("shot-view");
    if (view.src) URL.revokeObjectURL(view.src);
    if (shot.png) view.src = URL.createObjectURL(shot.png);
    else view.removeAttribute("src");
    view.hidden = $("shot-remove").hidden = !shot.png;
    $("shot-add").hidden = $("shot-hint").hidden = Boolean(shot.png);
  },
};
$("shot-add").addEventListener("click", () => $("shot-file").click());
$("shot-file").addEventListener("change", () => {
  shot.take($("shot-file").files[0]);
  $("shot-file").value = "";
});
$("shot-remove").addEventListener("click", shot.drop);
$("feedback-box").addEventListener("paste", (event) => {
  const file = [...event.clipboardData.files].find((f) => f.type.startsWith("image/"));
  if (!file) return;
  event.preventDefault();
  shot.take(file);
});
$("feedback-box").addEventListener("drop", (event) => {
  event.preventDefault();
  shot.take([...event.dataTransfer.files].find((f) => f.type.startsWith("image/")));
});

// -- The feedback form -----------------------------------------------------------------------

/** What the choice about learning is, and what can be taken back. */
function showChoice() {
  const sent = memory.read("sent", []).length;
  $("choice").hidden = !SETTINGS.collector;
  $("learn").checked = memory.read("learn", null) === "yes";
  $("forget-sent").hidden = !sent;
  $("forget-sent").textContent = `Delete what I sent (${sent})`;
}
$("learn").addEventListener("change", (event) => lessons.choose(event.target.checked ? "yes" : "no"));
$("forget-sent").addEventListener("click", async () => {
  const ids = memory.read("sent", []);
  $("feedback-note").textContent = "Deleting…";
  try {
    const answer = await fetch(SETTINGS.collector, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ schema: 1, part: "forget", ids }), credentials: "omit" });
    if (!answer.ok) throw new Error();
    memory.write("sent", undefined);
    showChoice();
    $("feedback-note").textContent = "Everything you sent from this browser is deleted.";
  } catch {
    $("feedback-note").textContent = "This could not be deleted now. Check your connection and try again.";
  }
});

function openFeedback(topic, title = "Give feedback") {
  $("feedback-title").textContent = title;
  if (topic) $("feedback-form").elements.topic.value = topic;
  $("with-diagram-field").hidden = !page.flow;
  $("feedback-where").textContent = SETTINGS.collector
    ? "Your words, the screenshot, and the diagram if you add it, go to Kazi Samiul Islam. They are used to improve diagram2code, also to train it."
    : "This opens a form on GitHub, where you need an account. Everyone can read it there. What you post is used to improve diagram2code, also to train it.";
  $("feedback-send").textContent = SETTINGS.collector ? "Send feedback" : "Continue on GitHub";
  $("feedback-note").textContent = "";
  showChoice();
  $("feedback-box").showModal();
}
$("feedback").addEventListener("click", () => openFeedback());

/** The same feedback as a GitHub form that is filled in already. */
async function toIssue(topic, words, isWithDiagram) {
  const form = { reading: "reading.yml", problem: "problem.yml", idea: "idea.yml", question: "question.yml" }[topic];
  const fields = new URLSearchParams({ template: form, words, version: SETTINGS.version });
  if (isWithDiagram) {
    const chart = await toMermaid();
    if (chart.length < 4000) fields.set("chart", chart);
  }
  return `${SETTINGS.repository}/issues/new?${fields}`;
}

$("feedback-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const { topic, words, diagram } = event.target.elements;
  const isWithDiagram = Boolean(page.flow) && diagram.checked;
  if (!SETTINGS.collector) {
    // A link cannot carry a picture, so it is copied and can be pasted into the form.
    if (shot.png) navigator.clipboard.write([new ClipboardItem({ "image/png": shot.png })]).catch(() => {});
    const tab = window.open("", "_blank");
    const address = await toIssue(topic.value, words.value.trim(), isWithDiagram);
    if (tab) {
      tab.opener = null;
      tab.location = address;
      $("feedback-box").close();
      if (shot.png) say("diagram-note", "Your screenshot is copied. Paste it into the form on GitHub with Ctrl+V.");
      shot.drop();
    } else location.href = address;
    return;
  }
  $("feedback-send").disabled = true;
  $("feedback-note").textContent = "Sending…";
  const { current } = lessons;
  const part = { part: "words", id: current?.id || crypto.randomUUID(), topic: topic.value, words: words.value.trim() };
  if (isWithDiagram) {
    Object.assign(part, { flow: page.flow, language: page.language, code: $("code").value });
    if (current?.picture && !current.isPictureSent) Object.assign(part, { picture: await smaller(current.picture), size: current.size, read: current.read });
  }
  const picture = shot.png && (await smaller(shot.png));
  const isSent = (await send(part)) && (!picture || (await send({ part: "shot", id: part.id, picture })));
  $("feedback-send").disabled = false;
  if (isSent) {
    words.value = "";
    shot.drop();
    $("feedback-note").textContent = "Thank you. Your feedback has arrived.";
  } else $("feedback-note").textContent = "This could not be sent. Your words are still here, so try again in a moment.";
});
$("feedback-close").addEventListener("click", () => $("feedback-box").close());
