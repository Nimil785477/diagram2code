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

  /** A picture was read. */
  async begin(picture, flow, isExample) {
    lessons.finish();
    lessons.current = { id: crypto.randomUUID(), picture, read: structuredClone(flow), size: page.picture?.size, isExample, sent: null, isPictureSent: false };
    lessons.invite();
    await lessons.sendPicture();
  },
  /** Something was made without a picture. */
  beginText() {
    lessons.finish();
    lessons.current = { id: crypto.randomUUID(), picture: null, read: null, isExample: false, sent: null, isPictureSent: true };
  },

  async sendPicture() {
    const { current } = lessons;
    if (!lessons.isOn || !current || current.isExample || current.isPictureSent || !current.picture) return;
    current.isPictureSent = true;
    const picture = await smaller(current.picture);
    await send({ part: "picture", id: current.id, picture, size: current.size, read: current.read });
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

function openFeedback(topic) {
  if (topic) $("feedback-form").elements.topic.value = topic;
  $("with-diagram-field").hidden = !page.flow;
  $("feedback-where").textContent = SETTINGS.collector
    ? "Your words, and the diagram if you add it, go to Kazi Samiul Islam. They are used to improve diagram2code, also to train it."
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
    const tab = window.open("", "_blank");
    const address = await toIssue(topic.value, words.value.trim(), isWithDiagram);
    if (tab) {
      tab.opener = null;
      tab.location = address;
      $("feedback-box").close();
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
  const isSent = await send(part);
  $("feedback-send").disabled = false;
  if (isSent) {
    words.value = "";
    $("feedback-note").textContent = "Thank you. Your feedback has arrived.";
  } else $("feedback-note").textContent = "This could not be sent. Your words are still here, so try again in a moment.";
});
$("feedback-close").addEventListener("click", () => $("feedback-box").close());
