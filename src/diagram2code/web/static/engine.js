// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
// The engine of the installed app is the Python program that opened this page.
// On the website, site/engine.js takes its place and the engine runs in the browser.
"use strict";

const engine = {
  listeners: new Set(), // told how much is loaded: 0 to 1, and 1 when ready
  ready: true,

  /** Ask the engine something. The answer is plain data. */
  async ask(name, body) {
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
  },
};
