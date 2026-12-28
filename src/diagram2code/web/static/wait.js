// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* What both panes show while a picture is read: the highlighter goes over the picture on the left
   and over the lines of code that are still to come on the right. */

const waitFor = {
  turn: 0,
  clock: 0,
  url: null,
  language: null, // the tab that was chosen while the picture is read

  get isBusy() {
    return waitFor.url !== null;
  },
  /** Something else is opened: the picture that is being read is not wanted any more. */
  stop() {
    waitFor.end(waitFor.turn);
    waitFor.turn++;
  },
  begin(file) {
    const turn = ++waitFor.turn;
    clearInterval(waitFor.clock);
    if (waitFor.url) URL.revokeObjectURL(waitFor.url);
    waitFor.url = URL.createObjectURL(file);
    $("reading-picture").src = waitFor.url;
    $("reading").hidden = $("writing").hidden = false;
    $("panes").setAttribute("aria-busy", "true");
    input.readOnly = true;
    const began = performance.now();
    const tell = () => {
      const seconds = (performance.now() - began) / 1000;
      if (!engine.ready) say("diagram-note", `Getting ready, ${Math.round(100 * (engine.loaded || 0))}%. Your picture is read right after that.`);
      else if (seconds < 6) say("diagram-note", "Reading the diagram…");
      else say("diagram-note", `Reading the diagram, ${Math.round(seconds)} seconds so far. Large and handwritten pages take longer.`);
    };
    tell();
    waitFor.clock = setInterval(tell, 1000);
    say("code-note", "The code is written as soon as the diagram is read.");
    return turn;
  },
  end(turn) {
    if (turn !== waitFor.turn || !waitFor.isBusy) return; // a newer picture is being read
    clearInterval(waitFor.clock);
    $("reading").hidden = $("writing").hidden = true;
    $("panes").removeAttribute("aria-busy");
    input.readOnly = false;
    URL.revokeObjectURL(waitFor.url);
    waitFor.url = null;
    $("reading-picture").removeAttribute("src");
    waitFor.language = null;
    tabs.draw();
  },
};
