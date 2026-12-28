// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/* The last script of the page: everything else is there now. */

paint();

// On the website the engine is loaded into the browser first. That takes a moment on the first visit.
if (!engine.ready) {
  const tell = (loaded) => {
    const isOurs = /^(Getting|Ready)/.test($("diagram-note").textContent) || !$("diagram-note").textContent;
    if (loaded === 1) engine.listeners.delete(tell);
    if (!isOurs || !$("reading").hidden) return;
    say("diagram-note", loaded === 1 ? "Ready. Pictures are read in this browser." : `Getting ready, ${Math.round(100 * loaded)}%. This is quick on your next visit.`);
  };
  engine.listeners.add(tell);
  tell(0);
}

openLink();
if (location.hash === "#feedback") {
  history.replaceState(null, "", location.pathname);
  openFeedback();
}
