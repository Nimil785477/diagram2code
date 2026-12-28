// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
// The engine for the website: it runs in this browser, in a worker, and nothing is uploaded.
// In the installed app, src/diagram2code/web/static/engine.js takes its place.
"use strict";

const engine = {
  listeners: new Set(), // told how much is loaded: 0 to 1, and 1 when ready
  ready: false,
};

{
  const PATIENCE = 120_000; // ms for one request. A picture that takes longer is given up
  const NO_START =
    "The engine could not start. Check your connection, and use a current version of Chrome, Edge, Firefox or Safari.";
  let worker = null;
  let turn = 0;
  let open = new Map(); // the requests that wait for an answer

  const start = () => {
    engine.ready = false;
    worker = new Worker("engine/worker.js", { type: "module" });
    worker.addEventListener("message", ({ data }) => {
      if (data.failed) {
        stop(NO_START);
        return;
      }
      if (data.loaded !== undefined) {
        engine.ready = data.loaded === 1;
        engine.loaded = data.loaded;
        engine.listeners.forEach((tell) => tell(data.loaded));
        return;
      }
      const request = open.get(data.turn);
      open.delete(data.turn);
      if (!request) return;
      clearTimeout(request.clock);
      if (data.error) request.fail(new Error(data.error));
      else request.done(data.answer);
    });
    worker.addEventListener("error", () => stop(NO_START));
  };

  const stop = (why) => {
    worker?.terminate();
    worker = null;
    for (const { fail, clock } of open.values()) {
      clearTimeout(clock);
      fail(new Error(why));
    }
    open = new Map();
  };

  /** Ask the engine something. The answer is plain data. */
  engine.ask = async (name, body) => {
    const given = body instanceof Blob ? await body.arrayBuffer() : JSON.stringify(body);
    if (!worker) start();
    return new Promise((done, fail) => {
      const request = { done, fail };
      const wait = () => {
        request.clock = setTimeout(() => {
          stop("This took too long and was stopped. Try a smaller picture.");
          start();
        }, PATIENCE);
      };
      open.set(++turn, request);
      worker.postMessage({ turn, name, given }, given instanceof ArrayBuffer ? [given] : []);
      // Loading for the first time takes as long as it takes.
      if (engine.ready) wait();
      else {
        const begin = (loaded) => {
          if (loaded === 1) {
            engine.listeners.delete(begin);
            if (open.has(turn)) wait();
          }
        };
        engine.listeners.add(begin);
      }
    });
  };

  start();
}
