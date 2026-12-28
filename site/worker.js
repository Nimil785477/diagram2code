// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
// diagram2code in a browser: Python and OpenCV by Pyodide, text reading by Tesseract.
import { SIZE, STORE } from "./parts.js";
import { loadPyodide } from "./pyodide.mjs";
import { createOCREngine } from "./tesseract.js";

// Everything is fetched once and kept, so the next visit starts fast.
const network = self.fetch.bind(self);
let loaded = 0;
let told = 0;
function count(response) {
  if (!response.body) return response;
  const counter = new TransformStream({
    transform(chunk, control) {
      loaded += chunk.byteLength;
      if (loaded - told > SIZE / 100) {
        told = loaded;
        self.postMessage({ loaded: Math.min(0.95, (0.95 * loaded) / SIZE) });
      }
      control.enqueue(chunk);
    },
  });
  const { status, statusText, headers } = response;
  return new Response(response.body.pipeThrough(counter), { status, statusText, headers });
}
self.fetch = async (what, options) => {
  const url = typeof what === "string" ? what : what.url || String(what);
  const store = await caches.open(STORE).catch(() => null);
  const kept = await store?.match(url);
  if (kept) return count(kept);
  const answer = await network(what, options);
  if (answer.ok) store?.put(url, answer.clone()).catch(() => {});
  return count(answer);
};

const near = (name) => new URL(name, import.meta.url).href;
const bytes = async (name) => new Uint8Array(await (await fetch(near(name))).arrayBuffer());

async function startReader() {
  const reader = await createOCREngine({ wasmBinary: await bytes("tesseract.wasm") });
  reader.loadModel(await bytes("eng.traineddata"));
  /** Text in a grey picture. Words that are less sure than `leastSure` (0 to 100) are left out. */
  return (pixels, width, height, mode, leastSure) => {
    const grey = pixels.toJs();
    pixels.destroy();
    const colours = new Uint8ClampedArray(width * height * 4).fill(255);
    for (let i = 0; i < grey.length; i++) {
      colours[4 * i] = colours[4 * i + 1] = colours[4 * i + 2] = grey[i];
    }
    reader.loadImage(new ImageData(colours, width, height));
    reader.setVariable("tessedit_pageseg_mode", String(mode)); // loading a picture resets it
    try {
      if (!leastSure) return reader.getText().trim();
      const words = reader.getTextBoxes("word");
      return words.filter((w) => w.text.trim() && 100 * w.confidence >= leastSure).map((w) => w.text.trim()).join(" ");
    } catch {
      return "";
    } finally {
      reader.clearImage();
    }
  };
}

async function startPython() {
  const python = await loadPyodide({ indexURL: near("./") });
  await python.loadPackage(["numpy", "opencv-python"], { messageCallback: () => {} });
  python.unpackArchive(await bytes("diagram2code.zip"), "zip", {
    extractDir: python.runPython("import site; site.getsitepackages()[0]"),
  });
  return python;
}

async function start() {
  for (const name of await caches.keys().catch(() => [])) {
    if (name.startsWith("diagram2code-") && name !== STORE) await caches.delete(name);
  }
  const [read, python] = await Promise.all([startReader(), startPython()]);
  python.globals.set("read_picture", read);
  python.runPython(`
import json
import numpy as np
from diagram2code.vision import extract_labels
from diagram2code.web import api

def _read(image, mode, least_sure):
    height, width = image.shape[:2]
    return read_picture(np.ascontiguousarray(image, np.uint8).ravel(), width, height, mode, least_sure)

extract_labels.read_with = _read

def answer(name, given):
    try:
        if name == "detect":
            found = api.detect(bytes(given.to_py()))
        else:
            found = api.CALLS[name](**json.loads(given))
    except api.RequestError as error:
        return json.dumps({"error": str(error)})
    return json.dumps({"answer": found})
`);
  return python.globals.get("answer");
}

const starting = start();
starting.then(
  () => self.postMessage({ loaded: 1 }),
  (error) => {
    console.error(error);
    self.postMessage({ failed: true });
  },
);

self.addEventListener("message", async ({ data: { turn, name, given } }) => {
  try {
    const answer = await starting;
    const what = given instanceof ArrayBuffer ? new Uint8Array(given) : given;
    self.postMessage({ turn, ...JSON.parse(answer(name, what)) });
  } catch (error) {
    console.error(error);
    self.postMessage({ turn, error: "This could not be read. Reload the page and try again." });
  }
});
