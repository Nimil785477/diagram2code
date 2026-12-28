// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

/*
 * Earlier versions, with the pictures they were read from. All of it stays in this browser: the
 * versions in its small storage, the pictures in its database, which has more room.
 */

const KEPT = 100;
const MOST_HISTORY = 200_000_000; // characters in a file with a history
const isPicture = (data) => typeof data === "string" && /^data:image\/(?:webp|png|jpeg);base64,[\w+/]+=*$/.test(data);

const pictures = {
  /** Do something with the pictures, and return what it found. */
  async use(mode, work) {
    const base = await new Promise((done, fail) => {
      const asked = indexedDB.open("diagram2code-history", 1);
      asked.onupgradeneeded = () => asked.result.createObjectStore("pictures");
      asked.onsuccess = () => done(asked.result);
      asked.onerror = () => fail(asked.error);
    });
    try {
      return await new Promise((done, fail) => {
        const all = base.transaction("pictures", mode);
        const asked = work(all.objectStore("pictures"));
        all.oncomplete = () => done(asked?.result);
        all.onerror = all.onabort = () => fail(all.error);
      });
    } finally {
      base.close();
    }
  },
  keep: (id, data) => pictures.use("readwrite", (store) => void store.put(data, id)),
  get: (id) => pictures.use("readonly", (store) => store.get(id)).catch(() => undefined),
  /** Drop the pictures that no version needs. */
  async tidy(versions) {
    const needed = new Set(versions.map((v) => v.picture?.id));
    const all = await pictures.use("readonly", (store) => store.getAllKeys());
    const spare = all.filter((id) => !needed.has(id));
    if (spare.length) await pictures.use("readwrite", (store) => spare.forEach((id) => store.delete(id)));
  },
};

/** Store the versions, as many as there is room for. Returns those that were stored. */
function storeVersions(versions) {
  versions.length = Math.min(versions.length, KEPT);
  while (versions.length && !memory.write("versions", versions)) versions.pop();
  pictures.tidy(versions).catch(() => {}); // no database in this browser
  return versions;
}

let keeping;
/** Remember this version, once nothing has changed for a while. */
function keepVersion() {
  clearTimeout(keeping);
  keeping = setTimeout(keepNow, 2500);
}

async function keepNow() {
  const { flow, picture } = page;
  if (!flow || page.problemLine || memory.read("versions", [])[0]?.code === input.value) return;
  const version = { at: Date.now(), title: flow.nodes.slice(0, 3).map((n) => n.label).join(", "), count: flow.nodes.length, ...pack() };
  if (picture) {
    try {
      if (!picture.isKept) await pictures.keep(picture.id, await smaller(picture.png));
      picture.isKept = true;
      Object.assign(version, { picture: { id: picture.id, size: picture.size }, lesson: page.picture === picture ? lessons.number : undefined });
    } catch {
      // No room for the picture, or no database. The version is still worth keeping.
    }
  }
  storeVersions([version, ...memory.read("versions", [])]);
}

async function openVersion(version) {
  const { id, size } = version.picture || {};
  const url = id && (await pictures.get(id));
  await openPacked(version, url ? { id, size, url, isKept: true } : null);
}

function listVersions() {
  const versions = memory.read("versions", []);
  $("versions").replaceChildren(
    ...versions.map((version) => {
      const row = document.createElement("button");
      row.type = "button";
      row.className = "row";
      const sign = document.createElement("img");
      sign.alt = "";
      if (version.picture) pictures.get(version.picture.id).then((url) => url && (sign.src = url));
      const title = document.createElement("strong");
      title.textContent = version.title || "Diagram";
      const about = document.createElement("span");
      const when = new Date(version.at).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
      about.textContent = `${when}, ${count(version.count, "step")}, ${LANGUAGES[version.language]}`;
      row.append(sign, title, about);
      row.addEventListener("click", () => {
        $("history-box").close();
        openVersion(version).catch((error) => say("diagram-note", error.message, true));
      });
      return row;
    }),
  );
  $("no-versions").hidden = versions.length > 0;
  $("forget-versions").disabled = $("save-versions").disabled = !versions.length;
}

// -- The history as a file -------------------------------------------------------------------

async function saveVersions() {
  const versions = memory.read("versions", []);
  const found = {};
  for (const id of new Set(versions.map((v) => v.picture?.id).filter(Boolean))) found[id] = await pictures.get(id);
  const text = JSON.stringify({ kind: "diagram2code history", v: 1, versions, pictures: found });
  save(new Blob([text], { type: "application/json" }), `diagram2code-history-${new Date().toISOString().slice(0, 10)}.json`);
}

/** Add the versions of a file to those that are here. A file can be written by anyone. */
async function addVersions(file) {
  let given;
  try {
    if (file.size > MOST_HISTORY) throw new Error();
    given = JSON.parse(await file.text());
    if (given.kind !== "diagram2code history" || !Array.isArray(given.versions)) throw new Error();
  } catch {
    throw new Error("This file is not a history that was saved here.");
  }
  const here = memory.read("versions", []);
  const known = new Set(here.map((v) => `${v.at} ${v.code}`));
  const numbers = {}; // new names for the pictures, so that none here is replaced
  const added = [];
  for (const version of given.versions.slice(0, KEPT)) {
    const { language, code, places } = checked(version);
    const at = Number.isFinite(version.at) ? Math.min(Math.abs(version.at), Date.now()) : Date.now();
    if (known.has(`${at} ${code}`)) continue;
    const new_ = { v: 1, at, title: String(version.title || "").slice(0, 200), count: places.nodes.length, language, code, places };
    const { id, size } = version.picture || {};
    const data = Object.hasOwn(given.pictures || {}, id) ? given.pictures[id] : null;
    if (isPicture(data) && Array.isArray(size) && size.length === 2 && size.every((n) => n > 0 && n < 1e5)) {
      if (!numbers[id]) {
        numbers[id] = crypto.randomUUID();
        await pictures.keep(numbers[id], data);
      }
      new_.picture = { id: numbers[id], size };
    }
    added.push(new_);
  }
  storeVersions([...here, ...added].sort((a, b) => b.at - a.at));
  return added.length;
}

$("history").addEventListener("click", () => {
  $("history-note").textContent = "";
  listVersions();
  $("history-box").showModal();
});
$("forget-versions").addEventListener("click", () => {
  memory.write("versions", undefined);
  storeVersions([]);
  listVersions();
});
$("save-versions").addEventListener("click", saveVersions);
$("add-versions").addEventListener("click", () => $("versions-file").click());
$("versions-file").addEventListener("change", async () => {
  const [file] = $("versions-file").files;
  $("versions-file").value = "";
  if (!file) return;
  try {
    $("history-note").textContent = `${count(await addVersions(file), "version")} added.`;
  } catch (error) {
    $("history-note").textContent = error.message;
  }
  listVersions();
});
