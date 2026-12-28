"""What people share is only worth learning from if every graph is stored with its own picture."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[1] / "src/diagram2code/web/static"

# Just enough of a page to run feedback.js, with a person who said yes to sharing.
PAGE = """
const element = () => new Proxy(function () {}, {
  get: (_, key) => (key === "elements" ? {} : element()),
  set: () => true,
  apply: () => element(),
});
const code = { value: "" };
const $ = (id) => (id === "code" ? code : element());
const document = { addEventListener() {}, querySelector: () => null };
const SETTINGS = { collector: "https://example.com", version: "1", terms: "2026-01-01" };
const memory = { read: (key, otherwise) => (key === "learn" ? "yes" : otherwise), write() {} };
const page = { flow: null, language: "python" };
const sent = [];
globalThis.fetch = async (_, { body }) => (sent.push(JSON.parse(body)), { ok: true });
"""

# The same order of steps as openPicture() in app.js.
STORY = """
smaller = async () => "picture";
const graph = (name) => ({ nodes: [{ id: name, label: name }], edges: [] });
async function open(name) {
  lessons.finish();
  code.value = name;
  page.flow = graph(name);
  await lessons.begin({}, page.flow, false);
}
(async () => {
  await open("first");
  code.value = "first, corrected";
  page.flow = graph("first, corrected");
  await open("second");
  lessons.finish();
  console.log(JSON.stringify(sent));
})();
"""


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_every_graph_is_sent_with_its_own_picture() -> None:
    script = PAGE + (STATIC / "feedback.js").read_text(encoding="utf-8") + STORY
    done = subprocess.run(
        ["node", "-"], input=script, capture_output=True, encoding="utf-8", timeout=60
    )
    assert done.returncode == 0, done.stderr
    lessons: dict[str, list[str]] = {}
    for part in json.loads(done.stdout):
        graph = part.get("read") or part["flow"]
        lessons.setdefault(part["id"], []).append(graph["nodes"][0]["label"])
    assert list(lessons.values()) == [["first", "first, corrected"], ["second", "second"]]


def test_a_link_or_an_older_version_starts_without_the_open_picture() -> None:
    text = (STATIC / "share.js").read_text(encoding="utf-8")
    body = re.split(r"async function openPacked", text)[1]
    assert body.index("lessons.beginText()") < body.index("page.flow = null")
