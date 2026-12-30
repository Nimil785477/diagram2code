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


def test_a_new_picture_wins_over_everything_that_is_still_going_on() -> None:
    app = "".join((STATIC / name).read_text(encoding="utf-8") for name in ("app.js", "edit.js"))
    opening = app.split("async function openPicture")[1].split("\n}\n")[0]
    assert "waited === waitFor.turn" in opening
    assert "turn !== page.turn" not in opening  # other work also counts these turns
    for name in ("change", "changeLanguage", "testCode"):
        assert "waitFor.isBusy" in app.split(f"async function {name}(")[1][:200]


def test_only_pictures_are_taken_from_a_history_file() -> None:
    text = (STATIC / "history.js").read_text(encoding="utf-8")
    assert "isPicture(data)" in text.split("async function addVersions")[1]
    assert "innerHTML" not in text


def test_the_original_and_the_diagram_always_show_the_same_part() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert page.index('id="original"') < page.index('id="canvas"')  # the original is on the left
    assert page.index('id="zoom-fit"') < page.index('id="beside"')
    script = (STATIC / "view.js").read_text(encoding="utf-8")
    assert 'sheets: [$("canvas"), $("original")]' in script
