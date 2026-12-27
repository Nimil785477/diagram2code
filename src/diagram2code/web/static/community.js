// Copyright (c) 2026 Kazi Samiul Islam. PolyForm Shield License 1.0.0, see LICENSE.
"use strict";

const $ = (id) => document.getElementById(id);
const API = SETTINGS.repository.replace("https://github.com/", "https://api.github.com/repos/");
let posts = [];

/** The posts that fit the search. What people wrote is only ever shown as text. */
function list() {
  const words = $("find").value.toLowerCase().trim().split(/\s+/);
  const found = posts.filter((p) => words.every((w) => `${p.title} ${p.labels} ${p.text}`.toLowerCase().includes(w)));
  $("post-list").replaceChildren(
    ...found.map((post) => {
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = `${SETTINGS.repository}/issues/${post.number}`;
      link.textContent = post.title;
      const about = document.createElement("span");
      const when = new Date(post.at).toLocaleDateString(undefined, { dateStyle: "medium" });
      const answers = `${post.answers} ${post.answers === 1 ? "answer" : "answers"}`;
      about.textContent = [when, answers, post.isDone ? "solved" : "open", post.labels].filter(Boolean).join(", ");
      item.append(link, about);
      return item;
    }),
  );
  if (posts.length) $("posts-note").textContent = found.length ? "" : "Nothing found. Try another word.";
}

$("load").addEventListener("click", async () => {
  $("load").disabled = true;
  $("posts-note").textContent = "Loading…";
  try {
    const answer = await fetch(`${API}/issues?state=all&per_page=50&sort=created`, { headers: { Accept: "application/vnd.github+json" }, credentials: "omit" });
    if (!answer.ok) throw new Error();
    posts = (await answer.json())
      .filter((post) => !post.pull_request && Number.isInteger(post.number))
      .map(({ number, title, body, created_at, comments, state, labels }) => ({
        number, title: String(title), text: String(body || "").slice(0, 4000), at: created_at, answers: Number(comments) || 0,
        isDone: state === "closed", labels: labels.map((l) => l.name).join(", "),
      }));
    $("find").hidden = !posts.length;
    $("load").hidden = true;
    $("posts-note").textContent = posts.length ? "" : "No posts yet. Yours could be the first.";
    list();
  } catch {
    $("load").disabled = false;
    $("posts-note").textContent = "GitHub did not answer. Try again in a moment, or open the posts on GitHub.";
  }
});
$("find").addEventListener("input", list);
