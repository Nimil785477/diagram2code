# Changelog

## 0.2.1

### Added
- **Side by side**: the original picture next to the diagram. Both zoom and move together, and a chosen step is
  marked in both.
- Dotted paper behind the diagram. It is not part of an exported picture.
- History keeps the pictures too, up to 100 versions. It can be saved as a file and opened in another browser.
- **It learns from you**, on your own device. Correct a symbol, and others that look the same can be changed with one
  click. The next picture with such a symbol is read your way. Nothing of this is sent, and **What it learned** shows
  and deletes it.
- **Check** goes to each symbol that may be wrong, next to the original.
- **Turn round** makes an arrow point the other way.
- **An edit box beside whatever you click.** Delete a step, an arrow or a frame, change or add text, write Yes and
  No on arrows, and choose shapes from drawings of them. If a deleted step had one arrow in and one out, they
  become one arrow. Code of your own in other steps stays.
- **A colour wheel**, with the colours of the chart and, where the browser allows it, one picked from the original.
- **Undo and Redo** for changes in the diagram, also with Ctrl+Z and Ctrl+Y.

### Changed
- A fresher look for the app and all its pages: a navy bar, and yellow for where you are and what to press. Everything
  is in the same place, with more room for the diagram on a phone.

### Fixed
- Loops that go back to an earlier step and end on another arrow, also when a word interrupts them, when the
  decision and the step beside it point at each other, and in charts that run to the left or up.
- Charts drawn by Mermaid: the words on their pale patches, and the arrows below them. Subgraph frames are no
  longer read as steps or arrows, and rows of fine dots count as an arrow.
- Two arrows that cross each keep their own line, so the words beside them go to the right one.
- Arrows cut by a word when the arrowhead is small, thin or hollow. Where two thick arrows meet is no bar or dot.
- Thick lines with small arrowheads, which were often read the wrong way round.
- Solid symbols: the tip of a dark diamond, or the side of a dark box, is no longer taken for an arrowhead.
- Symbols: subroutines with thin lines, solid symbols, stacked documents and preparation. Far fewer are named wrongly.
- Loops that end right at a word, and arrows of which a word leaves only a short piece.
- Logos, legends and the names of lanes are no longer read as steps. Small steps beside large diamonds, triangles
  and steps that nearly touch are found.
- A word where two arrows meet goes to the decision that it answers. More languages for Yes and No.
- Two arrows back and forth between the same steps keep their own lines and words.
- Printed charts of diamonds and ovals alone are no longer read as drawn by hand.
- The website reads text as well as the installed app. It often missed Yes, No, Y and N.
- Coloured charts: a step in a colour of its own is no longer taken for the words of an arrow, and a solid step
  with small words is no longer taken for a bar.
- Dark pages: letters of a title are no longer read as steps, and thick white arrows not as bars. The strokes tell
  if a page counts as dark, so black lines on strong blue work too.
- Yes and No next to an arrowhead, on a thick line, or right after a corner. Two lines of words beside an arrow.
- Short formulas such as `c = 1` and `c = c + 1`, and signs in a text, as in `count < 10`.
- A new picture is always shown. Before, the old diagram came back if the code had just been changed or a
  tab was clicked while the picture was read.
- Process charts with lanes: lanes in a colour of their own, and lines of lanes that are as dark as the arrows that
  cross them. The end of such a chart no longer leads back to its start.
- A small circle on the border of a step, such as a time limit: both are found.
- Arrows drawn as two lines that almost meet at a corner count as one.
- Lines without an arrowhead, in a chart where the others have one, follow the way the chart runs. Words that touch
  two steps are no longer read as an arrow between them.
- Screenshots of a drawing program: its buttons and tabs are no longer read as steps, nor the dots of its grid as
  steps left out.
- A dark chart on a white page, and a light one on a dark page.
- `diagram2code dataset fetch` tries a download again after a lost connection or a busy server.
- The question whether everything came out right no longer appears for a new picture because of the one before.
- Shared diagrams: the last graph that was sent for a picture belonged to the next picture.

## 0.2.0

### Added
- `learned` predictor: logistic edge scoring for every ordered node pair.
- Image evidence for `learned`: line ink between boxes and arrowhead position. Samples without a
  readable image use the geometry-only model.
- Connector tracing for `learned`: elbow, shared-trunk, curved and crossing connectors now count
  as edge evidence.
- Node detection that works when arrows touch, enter or cross a box. Also finds diamonds, ovals and
  rounded boxes, light-on-dark images and coloured boxes with light text.
- Open (V-shaped) arrowheads, thick lines, and arrows that stop short of the boxes.
- `diagram2code web`: a local web app with a diagram on the left and Python or JavaScript on the
  right. Changing the code redraws the diagram.
- An arrowhead reader (`arrowhead_model.json`): a small network fitted to labelled line ends. It
  replaces hand-made templates and also reads hollow arrowheads.
- The web app keeps the look of a picture: 36 kinds of symbols, fill, outline, text, arrow and page
  colours, and the way of curved and square arrows. The look is written into the code, as comments
  in Python and JavaScript and as native styles in Mermaid, and can be changed in the diagram.
- Text beside every arrow, not only at decisions, also where it touches the line.
- [A list of flowchart symbols](docs/FLOWCHART_COVERAGE.md) that says what is read and what is not.
- Mermaid as a third language in the web app, to write and to read. Charts and mermaid.live links can
  be pasted.
- Yes/No and other short text beside the arrows of a decision becomes the condition in the code of
  the web app.
- Cylinders, solid start dots, connectors interrupted by their own label, squared and ruled paper.
- A node model (`vision/node_model.json`) that finds boxes, diamonds and ovals drawn by hand, with
  open corners or writing that touches the outline.
- Hand-drawn connectors whose arrowhead is not attached to the line.
- All 52 terms of the flowchart guide. New are fork and join bars, parallel lines, junction dots,
  magnetic tape, offline storage, control transfer, dashed and zigzag arrows, line jumps, left out
  steps, connectors with the same letter, notes, groups, lanes and legends.
- `diagram2code check` and **Test code** in the web app. They run the code and compare every way
  through it with the chart.
- Charts without arrowheads. Lines run from the foot of a step to the top of the next one, and leave a
  diamond at its sides.
- Drop shadows are taken out before a picture is read.
- Python 3.14.
- Python, JavaScript and Mermaid stand beside each other. After a change in one, the others show how many of
  their lines followed, and those lines are marked when you open them.
- While a picture is read, both sides show that something is happening, and for how long.
- Feedback and, after your yes, shared diagrams are sent to a private store in Stockholm. You can delete
  what you sent. See the [privacy page](https://nimil785477.github.io/diagram2code/privacy.html).
- After an export, a shared link or a correction, the app asks once for each diagram whether it was right. You
  can answer in a few words, add a screenshot, or switch the question off.
- Words on an arrow in a box of their own, as Mermaid 13 draws them, belong to the arrow and are no longer steps.
- Boxes with only one or two letters, such as A and B, keep them as their name.
- Charts in the usual look of Mermaid: pale boxes with a pale outline, also on a coloured page, dotted
  arrows that cross, and thick arrows that are no longer taken for bars.
- CI check that installs the built wheel and runs a benchmark from it.
- [The website](https://nimil785477.github.io/diagram2code/): the web app without installing anything. The
  engine runs in the browser with Pyodide and a WebAssembly build of Tesseract, and pictures are not uploaded.
- Zoom, move and full screen in the diagram. Export as PNG, SVG, code or Mermaid for Markdown. Links that
  contain the diagram. A history of the last 30 versions, kept in the browser. Five examples.
- Pages about flowchart symbols, with a quiz, help, questions and ideas, and privacy.
- **Give feedback** in the app, and forms for reports, ideas and questions on GitHub.
- [Roadmap](ROADMAP.md), [security policy](SECURITY.md), [troubleshooting](docs/TROUBLESHOOTING.md) and an
  [index of the documentation](docs/README.md).
- Tests on Windows and macOS in CI.
- A logo, in the app and on the website.

### Security
- Every page of the app has a content security policy, and other pages can no longer show the app inside
  themselves.
- Shared links are limited in size, and only names and numbers are taken from them.
- Every GitHub Action is pinned to a commit, and parts of the website to a hash.

### Changed
- [CONTRIBUTING.md](CONTRIBUTING.md) says how pictures and ideas that people post are used.
- The licence is now the [PolyForm Shield License 1.0.0](LICENSE) instead of the MIT License. Use stays
  free, also at work. Competing products are not allowed. Copies published earlier under the MIT
  License, up to version 0.1.8, stay under it. See the [notices](NOTICE.md).
- The README is shorter. The [command line](docs/CLI.md) and the [benchmarks](docs/BENCHMARKS.md)
  have their own pages.
- Building from source needs setuptools 77.0.3 or newer.
- `diagram2code image.png` and the `vision` predictor now read edges with the learned model instead
  of the old contour heuristic. `vision` scored 0 on the generated benchmarks before.
- `learned` is trained with some flipped and turned samples, so it handles right-to-left and
  bottom-to-top flow better. This costs about 0.01 edge F1 on the generated straight-arrow tracks.

- Pictures are read at a common size, given the size of their nodes. Small screenshots gain most.
- `learned` keeps up to 20 edges per node instead of 3 when an image is available.
- Nodes are searched for at several sizes, and empty gaps between arrows are no longer nodes.

### Removed
- Generated folders that were tracked by mistake: `.venv_test`, `out`, `export`, `export_bundle` and
  `export_test`.
- The scripts that build training pictures and fit the bundled models. The package never used them.

### Fixed
- Boxes that cover more of a picture than the page around them were taken for the page, so that black boxes
  came out as white ones.
- Charts with much text in the boxes lost the direction of their thin arrows.
- Code for a fork started one of its branches instead of all of them. A join now waits for all
  branches.
- Boxes in a dark colour were named fork bars, and a little too small, so that the tip of a diamond
  could pass for an arrowhead.
- A line back to an earlier step, next to a straight arrow between the same two steps, lost its way and
  its text.
- Text beside an arrow is drawn where it stands in the picture. Answers written on a line are read.
- **Show the original picture** cut off everything outside the steps that were found.
- The space between two branches that meet again was taken for a step.
- An `o` beside an arrow was taken for a step with some versions of OpenCV.
- Arrows between steps in coloured frames were taken for the lines of ruled paper.
- Triangles, databases, disks and displays were often missed or took another name.
- Specks on paper are no longer taken for steps.
- Triangles (merge, extract), collate and sort symbols are found in pictures.
- Text in nodes lost its first or last letter, or came with stray characters from the outline.
- A line that passed close to a box could hide a straight arrow next to it.
- Images with a transparent background, and image paths with non-ASCII characters on Windows.
- Pillow is now a declared dependency.
- Wheels now include the trained models and the `example:minimal_v1` dataset. Before this,
  `--dataset example:minimal_v1` failed on an installed package.

## 0.1.8

### Added
- `diagram2code dataset build synthflow` local synthetic dataset builder.
- SynthFlow v2 generation with:
  - layout variation
  - decision-node rendering
  - deterministic bbox jitter
- `naive` predictor as a weak deterministic baseline.
- Benchmark robustness metrics:
  - `node_count_error`
  - `edge_count_error`
- CLI summary output for `dataset build synthflow`:
  - generator
  - split
  - sample count
  - seed

### Changed
- Benchmark result JSON now includes `node_count_error` and `edge_count_error`.
- Benchmark CLI output now prints count-error metrics alongside existing aggregate metrics.
- Predictor discovery now includes `naive`.
- SynthFlow benchmark generation is now more meaningful while preserving deterministic seeded output and Phase-3 dataset compatibility.

### Quality
- Added SynthFlow v2 generation and determinism coverage.
- Added naive predictor benchmark coverage.
- Test suite expanded; all tests passing (127 tests).
- Package build verified with `python -m build` and `python -m twine check dist/*`.

## 0.1.6 - 0.1.7

### Added
- `diagram2code benchmark info` command for inspecting result JSON files.
- `--fail-on-missing-manifest` strict reproducibility mode.
- Manifest summary fields in `dataset info`.
- Improved provenance handling in benchmark JSON (schema v1.1).

### Changed
- Result schema bumped to 1.1.
- Top-level dataset/split/predictor fields now reliably populated.

## 0.1.5
- Freeze benchmark result JSON schema v1 and add docs.
- Add leaderboard aggregation command (CSV/Markdown) and format docs.
- Add reproducibility checklist docs.
- Auto-fill benchmark run metadata (`diagram2code_version`, `git_sha`, `platform`, `python`, `timestamp_utc`).
- Fix `example:minimal_v1` graph to include bbox and add benchmark smoke coverage.

## 0.1.4
- Add graph rendering options (`--render-graph`, `--render-layout`, `--render-format`).
- Add `--no-debug` to suppress debug artifacts.
- Improve arrow direction detection (incl. diagonal support) and add tests.
- Documentation updates for new CLI flags and examples.

## 0.1.0
- End-to-end pipeline: preprocess → node detection → arrow detection → graph export → program export
- Optional OCR label extraction via `--extract-labels`
- Optional export bundle via `--export`
- Debug overlays: `debug_nodes.png`, `debug_arrows.png`
- CI installs Tesseract for OCR tests (Ubuntu)
- Windows-safe CLI printing
