# Changelog

## Unreleased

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
- The web app keeps the look of a picture: 30 kinds of symbols, fill, outline, text, arrow and page
  colours, and the way of curved and square arrows. The look is written into the code, as comments
  in Python and JavaScript and as native styles in Mermaid, and can be changed in the diagram.
- Text beside every arrow, not only at decisions, also where it touches the line.
- `scripts/build_shape_dataset.py` and `scripts/train_shape_model.py`, and
  [a list of flowchart symbols](docs/FLOWCHART_COVERAGE.md) that says what is read and what is not.
- Mermaid as a third language in the web app, to write and to read. Charts and mermaid.live links can
  be pasted.
- Yes/No and other short text beside the arrows of a decision becomes the condition in the code of
  the web app.
- Cylinders, solid start dots, connectors interrupted by their own label, squared and ruled paper.
- A node model (`vision/node_model.json`) that finds boxes, diamonds and ovals drawn by hand, with
  open corners or writing that touches the outline.
- Hand-drawn connectors whose arrowhead is not attached to the line.
- `scripts/train_arrowhead_model.py`, `scripts/train_node_model.py`, `scripts/build_style_dataset.py`
  and `scripts/build_sketch_dataset.py`, which draws sketches and phone photos from scratch.
- `--image-features`, `--turned-every`, `--every` and `--jobs` options in `scripts/train_learned_edge_baseline.py`.
- CI check that installs the built wheel and runs a benchmark from it.

### Changed
- `diagram2code image.png` and the `vision` predictor now read edges with the learned model instead
  of the old contour heuristic. `vision` scored 0 on the generated benchmarks before.
- `learned` is trained with some flipped and turned samples, so it handles right-to-left and
  bottom-to-top flow better. This costs about 0.01 edge F1 on the generated straight-arrow tracks.

- Pictures are read at a common size, given the size of their nodes. Small screenshots gain most.
- `learned` keeps up to 20 edges per node instead of 3 when an image is available.
- Nodes are searched for at several sizes, and empty gaps between arrows are no longer nodes.

### Fixed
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
