# Datasets, predictors and benchmarks

## The numbers in the README

Measured on 28 December 2026 with version 0.2.0, on the computer's processor, with the `vision` predictor. It
sees only the picture, no boxes and no graph. The engine is that of commit
[`9050fe1`](https://github.com/Nimil785477/diagram2code/commit/9050fe1).

| | Drawn on a computer | Made by Mermaid | Drawn by hand |
| --- | --- | --- | --- |
| Pictures | 435: editor charts, loops, crossings, fan-outs, research graphs, small screenshots and sketch style, 60 of each, and 15 Mermaid charts | 300 charts from the simulated part of [FlowLearn](https://huggingface.co/datasets/jopan/FlowLearn), drawn at random: 150 with letters and 150 with words as text | 44 full pages from hdBPMN |
| Split | test, scored once | test | test, scored once, by writers whose pages were not used for training |
| Step F1 | 99.9% | 97.9% | 90.5% |
| Arrow F1 | 97.3% | 87.7% | 67.6% |
| Whole chart right | 72.6% | 48.3% | 2.3%, one page |

How to read them:

- A step counts if the middle of its box is close to the middle of the true one, at most 0.35 times its
  diagonal away. An arrow counts if both of its steps and its direction are right
- An arrow that starts or ends at a made-up step is left out of arrow F1. The made-up step already lowers step
  F1, and the chart is not counted as whole. With those arrows counted as wrong too, the hand-drawn pages used
  during development would score 64.2% instead of 66.9%, and the computer drawings 97.0% instead of 97.1%
- The scores are averages over pictures, so a small chart counts as much as a large one
- Words, symbols and colours are not part of these scores
- **The test pictures were closed until the version was finished.** The rules were set before: the same kinds of
  pictures as in development, at most 60 of each, one run, and no change to the engine afterwards
- During development other pictures were scored again and again: 435 computer drawings with 97.1% arrow F1 and
  73.8% whole charts right, and 57 hand-drawn pages with 66.9% and 1.8%. The test scores are close to them
- Many of the computer drawings were made for this project. Charts in a style that is not among them are
  harder. On 100 new charts in the style of teaching material, 90 had every step and arrow right
- FlowLearn shows how a new style can fail. The charts have pale boxes, random page colours, dotted arrows and
  arrows in every direction. The version of 27 December had only 38.8% arrow F1 on the same 300 charts and 4.3%
  whole charts right. Its faults were found on other charts, and only the scores of these 300 were looked at,
  several times. FlowLearn may not be used commercially, so no model was trained on it
- The hand-drawn pages are BPMN models from an exercise, which are larger than most flowcharts

By kind, test pictures:

| Kind | Pictures | Arrow F1 | Whole chart right |
| --- | --- | --- | --- |
| Research graphs | 60 | 99.9% | 98.3% |
| Crossings | 60 | 98.7% | 88.3% |
| Editor charts | 60 | 98.2% | 71.7% |
| Fan-outs | 60 | 97.4% | 61.7% |
| Small screenshots | 60 | 97.1% | 68.3% |
| Loops | 60 | 96.8% | 68.3% |
| Sketch style | 60 | 94.7% | 56.7% |
| Hand-drawn flowcharts, never used for training | 60 | 78.5% | 28.3% |
| Paper photos of business processes | 58 | 60.8% | 1.7% |

The pictures cannot all be shared, because some belong to others. The [`benchmark`](#included-predictors)
command measures the same scores on any dataset that follows the [contract](datasets/PHASE_3_CONTRACT.md):

```powershell
python -m diagram2code benchmark --dataset path\to\dataset --split val --predictor vision
```

## Measure it yourself

Beyond image-to-code conversion, `diagram2code` includes a **dataset-backed benchmarking system** for reproducible evaluation of graph predictors.

This functionality is optional and intended for:
- experimentation
- research
- comparative evaluation

## Core concepts
- **Datasets** define inputs, ground-truth graphs, and splits
- **Predictors** generate graph predictions from inputs
- **Benchmarks** compute aggregate metrics and export structured JSON results

## Included predictors
- `oracle` — upper bound using ground-truth graphs
- `learned` — edge scoring from reference nodes, box geometry and image evidence. See [training data and credits](predictors/LEARNED.md)
- `heuristic` — deterministic non-ML baseline
- `naive` — weak baseline returning a single centered node and no edges
- `vision` — nodes and edges from the image alone, as used by `diagram2code image.png`

## Benchmark metrics
Benchmarks report:
- node precision / recall / f1
- edge precision / recall / f1
- `direction_accuracy`
- `exact_match_rate`
- `node_count_error`
- `edge_count_error`

## Minimal local dataset example

Build a small deterministic synthetic dataset:

```powershell
python -m diagram2code dataset build synthflow --out outputs\synthflow --split test --num-samples 5 --seed 0
```
Run an oracle benchmark:
```powershell
python -m diagram2code benchmark --dataset outputs\synthflow --split test --predictor oracle --limit 3 --json outputs\oracle_result.json
```
Run a weak baseline benchmark:
```powershell
python -m diagram2code benchmark --dataset outputs\synthflow --split test --predictor naive --limit 3 --json outputs\naive_result.json
```
Inspect a benchmark result:
```powershell
python -m diagram2code benchmark info outputs\oracle_result.json
```

## Additional documentation

**Datasets**
- Overview: [`datasets/OVERVIEW.md`](datasets/OVERVIEW.md)
- Fetching & cache layout: [`datasets/FETCHING.md`](datasets/FETCHING.md)
- Adapter authoring: [`datasets/ADAPTER_GUIDE.md`](datasets/ADAPTER_GUIDE.md)
- FlowLearn reference: [`datasets/FLOWLEARN.md`](datasets/FLOWLEARN.md)
- Dataset contract: [`datasets/PHASE_3_CONTRACT.md`](datasets/PHASE_3_CONTRACT.md)

**Predictors**
- Predictor interface: [`predictors/PREDICTOR_CONTRACT.md`](predictors/PREDICTOR_CONTRACT.md)
- Oracle predictor: [`predictors/ORACLE.md`](predictors/ORACLE.md)
- Heuristic baseline: [`predictors/HEURISTIC.md`](predictors/HEURISTIC.md)

**Benchmarks**
- Result schema: [`benchmarks/RESULT_SCHEMA.md`](benchmarks/RESULT_SCHEMA.md)
- Reproducibility checklist: [`benchmarks/REPRODUCIBILITY.md`](benchmarks/REPRODUCIBILITY.md)
- Leaderboard format: [`benchmarks/LEADERBOARD_FORMAT.md`](benchmarks/LEADERBOARD_FORMAT.md)

## Minimal evaluation example

```bash
diagram2code dataset list
diagram2code dataset fetch tiny_remote_v1 --yes
diagram2code benchmark --dataset tiny_remote_v1 --predictor oracle
```
## Inspect Benchmark Results

```bash
diagram2code benchmark info outputs/result.json
```
Prints a concise summary of metrics and provenance.
## Strict Manifest Enforcement

To require a dataset to have a valid `manifest.json`:

```bash
diagram2code benchmark \
  --dataset flowlearn \
  --predictor oracle \
  --fail-on-missing-manifest
```
