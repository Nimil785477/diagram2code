# Datasets, predictors and benchmarks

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
