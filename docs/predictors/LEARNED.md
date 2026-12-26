# Learned Predictor

`learned` scores ordered pairs of nodes with a logistic model and keeps the best edges.
It uses reference nodes, so it measures edge inference only, not node detection. The `vision`
predictor, `diagram2code image.png` and the web app use the same model on nodes they detect.

## Bundled models

| File | What it is | Used when |
| --- | --- | --- |
| `arrowhead_model.json` | two layers, 12 hidden units, on the ink around a line end | the sample image can be decoded |
| `learned_image_model.json` | logistic, 28 geometry + 3 image features | the sample image can be decoded |
| `learned_model.json` | logistic, 28 geometry features | no image, missing file, or SVG |

All run on the CPU with NumPy only and give the same result every time.

## How a picture is read

1. The picture is resized so that nodes are about 62 px high and lines about 3 px wide.
2. Strokes are separated from the background. On photos and scans, faint printed lines are dropped.
3. Straight lines between boxes are read directly. Other ink is traced from box to box by
   `connector_trace.py`, which handles elbows, shared trunks, curves, crossings and connectors that
   are interrupted by their own label.
4. `arrowhead.py` scores every line end. The clearest end of a connector is the target.

The image features are:

- `line_ink`: how much of the way between two boxes is drawn. 0 if they are not joined
- `head_at_target`, `head_at_source`: how clear the arrowhead is at each end, next to the clearest
  one on the same connector

A pair with nothing drawn between its boxes never gets an edge when an image is available.
Reference edges are never read during prediction.

## Known limits

- Hand-drawn pages are read far less reliably than drawings made on a screen.
- Connectors that overlap along the same stretch can be ambiguous, even to a person.
- Connectors drawn through a third box are not followed.
- Dashed lines are not read reliably. Lines without an arrowhead get a direction by chance.

## Training data

The two image models are fitted on the train split of six Phase-3 datasets. They are not part of
this repository.

- Generated SynthFlow and realworld-like diagrams, redrawn in seven styles by
  `scripts/build_style_dataset.py`
- Diagram2code V1 to V5, which contain
  - diagrams rendered from [Mermaid](https://github.com/mermaid-js/mermaid) test files, MIT License,
    Copyright (c) 2014 - 2026 Knut Sveidqvist
  - hand-drawn pages from [hdBPMN](https://github.com/dwslab/hdBPMN) by Bernhard Schäfer, Han van
    der Aa, Henrik Leopold and Heiner Stuckenschmidt (Sketch2BPMN, CAiSE 2021),
    [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pages were resized and their
    annotations converted to sequence-flow graphs
  - new drawings of cell graphs from [NAS-Bench-101](https://github.com/google-research/nasbench) by
    Chris Ying et al., ICML 2019

## Retraining

```powershell
python scripts\build_style_dataset.py --out outputs\styles
$sets = @("outputs\styles", "d2c-datasets\Diagram2code\phase3", "d2c-datasets\Diagram2code-V2",
  "d2c-datasets\Diagram2code-V3", "d2c-datasets\Diagram2code-V4", "d2c-datasets\Diagram2code-V5") |
  ForEach-Object { "--dataset", $_ }

python scripts\train_arrowhead_model.py @sets --every 2 --jobs 4 `
  --out src\diagram2code\predictors\arrowhead_model.json

python scripts\train_learned_edge_baseline.py @sets --image-features --every 4 --turned-every 8 `
  --epochs 25 --learning-rate 0.02 --threshold 0.45 --top-k 20 --jobs 4 `
  --out src\diagram2code\predictors\learned_image_model.json
```

Keep this order: the edge model is fitted to what the arrowhead model reads. `--turned-every 8` adds
a flipped or turned copy of every eighth sample.
