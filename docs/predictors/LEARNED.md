# Learned Predictor

`learned` scores ordered pairs of nodes with a logistic model and keeps the best edges.
It uses reference nodes, so it measures edge inference only, not node detection. The `vision`
predictor, `diagram2code image.png` and the web app use the same model on nodes they detect.

## Bundled models

| File | What it is | Used when |
| --- | --- | --- |
| `arrowhead_model.json` | two layers, 12 hidden units, on the ink around a line end | the sample image can be decoded |
| `arrowhead_sketch_model.json` | the same, for arrows drawn with a pen | the picture is a photo, a scan or drawn by hand |
| `learned_image_model.json` | logistic, 28 geometry + 3 image features | the sample image can be decoded |
| `learned_model.json` | logistic, 28 geometry features | no image, missing file, or SVG |
| `../vision/node_model.json` | two layers, 128 hidden units, on a 24 × 24 view of a possible node | nodes are detected from the picture |
| `../vision/shape_model.json` | two layers, 64 hidden units, on a 32 × 32 view of a node | the web app names the symbol of a node |

All run on the CPU with NumPy only and give the same result every time.

## How a picture is read

1. The picture is resized so that nodes are about 62 px high and lines about 3 px wide.
2. Strokes are separated from the background. On photos and scans, faint printed lines are dropped.
3. Straight lines between boxes are read directly. Other ink is traced from box to box by
   `connector_trace.py`, which handles elbows, shared trunks, curves, crossings and connectors that
   are interrupted by their own label.
4. In hand-drawn pictures, strokes up to 7 px apart count as one connector, because the arrowhead is
   often not attached to its line.
5. `arrowhead.py` scores every line end. The clearest end of a connector is the target.

The image features are:

- `line_ink`: how much of the way between two boxes is drawn. 0 if they are not joined
- `head_at_target`, `head_at_source`: how clear the arrowhead is at each end, next to the clearest
  one on the same connector

A pair with nothing drawn between its boxes never gets an edge when an image is available.
Reference edges are never read during prediction.

## Known limits

- Hand-drawn pages are read less reliably than drawings made on a screen, above all crowded ones.
- Connectors that overlap along the same stretch can be ambiguous, even to a person.
- Connectors drawn through a third box are not followed.
- Dashed lines are not read reliably. Lines without an arrowhead get a direction by chance.

## Training data

The image models are fitted on the train split of Phase-3 datasets that are not part of this
repository. `learned_image_model.json` and `arrowhead_model.json` use the first two entries below, the
node model and the sketch arrowhead model use all.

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
- Diagram2code V7: more pages from hdBPMN, by other writers, and regions cut out of them. For the
  sketch arrowhead model also 400 of the V7.2 redraws of these pages. CC BY 4.0, same credits as above
- 600 sketches drawn from scratch by `scripts/build_sketch_dataset.py`, and for the node and shape
  models charts with 30 kinds of symbols from `scripts/build_shape_dataset.py`
- Diagram2code V8, for the shape model: only its hdBPMN paper photos, CC BY 4.0, same credits

Used to measure results and never to fit a model, with no part in this repository or the sketches:

- Diagram2code V6, shared under CC BY-NC-SA 3.0
- the programming photos of V8, whose repository is MIT but does not mention the photos
- Diagram2code V9, where only one of 37 photos has a verified licence

## Retraining

```powershell
python scripts\build_style_dataset.py --out outputs\styles
python scripts\build_sketch_dataset.py --out outputs\sketches --train 600
$base = @("outputs\styles", "d2c-datasets\Diagram2code\phase3", "d2c-datasets\Diagram2code-V2",
  "d2c-datasets\Diagram2code-V3", "d2c-datasets\Diagram2code-V4", "d2c-datasets\Diagram2code-V5") |
  ForEach-Object { "--dataset", $_ }
$hand = @("d2c-datasets\Diagram2code-V7", "outputs\sketches") | ForEach-Object { "--dataset", $_ }

python scripts\train_node_model.py @base @hand --every 12 --jobs 4 `
  --always handwriting --always capture --always paper --always sketch_000 `
  --out outputs\node_model.json
python scripts\build_shape_dataset.py --out outputs\shapes --train 2000
python scripts\train_node_model.py @base @hand --dataset outputs\shapes --every 12 --jobs 4 `
  --always handwriting --always capture --always paper --always sketch_000 --always shapes_ `
  --join outputs\node_model.json --out src\diagram2code\vision\node_model.json

python scripts\train_shape_model.py --dataset outputs\shapes --photos d2c-datasets\Diagram2code-V8 `
  --jobs 4 --out src\diagram2code\vision\shape_model.json

python scripts\train_arrowhead_model.py @base --every 2 --jobs 4 `
  --out src\diagram2code\predictors\arrowhead_model.json

python scripts\train_arrowhead_model.py @base @hand --dataset d2c-datasets\Diagram2code-V7.2\generated `
  --every 2 --jobs 4 --out src\diagram2code\predictors\arrowhead_sketch_model.json

python scripts\train_learned_edge_baseline.py @base --image-features --every 4 --turned-every 8 `
  --epochs 25 --learning-rate 0.02 --threshold 0.45 --top-k 20 --jobs 4 `
  --out src\diagram2code\predictors\learned_image_model.json
```

The second half of the node model was fitted on 1,200 charts from an earlier version of the shape
generator, so a new fit will differ a little. Keep this order: the edge model is fitted to what the
arrowhead models read. `--turned-every 8` adds a flipped or turned copy of every eighth sample.
Fitting the edge model with the hand-drawn pages as well gained less than 0.01 edge F1 on them and lost exact matches on digital charts, so it is not.

A picture counts as drawn by hand if it has the grain of a photo or a scan, or if none of its nodes
is a rectangle with four perfectly straight sides.
