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
| `../vision/node_model.json` | two layers, 288 hidden units, on a 24 × 24 view of a possible node | nodes are detected from the picture |
| `../vision/shape_model.json` | two layers, 112 hidden units, on a 32 × 32 view of a node | the web app names the symbol of a node |

All run on the CPU with NumPy only and give the same result every time.

## How a picture is read

1. The picture is resized so that nodes are about 62 px high and lines about 3 px wide.
2. Drop shadows are taken out and strokes are separated from the background. On photos and scans, faint
   printed lines are dropped.
3. Straight lines between boxes are read directly. Other ink is traced from box to box by
   `connector_trace.py`, which handles elbows, shared trunks, curves, crossings and connectors that
   are interrupted by their own label.
4. In hand-drawn pictures, strokes up to 7 px apart count as one connector, because the arrowhead is
   often not attached to its line.
5. `arrowhead.py` scores every line end. The clearest end of a connector is the target.
6. If no line in a chart ends in an arrowhead, lines run from the foot of a box to the top of the next
   one, and leave a diamond at its sides.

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
- In charts without arrowheads, a line back to an earlier step may get the wrong direction.

## Training data and credits

The models are fitted on diagrams generated for this project and on the material below. None of the
pictures are part of this repository.

- Pages drawn by hand from [hdBPMN](https://github.com/dwslab/hdBPMN) by Bernhard Schäfer, Han van der
  Aa, Henrik Leopold and Heiner Stuckenschmidt (Sketch2BPMN, CAiSE 2021),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pages were resized, cut into regions and
  redrawn, and their annotations were converted to sequence-flow graphs
- Diagrams rendered from [Mermaid](https://github.com/mermaid-js/mermaid) test files, MIT License,
  Copyright (c) 2014 - 2026 Knut Sveidqvist
- New drawings of cell graphs from [NAS-Bench-101](https://github.com/google-research/nasbench) by Chris
  Ying et al., ICML 2019

Pictures with a non-commercial or unclear licence were only used to measure results, never to fit a
model.
