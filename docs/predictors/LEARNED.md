# Learned Predictor

`learned` scores every ordered pair of nodes with a logistic model and keeps the best edges.
It uses reference nodes, so it measures edge inference only, not node detection.

## Two bundled models

| Model | Features | Used when |
| --- | --- | --- |
| `learned_image_model.json` | 28 geometry + 3 image | the sample image can be decoded |
| `learned_model.json` | 28 geometry | no image, missing file, or SVG |

## Image features

- `line_ink`: 1 for a pair joined by a bent connector. For a straight one, the inked fraction of
  the gap between the boxes. 0 if the pair is not joined or a third box is in the way
- `head_at_target`, `head_at_source`: match for a filled or open arrowhead at each end

Straight arrows are read first. Ink they do not explain is traced from box to box by
`connector_trace.py`, which handles elbows, shared trunks, curves and crossings.

A pair with nothing drawn between its boxes never gets an edge when an image is available.
Reference edges are never read during prediction.

## Known limits

- Connectors that overlap along the same stretch can be ambiguous, even to a person.
- Curves that merge or cross at a shallow angle are often missed.
- Connectors drawn through a third box are not followed.
- Arrowheads may be filled or open and should be about 7 to 16 px long. The `vision` pipeline shrinks
  large images to that size first.
- Dashed lines and lines without an arrowhead are not read reliably.

## Retraining

`--turned-every 8` adds a flipped or turned copy of every eighth sample. The generators only draw
left-to-right and top-to-bottom flow, and real diagrams also run the other way.

```powershell
python -m diagram2code dataset build synthflow --out outputs\synthflow_train --split train --num-samples 128 --seed 0
python -m diagram2code dataset build realworld-like --out outputs\realworld_like_train --split train --num-samples 128 --seed 0
python scripts\train_learned_edge_baseline.py `
  --dataset outputs\synthflow_train --dataset outputs\realworld_like_train `
  --split train --image-features --turned-every 8 --epochs 100 --threshold 0.6 --top-k 3 `
  --out src\diagram2code\predictors\learned_image_model.json
```
