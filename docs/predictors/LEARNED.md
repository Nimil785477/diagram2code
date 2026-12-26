# Learned Predictor

`learned` scores every ordered pair of nodes with a logistic model and keeps the best edges.
It uses reference nodes, so it measures edge inference only, not node detection.

## Two bundled models

| Model | Features | Used when |
| --- | --- | --- |
| `learned_image_model.json` | 28 geometry + 3 image | the sample image can be decoded |
| `learned_model.json` | 28 geometry | no image, missing file, or SVG |

## Image features

- `line_ink`: inked fraction of the straight gap between two boxes, 0 if a third box is in the way
- `head_at_target`, `head_at_source`: match for a filled arrowhead at each end

Reference edges are never read during prediction.

## Known limits

- Connectors must be roughly straight. Elbow and curved connectors score poorly.
- Arrowheads are expected to be filled and about 7 to 16 px long.

## Retraining

```powershell
python -m diagram2code dataset build synthflow --out outputs\synthflow_train --split train --num-samples 128 --seed 0
python -m diagram2code dataset build realworld-like --out outputs\realworld_like_train --split train --num-samples 128 --seed 0
python scripts\train_learned_edge_baseline.py `
  --dataset outputs\synthflow_train --dataset outputs\realworld_like_train `
  --split train --image-features --epochs 100 --threshold 0.6 --top-k 3 `
  --out src\diagram2code\predictors\learned_image_model.json
```
