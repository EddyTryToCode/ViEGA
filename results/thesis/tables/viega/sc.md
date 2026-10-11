# Self-consistency — pre-registered results (docs/sc_plan_FROZEN.md)

Items with all 4 samples (complete chunks of 40): **120**

## AUROC for 'greedy answer wrong' (same items)

| signal | AUROC [95% CI] | cost |
|---|---|---|
| SC disagreement (1 - majority share) | 0.648 [0.557, 0.737] | ×5.5 tokens |
| SC answer entropy | 0.642 [0.548, 0.733] | ×5.5 tokens |
| probe@end (09/10 recipe) | 0.714 [0.625, 0.800] | 1 forward read |
| p_after (frozen) | 0.663 [0.562, 0.757] | 1 forward read |

## Pre-registered hypotheses (Holm over H3, H4)

| | comparison | result | p | verdict |
|---|---|---|---|---|
| H3 | probe@end (09/10 recipe) − SC disagreement (non-inferiority margin −0.03) | +0.066 [-0.040, +0.165] | 0.040 | FAIL |
| H4 | vote-of-5 accuracy 0.625 vs greedy 0.558 (wrong→right 14, right→wrong 6) | +0.067 | 0.058 | FAIL |

Descriptive: vote only on the riskiest third (by probe@end): accuracy 0.617 at ×2.33 generations (greedy 0.558; vote everywhere 0.625 at ×5).
