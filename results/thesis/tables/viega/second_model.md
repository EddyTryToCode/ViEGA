# Second model (Qwen3-VL-4B-Thinking) — pre-registered results (docs/second_model_plan_FROZEN.md)

Pilot (train) 400; test 400 / 400. 4B accuracy on test 0.512; 8B accuracy on the same items 0.570.

## All signals (AUROC for 'answer wrong', 95% bootstrap CI)

| signal | AUROC |
|---|---|
| probe @pre | 0.771 [0.726, 0.814] |
| probe @r25 | 0.700 [0.648, 0.748] |
| probe @r50 | 0.679 [0.627, 0.730] |
| probe @r75 | 0.733 [0.684, 0.778] |
| probe @end | 0.792 [0.747, 0.834] |
| thinking length | 0.676 [0.623, 0.728] |
| p_after (4B) | 0.706 [0.657, 0.757] |
| p_direct (4B) | 0.534 [0.477, 0.588] |
| DeepConf mean | 0.574 [0.516, 0.630] |
| DeepConf tail | 0.526 [0.467, 0.581] |
| DeepConf bottom-10% | 0.713 [0.663, 0.762] |
| DeepConf lowest group | 0.729 [0.679, 0.778] |
| surface (log prompt length + subject) | 0.653 [0.598, 0.703] |

## Pre-registered hypotheses (Holm over H1b, H2b)

| | comparison | diff [95% CI] | p | verdict |
|---|---|---|---|---|
| H1b | probe@end − p_after | +0.086 [+0.044, +0.126] | 0.000 | PASS |
| H2b | probe@pre (AUROC 0.771, needs ≥ 0.62) − p_direct | +0.236 [+0.166, +0.311] | 0.000 | PASS |
| H2b | probe@pre − surface | +0.118 [+0.063, +0.170] | 0.000 | (same) |

## Probe layer / C (chosen by 5-fold CV on the pilot)

| position | layer | C | CV AUROC | test AUROC |
|---|---|---|---|---|
| pre | 28 | 0.0001 | 0.737 | 0.771 |
| r25 | 12 | 0.0001 | 0.693 | 0.700 |
| r50 | 28 | 0.0001 | 0.715 | 0.679 |
| r75 | 24 | 0.0001 | 0.677 | 0.733 |
| end | 20 | 0.001 | 0.784 | 0.792 |
