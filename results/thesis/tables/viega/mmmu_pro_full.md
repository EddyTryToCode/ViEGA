# MMMU-Pro full — one-shot evaluation (pre-registered: docs/mmmu_pro_prereg.md)

MF = 1730 items · calibration MC = 300 · test = 1430. Qwen-Thinking on test: 0.557; Gemini (estimated on the random MC items): 0.850.

## Budget mode (frozen rankers, no MMMU-Pro data used)

| escalate | V1 (VMMU, GT) | V2 (VMMU, no GT) | length only | random (expected) | V1 − random, 95% bootstrap CI |
|---|---|---|---|---|---|
| 10% | 0.608 | 0.610 | 0.610 | 0.586 | +0.022 [+0.010, +0.036] |
| 20% | 0.655 | 0.653 | 0.659 | 0.615 | +0.039 [+0.022, +0.056] |
| 30% | 0.682 | 0.688 | 0.685 | 0.645 | +0.037 [+0.016, +0.059] |
| 40% | 0.700 | 0.701 | 0.703 | 0.674 | +0.026 [+0.001, +0.051] |
| 50% | 0.729 | 0.721 | 0.720 | 0.703 | +0.025 [-0.003, +0.054] |

## Guarantee mode on the 1,430 test items (kept answers' error ≤ target, 95%)

| target | VMMU thresholds (no recalibration) | recalibrated on MC with GT | recalibrated on MC, GT-free (Gemini disagreement) |
|---|---|---|---|
| 20% | kept 68%, error 0.363 ✗ | kept 0%, error 0.000 ✓ | kept 0%, error 0.000 ✓ |
| 25% | kept 76%, error 0.361 ✗ | kept 0%, error 0.000 ✓ | kept 0%, error 0.000 ✓ |
| 30% | — | kept 0%, error 0.000 ✓ | kept 0%, error 0.000 ✓ |
