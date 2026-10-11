# Self-adapting ViEGA: VMMU → MMMU-Pro (EXPLORATORY, pre-specified: docs/adaptive_plan_FROZEN.md) — ADDENDUM 1: VMMU-chosen layers

50 random splits of the 1,330 held-out MMMU-Pro items: 830 feedback stream / 500 fixed evaluation. Values: mean [2.5 %, 97.5 % over splits]. Held-out labels were already used once (09/10), so this is not an independent test.

## probe@end (layer 12)

| new-domain labels n | adaptive (VMMU + n) | new-domain only (n) | p_after (no learning) |
|---|---|---|---|
| 0 (frozen) | 0.691 [0.661, 0.731] | — | 0.700 [0.670, 0.728] |
| 25 | 0.707 [0.646, 0.760] | — | 0.700 [0.670, 0.728] |
| 50 | 0.718 [0.675, 0.761] | 0.690 [0.591, 0.754] | 0.700 [0.670, 0.728] |
| 100 | 0.730 [0.693, 0.765] | 0.717 [0.658, 0.762] | 0.700 [0.670, 0.728] |
| 200 | 0.740 [0.702, 0.771] | 0.733 [0.688, 0.764] | 0.700 [0.670, 0.728] |
| 400 | 0.750 [0.722, 0.786] | 0.747 [0.706, 0.777] | 0.700 [0.670, 0.728] |
| 800 | 0.757 [0.730, 0.788] | 0.754 [0.729, 0.789] | 0.700 [0.670, 0.728] |

Guarantee mode (target error ≤ 30%, δ = 0.05) on the 500 evaluation items:

| threshold calibrated on | realised error | coverage | splits over target |
|---|---|---|---|
| VMMU (frozen probe) | 0.220 [0.164, 0.275] | 0.271 [0.242, 0.306] | 0% |
| 25 MMMU-Pro labels (probe) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 25 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 50 MMMU-Pro labels (probe) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 50 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 100 MMMU-Pro labels (probe) | 0.018 [0.000, 0.245] | 0.030 [0.000, 0.417] | 0% |
| 100 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 200 MMMU-Pro labels (probe) | 0.048 [0.000, 0.238] | 0.089 [0.000, 0.414] | 2% |
| 200 MMMU-Pro labels (p_after) | 0.014 [0.000, 0.223] | 0.012 [0.000, 0.213] | 0% |
| 400 MMMU-Pro labels (probe) | 0.189 [0.000, 0.291] | 0.370 [0.000, 0.553] | 2% |
| 400 MMMU-Pro labels (p_after) | 0.041 [0.000, 0.296] | 0.035 [0.000, 0.274] | 2% |
| 800 MMMU-Pro labels (probe) | 0.236 [0.168, 0.320] | 0.480 [0.416, 0.541] | 8% |
| 800 MMMU-Pro labels (p_after) | 0.167 [0.000, 0.303] | 0.129 [0.000, 0.274] | 4% |

## probe@pre (layer 28)

| new-domain labels n | adaptive (VMMU + n) | new-domain only (n) | p_after (no learning) |
|---|---|---|---|
| 0 (frozen) | 0.626 [0.587, 0.667] | — | 0.700 [0.670, 0.728] |
| 25 | 0.641 [0.582, 0.699] | — | 0.700 [0.670, 0.728] |
| 50 | 0.653 [0.600, 0.701] | 0.656 [0.584, 0.722] | 0.700 [0.670, 0.728] |
| 100 | 0.666 [0.611, 0.709] | 0.675 [0.616, 0.719] | 0.700 [0.670, 0.728] |
| 200 | 0.683 [0.639, 0.722] | 0.690 [0.647, 0.727] | 0.700 [0.670, 0.728] |
| 400 | 0.699 [0.671, 0.733] | 0.703 [0.670, 0.731] | 0.700 [0.670, 0.728] |
| 800 | 0.714 [0.688, 0.742] | 0.716 [0.686, 0.745] | 0.700 [0.670, 0.728] |

Guarantee mode (target error ≤ 30%, δ = 0.05) on the 500 evaluation items:

| threshold calibrated on | realised error | coverage | splits over target |
|---|---|---|---|
| VMMU (frozen probe) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 25 MMMU-Pro labels (probe) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 25 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 50 MMMU-Pro labels (probe) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 50 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 100 MMMU-Pro labels (probe) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 100 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 200 MMMU-Pro labels (probe) | 0.014 [0.000, 0.192] | 0.015 [0.000, 0.204] | 0% |
| 200 MMMU-Pro labels (p_after) | 0.014 [0.000, 0.223] | 0.012 [0.000, 0.213] | 0% |
| 400 MMMU-Pro labels (probe) | 0.099 [0.000, 0.275] | 0.129 [0.000, 0.386] | 0% |
| 400 MMMU-Pro labels (p_after) | 0.041 [0.000, 0.296] | 0.035 [0.000, 0.274] | 2% |
| 800 MMMU-Pro labels (probe) | 0.216 [0.135, 0.291] | 0.313 [0.190, 0.420] | 0% |
| 800 MMMU-Pro labels (p_after) | 0.167 [0.000, 0.303] | 0.129 [0.000, 0.274] | 4% |

## Pre-specified criteria (probe@end)

| | result | verdict |
|---|---|---|
| A1 | n=200 minus frozen: 0.048 [0.022, 0.069] | FAIL |
| A2 | smallest n with adaptive ≥ p_after: 25 | PASS |
| A3 | frozen threshold over target in 0% of splits; adaptive (n ≥ 200) worst 8% | FAIL |
