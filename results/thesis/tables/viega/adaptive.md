# Self-adapting ViEGA: VMMU → MMMU-Pro (EXPLORATORY, pre-specified: docs/adaptive_plan_FROZEN.md)

50 random splits of the 1,330 held-out MMMU-Pro items: 830 feedback stream / 500 fixed evaluation. Values: mean [2.5 %, 97.5 % over splits]. Held-out labels were already used once (09/10), so this is not an independent test.

## probe@end (layer 16)

| new-domain labels n | adaptive (VMMU + n) | new-domain only (n) | p_after (no learning) |
|---|---|---|---|
| 0 (frozen) | 0.715 [0.686, 0.755] | — | 0.700 [0.670, 0.728] |
| 25 | 0.717 [0.672, 0.766] | — | 0.700 [0.670, 0.728] |
| 50 | 0.723 [0.678, 0.756] | 0.699 [0.592, 0.760] | 0.700 [0.670, 0.728] |
| 100 | 0.732 [0.698, 0.764] | 0.721 [0.655, 0.757] | 0.700 [0.670, 0.728] |
| 200 | 0.741 [0.704, 0.777] | 0.736 [0.694, 0.774] | 0.700 [0.670, 0.728] |
| 400 | 0.751 [0.722, 0.793] | 0.750 [0.716, 0.799] | 0.700 [0.670, 0.728] |
| 800 | 0.761 [0.734, 0.792] | 0.760 [0.736, 0.787] | 0.700 [0.670, 0.728] |

Guarantee mode (target error ≤ 30%, δ = 0.05) on the 500 evaluation items:

| threshold calibrated on | realised error | coverage | splits over target |
|---|---|---|---|
| VMMU (frozen probe) | 0.175 [0.112, 0.227] | 0.184 [0.161, 0.210] | 0% |
| 25 MMMU-Pro labels (probe) | 0.010 [0.000, 0.162] | 0.018 [0.000, 0.282] | 0% |
| 25 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 50 MMMU-Pro labels (probe) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 50 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 100 MMMU-Pro labels (probe) | 0.019 [0.000, 0.257] | 0.035 [0.000, 0.469] | 2% |
| 100 MMMU-Pro labels (p_after) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0% |
| 200 MMMU-Pro labels (probe) | 0.048 [0.000, 0.242] | 0.086 [0.000, 0.444] | 0% |
| 200 MMMU-Pro labels (p_after) | 0.014 [0.000, 0.223] | 0.012 [0.000, 0.213] | 0% |
| 400 MMMU-Pro labels (probe) | 0.190 [0.000, 0.294] | 0.364 [0.000, 0.573] | 2% |
| 400 MMMU-Pro labels (p_after) | 0.041 [0.000, 0.296] | 0.035 [0.000, 0.274] | 2% |
| 800 MMMU-Pro labels (probe) | 0.234 [0.143, 0.308] | 0.483 [0.398, 0.560] | 6% |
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
| A1 | n=200 minus frozen: 0.026 [0.002, 0.050] | FAIL |
| A2 | smallest n with adaptive ≥ p_after: 0 | PASS |
| A3 | frozen threshold over target in 0% of splits; adaptive (n ≥ 200) worst 6% | FAIL |
