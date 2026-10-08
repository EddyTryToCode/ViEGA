# Probe night — pre-registered results (docs/probe_plan_FROZEN.md)

Held-out MMMU-Pro items with states and frozen p_after: **1330** / 1330; pilot states 400; VMMU H 210, X 550, T 200.

## Table 1 — all techniques, same held-out items (AUROC for 'answer wrong')

| technique | AUROC [95% bootstrap CI] |
|---|---|
| thinking length | 0.637 [0.607, 0.668] |
| p_after (FROZEN, Kadavath 2022) | 0.697 [0.668, 0.727] |
| p_direct (no reasoning) | 0.554 [0.525, 0.585] |
| P(True) (Kadavath 2022) | 0.566 [0.534, 0.598] |
| verbalized 0-100 (Tian 2023) | 0.608 [0.587, 0.629] |
| entropy of answer, no reasoning | 0.579 [0.548, 0.609] |
| image-information score (VAUQ-simpl., risk = -IS) | 0.577 [0.547, 0.608] |
| VAUQ-simpl. H - 1.7*IS (alpha on pilot) | 0.578 [0.547, 0.608] |
| DeepConf mean (Fu 2025 / Malinin 2021) | 0.578 [0.547, 0.609] |
| DeepConf tail (last 2048) (Fu 2025 / Malinin 2021) | 0.541 [0.509, 0.572] |
| DeepConf bottom-10% groups (Fu 2025 / Malinin 2021) | 0.681 [0.653, 0.710] |
| DeepConf lowest group (Fu 2025 / Malinin 2021) | 0.701 [0.674, 0.728] |
| mean token NLL (Fu 2025 / Malinin 2021) | 0.507 [0.475, 0.540] |
| mean token entropy (Fu 2025 / Malinin 2021) | 0.522 [0.490, 0.554] |
| probe @pre (primary training) | 0.703 [0.675, 0.729] |
| probe @r25 (primary training) | 0.681 [0.652, 0.710] |
| probe @r50 (primary training) | 0.680 [0.653, 0.709] |
| probe @r75 (primary training) | 0.708 [0.680, 0.737] |
| probe @end (primary training) | 0.756 [0.730, 0.781] |

## Pre-registered hypotheses (Holm over H1, H2; one-sided bootstrap p)

| | comparison | diff AUROC [95% CI] | p | verdict |
|---|---|---|---|---|
| H1 | probe@end − p_after | +0.059 [+0.035, +0.082] | 0.000 | PASS |
| H2 | probe@pre (AUROC 0.703, needs ≥ 0.62) − p_direct | +0.148 [+0.109, +0.189] | 0.000 | PASS |
| H2 | probe@pre − surface (log prompt length + subject, AUROC 0.589) | +0.113 [+0.084, +0.142] | 0.000 | (same) |

## Probe settings (descriptive; layer and C chosen by CV on training data)

| training | position | layer | C | CV AUROC (train) | held-out MMMU-Pro AUROC | VMMU T AUROC |
|---|---|---|---|---|---|---|
| primary (pilot+VMMU H+X) | pre | 28 | 0.001 | 0.664 | 0.703 | 0.742 |
| primary (pilot+VMMU H+X) | r25 | 36 | 0.0001 | 0.651 | 0.681 | 0.699 |
| primary (pilot+VMMU H+X) | r50 | 24 | 0.0001 | 0.664 | 0.68 | 0.729 |
| primary (pilot+VMMU H+X) | r75 | 24 | 0.0001 | 0.676 | 0.708 | 0.784 |
| primary (pilot+VMMU H+X) | end | 16 | 0.001 | 0.737 | 0.756 | 0.824 |
| VMMU only (H+X) | pre | 28 | 0.01 | 0.644 | 0.565 | — |
| VMMU only (H+X) | r25 | 20 | 0.0001 | 0.602 | 0.658 | — |
| VMMU only (H+X) | r50 | 24 | 0.0001 | 0.644 | 0.63 | — |
| VMMU only (H+X) | r75 | 28 | 0.0001 | 0.648 | 0.654 | — |
| VMMU only (H+X) | end | 12 | 0.01 | 0.727 | 0.639 | — |
| MMMU-Pro pilot only | pre | 36 | 0.0001 | 0.71 | 0.717 | — |
| MMMU-Pro pilot only | r25 | 20 | 0.0001 | 0.688 | 0.691 | — |
| MMMU-Pro pilot only | r50 | 20 | 0.0001 | 0.717 | 0.703 | — |
| MMMU-Pro pilot only | r75 | 36 | 0.0001 | 0.702 | 0.704 | — |
| MMMU-Pro pilot only | end | 20 | 0.001 | 0.786 | 0.769 | — |

Label-free probe @end (SEP-style, pseudo-label p_after < median on 400 pilot items, no ground truth): AUROC 0.672 [0.643, 0.703]

## Routing to Gemini Flash (descriptive; 1330 held-out items with a Gemini answer)

Qwen alone 0.558, Gemini alone 0.818.

| risk score | acc @10% sent | @20% | @30% | @40% | Qwen thinking tokens avoided @30% (pre-routing only) |
|---|---|---|---|---|---|
| random | 0.577 | 0.612 | 0.641 | 0.665 | 31% |
| oracle (Qwen wrong first) | 0.631 | 0.703 | 0.771 | 0.835 | 41% |
| p_after | 0.611 | 0.650 | 0.684 | 0.712 | — |
| probe @pre | 0.587 | 0.629 | 0.663 | 0.689 | 36% |
| probe @end | 0.595 | 0.638 | 0.677 | 0.720 | — |
| thinking length | 0.608 | 0.646 | 0.682 | 0.702 | — |

## L1 — instruction language (paired, same items)

| set | n | acc VN instr. | acc EN instr. | VN-wrong→EN-right | VN-right→EN-wrong | McNemar p |
|---|---|---|---|---|---|---|
| MMMU-Pro LM | 400 | 0.570 | 0.550 | 30 | 38 | 0.396 |
| VMMU H | 210 | 0.633 | 0.657 | 21 | 16 | 0.511 |

p_after AUROC on 400 MMMU-Pro items: VN instruction 0.711, EN instruction 0.730; thinking length: VN 0.620, EN 0.662

## Diagnosis bridge — pre-generation risk on F by failure family (descriptive)

| family | n | mean risk @pre |
|---|---|---|
| INCOMPLETE | 6 | 0.451 |
| INTEGRATION | 33 | 0.581 |
| REASONING_OR_KNOWLEDGE | 99 | 0.535 |
| UNSTABLE | 40 | 0.499 |
| VISUAL_EVIDENCE | 22 | 0.522 |
