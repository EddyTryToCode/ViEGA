# ViEGA V0 — automatic summary (2026-10-08 03:32 UTC)

Policy frozen in commit 46db548 (docs/viega_policy_v0_FROZEN.md). 34 GT-confirmed errors excluded.

## T — held-out VMMU (n=200, budget-exhausted 50)
- A0: 0.680 [0.611, 0.744]
- V0-self: 0.700 [0.631, 0.763] (+11/−7, McNemar p=0.481)
- V0-escalate (Gemini on 25%): 0.835 [0.776, 0.884]; Gemini alone 0.935 [0.891, 0.965]

## M — MMMU-Pro (n=548, budget-exhausted 432)
- A0: 0.370 [0.330, 0.412]
- V0-self: 0.370 [0.330, 0.412] (+68/−68, McNemar p=1)

## X — remaining budget-exhausted VMMU items (n=544; all three runs present)
- A0 (original baseline): 0.386 [0.345, 0.428]
- C0 rerun (control): 0.414 [0.372, 0.456]  vs A0 +82/−67, McNemar p=0.251
- I5: 0.392 [0.350, 0.434]  vs A0 +98/−95, McNemar p=0.886;  **vs C0 rerun +90/−102, McNemar p=0.427** (the I5 effect net of retrying)

## FULL VMMU (n=2514, budget-exhausted 641)
- A0 (baseline): 0.671 [0.653, 0.690]
- V0-self: 0.673 [0.655, 0.692] (+117/−112, McNemar p=0.792)
- V0-escalate (Gemini on 25%): 0.794 [0.778, 0.810]; Gemini alone 0.924 [0.913, 0.934]
