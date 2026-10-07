# ViEGA V3 — convergence-aware self-intervention — FROZEN 2026-10-07 (before inspecting T or M for this rule)

Designed on dev data only: X (VMMU budget-exhausted items outside H/T; A0 = C0 rerun, I5 = self-describe) and H.
Dev evidence: on 394 X items where A0 exhausted its thinking budget, I5's answer was right 45.6% when the I5 run
converged (<12k thinking tokens) vs 31.6% when it also exhausted; A0 was 27.2% / 37.5% on the same groups.
"Take I5 iff it converged": 34.8% → 39.6% (+32/−13). On tagged items, also skipping abstract/symbolic images: +23/−4.

```
A0 = Qwen answer (image, 12k thinking budget)
if A0 exhausted its budget:
    run I5 (Qwen describes the image itself, then reasons on text only)
    if I5 converged (completion_tokens < 12000): answer = I5
    else:                                        answer = A0
else: answer = A0
```
V3a (primary, needs no tagger): the rule above. V3b (secondary): additionally skip I5 when the image is abstract/symbolic
(visual-type tag), evaluated once tags exist for the test items.
Test sets, each scored once: T (held-out VMMU, A0 = runs/E3/thinking/C0, I5 = runs/E3/thinking/I5) and M (MMMU-Pro 150,
runs/E4). Paired McNemar vs A0; GT-confirmed errors excluded. Fully self-reliant: no external model, no ground truth.
