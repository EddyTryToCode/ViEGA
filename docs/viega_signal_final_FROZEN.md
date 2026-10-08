# ViEGA final self-assessment signal — FROZEN 2026-10-08 (before the 1,330 held-out MMMU-Pro items are scored)

Evidence used to decide (all already inspected): T (200, VMMU) and a 400-item random MMMU-Pro pilot
(results/thesis/viega/logprob_pilot/).
| signal (AUROC for "answer wrong") | T | MMMU-Pro pilot |
|---|---|---|
| p_after: P(own answer letter \| image, question, own reasoning) | 0.784 | 0.734 |
| thinking length | 0.777 | 0.687 |
| p_after + length (rank sum) | 0.790 | 0.717 |
| P(True) self-evaluation | 0.556 | — (dropped: adds −0.003 on T; keep rule was ≥ +0.02) |

**Primary (frozen):** rank by p_after only — parameter-free, no training, independent of thinking length, applicable to any
open model that exposes token probabilities. **Secondary:** p_after + length rank sum.
**Dynamic threshold:** Adaptive Conformal Inference on the percentile rank of (1 − p_after) within the stream, as in
scripts/viega_universal.py (W=200, audit 20%, gamma 0.02).

**Held-out test (scored once):** MF minus the 400 pilot ids (1,330 items), Qwen A0 = runs/E4/thinking/C0.
Report: AUROC (primary, secondary, length) with 95% bootstrap CI; accuracy of the most-confident 50/70/90%;
ACI stream at kept-error targets 20% and 30%. Success = primary AUROC CI lower bound > length AUROC point estimate.
