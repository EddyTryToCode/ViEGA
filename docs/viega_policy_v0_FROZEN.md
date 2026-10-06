# ViEGA policy V0 — FROZEN 2026-10-06 (before any test-set result was inspected)

Derived only from dev set H (C0′ = runs/E1/thinking/C0, I5 = runs/E2/thinking/I5, I7 = runs/E2/thinking/I7).
Evidence on H: budget-exhausted items (n=55) C0′ 29.1% → I5 43.6% (+14/−6); non-exhausted (n=155) I5 hurts (+11/−21);
I7 (24k budget) does not help (+8/−7). Test-time signal only; no GT, no human variants.

```
A0  = Qwen3-VL-8B-Thinking answer (C0 prompt, 12k thinking budget) — always computed
s   = A0.completion_tokens >= 12000            # thinking budget exhausted
V0-self      : answer = I5(x) if s else A0     # self-describe -> text-only reasoning, same model
V0-escalate  : answer = Gemini(x) if s else A0 # cascade tier (Gemini 3.8 Flash predictions)
```
Evaluation sets, each scored once with this exact rule: T (runs/E3, held-out VMMU), M (runs/E4, MMMU-Pro),
X (runs/E5, all remaining budget-exhausted VMMU items; paired control = C0 rerun on the same items).
Primary metric: accuracy vs A0 (paired McNemar); cost = extra output tokens; GT-confirmed errors excluded (sensitivity: included).
