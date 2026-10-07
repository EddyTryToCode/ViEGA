# ViEGA V1 — FROZEN 2026-10-07 (router fitted on VMMU minus T; T not inspected for V1)

**Why V1 changes direction.** V0-self (I5 when the thinking budget is exhausted) was null at scale: full VMMU 67.1% → 67.3%
(+117/−112, p=0.79); on X, I5 vs a plain rerun +37/−41. Escalation was the only action that worked (V0-escalate 79.4%).
So V1 keeps two actions — KEEP (A0) and ESCALATE (strong model) — and improves *which* items are escalated, at any budget.

**Signals explored on dev data (VMMU minus T), cross-validated AUROC for "A0 is wrong":**
reasoning length 0.713; logistic model on test-time metadata 0.762; + Thinking/Instruct answer agreement 0.765;
reasoning-trace text features (hedging, repetition, answer switches) add nothing (0.715 → 0.715, n=675 traces);
rerun agreement inside budget-exhausted items 0.525. → V1 uses the metadata model only (no extra model calls).

**Router.** `src/thesis/viega.py`, coefficients and budget thresholds in `results/thesis/viega/router_v1.json`.
Escalate iff risk(x) ≥ τ_b, τ_b = (1−b) quantile of training risk, b ∈ {10, 20, 30, 40, 50}%.

**Test protocol.** `python scripts/viega_v1.py test` scores T once (A0 = runs/E3/thinking/C0, i.e. a fresh run, not the
training baseline). Report accuracy, realised escalation rate, random escalation at the same rate, McNemar vs A0.

**References** (verified, docs/refs.bib): Chen et al. 2023 FrugalGPT (arXiv:2305.05176); Gupta et al. 2024 (arXiv:2404.10136);
Yue et al. ICLR 2024 (arXiv:2310.03094); Aggarwal et al. NeurIPS 2024 AutoMix (arXiv:2310.12963); Ong et al. 2024 RouteLLM
(arXiv:2406.18665); Wang et al. ICLR 2023 self-consistency (arXiv:2203.11171); Geifman & El-Yaniv 2017 (arXiv:1705.08500);
Bouchard et al. 2026 (arXiv:2605.06350).
