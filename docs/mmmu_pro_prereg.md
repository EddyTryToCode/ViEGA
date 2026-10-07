# MMMU-Pro full run — pre-registration (07/10/2026, before any result on the 1,580 new items)

**Purpose.** Test whether ViEGA, built only on Vietnamese VMMU, transfers unchanged to a full English benchmark
(MMMU-Pro `vision`, 1,730 items, 30 subjects; questions embedded in the image like VMMU).

**Runs (one shot, no reruns of finished items).**
1. Qwen3-VL-8B-Thinking, same config as all VMMU runs (llama.cpp b11053, Q4_K_M, f16 KV, 12k thinking budget,
   VMMU's answer instruction), on all MF items (150 already done) → `runs/E4/thinking/C0`.
2. Gemini 3.8 Flash on MG = MC ∪ top-55% risk items under each frozen ranker (V1, V2-frozen, reasoning length),
   minus items already answered → `runs/E4/gemini_flash/C0`. Spend cap set to the remaining Google credit.

**Frozen inputs** (all committed before the run): `results/thesis/viega/router_v1.json`, `viega_final.json`,
`router_v2_history.json` (last version = V2 frozen), calibration split `sets/MC.csv` (300 random items, seed 3407),
analysis `scripts/mmmu_pro.py analyze`. Test items = MF minus MC (1,430).

**Pre-registered outcomes (reported whatever they are).**
- *Transfer (budget mode):* ViEGA-V1 accuracy minus expected random escalation, at 20/30/40/50% escalation, with 95%
  bootstrap CI. Success = CI above 0 at all four budgets. V2 (no ground truth) and reasoning-length-only reported alongside.
- *Guarantee recalibration:* kept-answer error on the test items vs targets 20/25/30%, for (a) VMMU thresholds unchanged,
  (b) thresholds recalibrated on MC with ground truth, (c) recalibrated GT-free (disagreement with Gemini).
  Success = (b) meets every target; (c) reported as the GT-free variant.

**Known caveats.** VMMU's Vietnamese answer instruction is used for consistency, so Qwen's MMMU-Pro accuracy is not
comparable to the official leaderboard. Random-escalation accuracy uses Gemini accuracy estimated on the random MC items.
