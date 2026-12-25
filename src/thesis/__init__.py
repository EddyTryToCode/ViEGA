"""ViEGA thesis package: an agent that reads the reliability of a local vision-language model from its hidden states
and acts on it (think budget, keep, escalate to Gemini, abstain). Module map by the three tiers of thesis figure 3.2;
src/README.md has the same map in Vietnamese, and DEMO/12_kien_truc_tac_tu.py checks it against the code.

Solving tier
    data         VMMU items (page image + answer instruction; ground truth kept out of prompts).
    prompts      Prompt templates for the original input (C0), input variants and the five fixes (I1-I5).
    agent_live   Live tools: think with a token budget on llama-server (streamed), read hidden states, call Gemini.
Monitoring tier
    agent        LinearProbe, SensorCalibration: the two probes read before thinking.
    (training of the five tools and the combiner lives in scripts/score_reserve_07_11.py: fit_tools, head)
Control tier
    agent        Memory, Planner.plan (budget, Algorithm 3.1), PostCheck + Planner.keep (self-check), calibrate (V, R),
                 ViEGAAgent.solve (the per-question loop).
Shared
    bench        Fixed split by exam: train / choose / score.
    paths        Canonical locations of inputs and outputs.
    client       Async OpenAI-compatible chat client (llama-server, Gemini) with retries and a cost cap.
    runner, cli  Run one condition or fix over a set of items, write per-item JSONL with provenance.
    stats        Confidence intervals, paired tests, clustered bootstrap.
Early error survey (thesis section 4.2)
    attribution, analysis, variants_gen, labeling
Earlier designs, kept for the early experiments and tests
    viega, routing  first keep-or-escalate router on external signals; replaced by the combiner and Algorithm 3.2.
    probe_api       probe export with a fixed threshold; the agent uses agent.LinearProbe.
"""
