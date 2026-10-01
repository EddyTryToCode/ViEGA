"""Thesis experiment package: counterfactual failure diagnosis and intervention routing (ViEGA).

Modules:
    paths        Canonical locations of inputs and outputs.
    data         VMMU item loading, diagnostic sets (H, F) and input variants (human / auto).
    prompts      Prompt templates for diagnostic conditions (C0-C5) and interventions (I1-I5).
    client       Async OpenAI-compatible chat client (llama-server, OpenRouter, Gemini) with resume-safe usage.
    runner       Condition runner writing prediction JSONL records with provenance.
    attribution  Pre-registered rules mapping condition outcomes to failure families.
    stats        Confidence intervals, paired tests, agreement and clustered bootstrap.
    routing      Offline policy simulation for ViEGA V0/V1 and cost-accuracy Pareto analysis.
"""
