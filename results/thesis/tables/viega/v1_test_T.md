# ViEGA V1 on held-out T (n=200), router frozen in router_v1.json

A0 (Qwen alone) 0.680 · Gemini alone 0.935 · V0 (escalate if exhausted, 25%) 0.835

| budget | escalated on T | V1 accuracy | random escalation (same rate) | vs A0 (McNemar) |
|---|---|---|---|---|
| 10% | 9.0% | 0.740 | 0.703 | +12/−0, p=0.00049 |
| 20% | 20.5% | 0.815 | 0.732 | +27/−0, p=1.5e-08 |
| 30% | 27.5% | 0.845 | 0.750 | +33/−0, p=2.3e-10 |
| 40% | 34.0% | 0.865 | 0.767 | +38/−1, p=1.5e-10 |
| 50% | 45.5% | 0.890 | 0.795 | +44/−2, p=3.1e-11 |
