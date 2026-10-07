# Pilots on TR (n=60 top-risk held-out items; A0 accuracy 0.300)

## Memory
- A0 0.300 | I8 retrieved 0.267 (+7/−9, p=0.804) | I9 random 0.267
- I8 vs I9 (similarity, not just extra context): +6/−6, p=1
- by retrieval similarity: high (>=0.6, n=15) A0 0.333 -> I8 0.400; low (n=45) A0 0.289 -> I8 0.222
- KEEP: no

## Self-consistency (5 samples, temperature 0.6)
- A0 (greedy) 0.300 | mean single sample 0.330 | **majority vote 0.350** (+9/−6, p=0.607)
- accuracy by agreement: unanimous (n=8) vote 0.500; split (n=52) vote 0.327
- risk signal on TR, AUROC for 'A0 wrong': sample disagreement 0.636 vs V1 risk 0.598
- output tokens: 5 samples = 43812/item; adaptive (stop at 3 if unanimous) = 40405/item
- KEEP (pre-registered rule): no
