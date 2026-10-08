# ViEGA-U — training-free dynamic threshold (rank of thinking tokens + adaptive conformal), 5 random orders

| model · benchmark | answering all: accuracy | target error on kept answers | kept (coverage) | actual error on kept | accuracy on kept |
|---|---|---|---|---|---|
| qwen · VMMU (n=2514) | 0.671 | ≤ 15% | 40% | 0.182 ± 0.012 ✗ | 0.818 |
| qwen · VMMU (n=2514) | 0.671 | ≤ 20% | 50% | 0.195 ± 0.018 ✓ | 0.805 |
| qwen · MMMU-Pro (n=1730) | 0.557 | ≤ 20% | 30% | 0.318 ± 0.012 ✗ | 0.682 |
| qwen · MMMU-Pro (n=1730) | 0.557 | ≤ 30% | 40% | 0.342 ± 0.008 ✗ | 0.658 |
| gemini · VMMU (n=2514) | 0.924 | ≤ 3% | 54% | 0.015 ± 0.001 ✓ | 0.985 |
| gemini · VMMU (n=2514) | 0.924 | ≤ 5% | 61% | 0.018 ± 0.001 ✓ | 0.982 |
| gemini · MMMU-Pro (n=429) | 0.834 | ≤ 10% | 1% | 0.046 ± 0.092 ✓ | 0.954 |
| gemini · MMMU-Pro (n=429) | 0.834 | ≤ 15% | 5% | 0.028 ± 0.056 ✓ | 0.972 |
