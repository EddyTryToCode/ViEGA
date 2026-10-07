# ViEGA final — guarantee mode (kept answers' error ≤ target with 95% confidence)

## T — held-out VMMU (n=200; Qwen alone 0.680, strong model alone 0.935)

| target: kept error ≤ | kept by ViEGA (no API cost) | actual error of kept | target met? | overall accuracy |
|---|---|---|---|---|
| 10% | 8.0% | 0.000 | yes | 0.935 |
| 15% | 45.0% | 0.089 | yes | 0.905 |
| 20% | 63.0% | 0.135 | yes | 0.870 |
| 25% | 73.5% | 0.170 | yes | 0.835 |

## M — MMMU-Pro (distribution shift: guarantee not formally valid) (n=150; Qwen alone 0.540, strong model alone 0.793)

| target: kept error ≤ | kept by ViEGA (no API cost) | actual error of kept | target met? | overall accuracy |
|---|---|---|---|---|
| 10% | 13.3% | 0.350 | NO | 0.780 |
| 15% | 56.7% | 0.424 | NO | 0.673 |
| 20% | 67.3% | 0.426 | NO | 0.653 |
| 25% | 74.7% | 0.411 | NO | 0.640 |
