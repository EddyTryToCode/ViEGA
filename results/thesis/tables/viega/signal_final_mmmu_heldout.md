# Final ViEGA signal on held-out MMMU-Pro (n=1330; Qwen accuracy 0.558)

| signal | AUROC [95% bootstrap CI] | acc. of most-confident 50% | 70% | 90% |
|---|---|---|---|---|
| primary: p_after | 0.697 [0.668, 0.727] | 0.704 | 0.652 | 0.596 |
| secondary: p_after + length | 0.673 [0.644, 0.701] | 0.666 | 0.646 | 0.594 |
| thinking length | 0.637 [0.608, 0.667] | 0.632 | 0.634 | 0.586 |

Pre-registered success (primary CI lower bound 0.668 > length AUROC 0.637): YES

## Dynamic threshold (ACI on the stream rank of 1 − p_after; 5 random orders)

| target error on kept | kept | actual error on kept |
|---|---|---|
| ≤ 20% | 42% | 0.285 ± 0.008 |
| ≤ 30% | 47% | 0.297 ± 0.008 |
