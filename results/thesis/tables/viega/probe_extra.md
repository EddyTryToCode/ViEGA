# Probe night — EXPLORATORY follow-ups (not pre-registered)

Held-out labels were already used once for the pre-registered scoring; everything below is exploratory. Layers fixed to those chosen by CV in the pre-registered run (pre: 28, end: 16).

## A. Robustness

| subset | n | wrong % | probe@end | p_after | diff | probe@pre | p_direct |
|---|---|---|---|---|---|---|---|
| all held-out | 1330 | 44.2% | 0.756 | 0.697 | +0.059 | 0.703 | 0.554 |
| excl. budget-exhausted | 1303 | 43.1% | 0.747 | 0.683 | +0.064 | 0.704 | 0.536 |
| excl. non-letter parsed answers | 1303 | 43.1% | 0.749 | 0.683 | +0.066 | 0.705 | 0.535 |
| excl. both | 1301 | 43.0% | 0.748 | 0.682 | +0.066 | 0.704 | 0.535 |

CV-seed variation (C re-chosen with 5 different fold splits): probe@pre AUROC 0.703–0.703; probe@end AUROC 0.756–0.756

## B. How many in-domain labelled items does the probe need? (10 random draws of the pilot each)

| pilot items | probe@pre, pilot only | probe@pre, + VMMU H+X | probe@end, pilot only | probe@end, + VMMU H+X |
|---|---|---|---|---|
| 0 | — | 0.627 | — | 0.714 |
| 50 | 0.650 ± 0.030 | 0.644 ± 0.026 | 0.697 ± 0.028 | 0.724 ± 0.007 |
| 100 | 0.673 ± 0.036 | 0.656 ± 0.030 | 0.717 ± 0.029 | 0.734 ± 0.005 |
| 200 | 0.701 ± 0.009 | 0.688 ± 0.010 | 0.733 ± 0.018 | 0.746 ± 0.005 |
| 400 | 0.720 | 0.703 | 0.746 | 0.756 |

## C. Guarantee mode: keep Qwen's answer only below a risk threshold calibrated on the 400 pilot items (SGR, δ = 0.05); escalate the rest

Qwen error on held-out without ViEGA: 44.2%.

| risk score | target max error | held-out coverage (kept) | held-out error on kept | target met |
|---|---|---|---|---|
| probe@end | 20% | 31.1% | 15.9% | yes |
| probe@end | 25% | 37.4% | 19.7% | yes |
| probe@end | 30% | 43.3% | 22.0% | yes |
| probe@pre (before generation) | 20% | 0.0% | nan% | — |
| probe@pre (before generation) | 25% | 0.0% | nan% | — |
| probe@pre (before generation) | 30% | 33.5% | 23.1% | yes |
| p_after | 20% | 0.0% | nan% | — |
| p_after | 25% | 0.0% | nan% | — |
| p_after | 30% | 17.3% | 22.6% | yes |
| thinking length | 20% | 0.0% | nan% | — |
| thinking length | 25% | 0.0% | nan% | — |
| thinking length | 30% | 0.0% | nan% | — |

| risk score | acc. of most-confident 50% | 70% | 90% | AURC (lower better) |
|---|---|---|---|---|
| probe@end | 0.753 | 0.657 | 0.591 | 0.243 |
| probe@pre (before generation) | 0.698 | 0.646 | 0.586 | 0.281 |
| p_after | 0.704 | 0.652 | 0.596 | 0.300 |
| thinking length | 0.632 | 0.634 | 0.586 | 0.340 |

## D. Combination [probe@end, p_after, log length], fitted on pilot out-of-fold scores

AUROC 0.760 [0.734, 0.785]; vs probe@end alone +0.004 [+0.002, +0.007]. Coefficients (standardised): {'probe@end': np.float64(1.0), '1-p_after': np.float64(0.18), 'log length': np.float64(-0.13)}
