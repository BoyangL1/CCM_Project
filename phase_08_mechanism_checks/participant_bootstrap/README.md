# Participant bootstrap

Are route-memory effects and joint recovery sensitive to participant composition?

Reuse saved results; no simulations or refitting. Average seeds within each participant, then sample 18 participants with replacement **5,000 times** (seed 20261210). Shared sampling weights preserve paired conditions. Pointwise 95% intervals are bootstrap percentiles. Seed histories, mazes and fitted parameters stay fixed; seed-based intervals are shown separately.

| Route-memory success loss | Estimate | Participant 95% interval |
|---|---:|---:|
| SR intact | 7.35 points | 6.89–7.87 |
| SR forgetting | 7.87 points | 7.14–8.60 |
| Difference | 0.52 points | −0.31–1.37 |

Route-memory effects remain positive; evidence for a larger effect under SR forgetting remains inconclusive. Joint recovery remains less reliable with weak forgetting. Participant intervals are not uniformly wider than seed intervals.

[Figure](figures/participant_bootstrap.png): A, route-memory losses; B, joint mechanism accuracy; C, complete recovery of mechanism and both strengths. Results: `results/summary.csv`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_08_mechanism_checks/participant_bootstrap/run.py
```

Add `--stage figures` to redraw. Coverage is limited to these two analyses, using [their original splits](../README.md). The 18 fitted profiles cannot establish population-wide robustness. Zero-width intervals indicate no observed variation, not certainty; leave-one-person-out ranges are descriptive, not confidence intervals.
