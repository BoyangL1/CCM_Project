# Joint recovery

Can one simulated participant's record reveal both forgetting and lapses?

All-memory forgetting applies `M ← (1−δ)M + δI` and decays route/maze-visit counts by `1−δ` after each trial. Lapses use `(1−ε)P_Hybrid + εU`, with U uniform over legal moves. Online learning continues. Use the [shared protocol](../README.md), 20 seeds and δ = {0, 0.05, 0.5} crossed with ε = {0, 0.05, 0.35}: **3,240 individual 100-trial records**.

Each candidate scores recorded actions before updating. Select family parameters by action likelihood on mazes 16–20; compare frozen settings on 21–25. The 110 candidate pairs include single-constraint boundaries; zero rates determine the reported mechanism. Calibration ties propagate without evaluation-based parameter selection.

With weak forgetting, both mechanisms are identified in **81.1–92.8%** of records, but complete recovery is **33.9–40.6%**. Strong forgetting raises complete recovery to **72.5–82.2%**. Lapse-only controls acquire false forgetting in **6.7–9.2%** of records.

[Figure](figures/joint_recovery.png): A, mechanism confusion; B, mechanism versus complete recovery; C–D, parameter accuracy given the true family. Complete recovery requires the unique correct mechanism and parameter pair. Pointwise 95% Student-t intervals reflect 20 seed cohorts; [participant intervals](../participant_bootstrap/README.md) are separate. Results: `results/summary.csv`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_08_mechanism_checks/joint_constraints_recovery/run.py
```

Add `--stage figures` to redraw. Known baseline parameters and grid-aligned strengths limit generalization; planning mixtures are untested.
