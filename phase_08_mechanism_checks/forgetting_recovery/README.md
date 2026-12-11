# Forgetting recovery

Can one simulated participant's record reveal the forgetting mechanism and strength?

**SR-only:** after every trial, `M ← (1−δ)M + δI`. **All-memory:** also multiply successful-route and maze-visit counts by `1−δ`, after accumulation. Within-trial memory is unchanged. Use the [shared protocol](../README.md), 20 seeds, baseline and δ = 0.05, 0.2, 0.5: **2,520 individual 100-trial records**.

Each candidate replays the same actions and scores their probabilities before updating: `NLL = −Σ log P(action | history)`. Select strength on mazes 16–20; compare frozen candidates on 21–25. The 21 candidates include one shared baseline. Calibration ties remain unresolved by evaluation.

Both mechanism and strength are recovered in **89.4–95.8%** of moderate/strong all-memory records. SR-only strength remains difficult: at δ = 0.5, mechanism accuracy is **87.5%**, but exact-strength accuracy is **21.1%**, even with the true family known. Baseline accuracy is **90.3%**.

[Figure](figures/recovery.png): A, mechanism confusion; B, mechanism accuracy; C–D, strength recovery conditional on the true family. Pointwise 95% Student-t intervals reflect 20 seed cohorts, not participant uncertainty. Results are in `results/summary.csv`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_08_mechanism_checks/forgetting_recovery/run.py
```

Add `--stage figures` to redraw. Recovery assumes known baseline parameters and grid-aligned strengths; lapses and combined constraints are excluded.
