# Separate memory contributions

Which histories support navigation when SR is intact or forgetting?

Eight conditions independently set SR, successful-route and maze-visit forgetting to 0 or 0.5. After trial-end updates, including failed trials, decay selected memories:

`M ← (1−δSR)M + δSR I; E ← (1−δE)E; H ← (1−δH)H`.

E counts successful-trial edges; H counts maze visits. Within-trial memory is unchanged. Use the [shared protocol](../README.md), 100 paired seeds and evaluation mazes 21–25. Intervals are pointwise 95% Student-t intervals across seed cohorts, not participants.

Route forgetting reduces success by **7.35 percentage points** with intact SR and **7.87** with forgetting SR. Visit forgetting alone does not reduce mean success; adding it to route forgetting costs another **2.34** and **1.75** points. The larger route-memory effect under SR forgetting is inconclusive: **0.52 [−0.32, 1.36] points**.

[Figure](figures/memory_components.png): A, success; B, success loss; C, revisits/all moves; D, change in loss under SR forgetting. `results/summary.csv` and `contrasts.csv` contain estimates. Timeout excess uses 46 minus shortest distance, not a completed path length.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_08_mechanism_checks/memory_components/run.py
```

Add `--stage figures` to redraw. Participant uncertainty is analyzed [separately](../participant_bootstrap/README.md).
