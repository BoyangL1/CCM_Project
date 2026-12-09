# Phase 02 — Shortest paths and excess path length

Validate the four-neighbor A* implementation and describe human route lengths. This is a data analysis, not a fitted navigation model.

## Run

From the repository root:

```bash
python phase_02_epl/src/run.py
# Redraw trial-distribution panels and their summary tables:
python phase_02_epl/src/trial_distributions.py
```

## Measures and checks

`EPL = recorded moves − shortest-path moves`, measured from the **actual recorded start**. The entire human trajectory is retained. `first_goal_path_length` and `first_goal_EPL` separately support first-goal comparisons; they are missing when no goal visit occurred. The original A* returns node counts, while `ccm.astar.distance()` returns moves; subtracting consistently defined counts gives the same EPL.

All 4,500 trials remain. `success` preserves the source task label; `route_censored` marks paths that never reach the grid goal. Such paths have incomplete-route arithmetic, not completed-route inefficiency, and may have negative EPL. There are **244 censored paths and 21 negative observed values**. Neither is dropped or clamped.

A* agrees with independent BFS and a direct translation of the MATLAB search on **2,124 traversable start/goal pairs**. MATLAB itself was not executed. Mean observed EPL is **4.4753 moves** across all records and **3.2436 moves** among successful, grid-goal-reaching records. The successful subset is selected by outcome and should not replace the all-trial accounting.

## Outputs and interpretation

- `results/human_epl.csv`: trial-level measures, source labels, goal visits, and censoring flags.
- `results/human_epl_by_trial.csv`: participant-aggregated curves; bands are ±1 SEM across 18 participants.
- `results/astar_validation.csv` and `validation.json`: independent path and arithmetic checks.
- `results/epl_distribution_by_trial_{bins,summary}.csv`: exact histogram counts and concentration measures.
- `figures/epl_by_trial.png` and `epl_distribution.png`: main descriptive summaries.
- `figures/epl_distribution_trial_XX.png` and overview panels: identical one-move bins, with EPL=0 isolated. Percentages retain all 450 records at each trial position as the denominator; near-zero means 0 ≤ EPL ≤ 2.

Trial distributions pool repeated records descriptively. Their bars are not independent observations for significance testing. Trial starts change, so a declining EPL curve alone does not isolate learning. See Phase 03 for likelihood replication.
