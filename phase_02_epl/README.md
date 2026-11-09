# Phase 02 — A* and excess path length

## Purpose

Measure human path inefficiency relative to a shortest route on the actual maze. Success is 94.93%, so EPL gives more behavioral detail while retaining the source's failure labels.

## Input

The immutable human trajectories and maze layouts audited in Phase 01, loaded through `ccm/data.py`. Original A* is `../original_code/Standard Functions (add to path)/ASTARPATH.m`. The [paper's methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC9616735/) define optimal paths on the 10 × 10 grid and count state visitations. No raw coordinates or elapsed-time records are reconstructed.

## Methods

Run from the project root:

```bash
python phase_02_epl/src/run.py
```

`ccm/astar.py` translates the original four-neighbor search, Euclidean heuristic, single-precision heuristic/F-score, column-major tie breaking, and neighbor enumeration. All cardinal moves cost one. Its `path_length()` returns **nodes**, matching the MATLAB return value, while `distance()` returns **edges**. CSV `human_path_length` and `optimal_path_length` use edges (grid transitions); additional node-count columns make the convention explicit. Subtracting node counts yields identical EPL:

`EPL = recorded transitions − optimal transitions = recorded nodes − optimal nodes`.

Every trial uses its **actual recorded start**, including the 36 differences from the design start labels. The entire recorded human trajectory is retained. For comparison with goal-terminated model simulations, `first_goal_path_length` and `first_goal_EPL` are also exported; they are NaN when the goal was never visited.

Failures remain in the 4,500-row table. `success` is the original task label, `task_failed` flags its failures, `ever_reached_grid_goal` records an independent trajectory fact, and `route_censored` flags routes never reaching the goal. Censored EPL is observed-length arithmetic, not a completed-route inefficiency estimate. It can be negative and is not clamped to zero. A task failure that nevertheless visited the grid goal remains marked as a task failure.

The learning figure reports both all observed arithmetic EPL and the successful subset that visited the grid goal. Means first aggregate mazes within each participant; ribbons are ±1 participant-level SEM across 18 participants. The successful subset conditions on outcome and can be selected; the all-observed curve mixes complete and incomplete routes. Neither alone removes that limitation. No significance test or biological interpretation is inferred from the ribbons.

The per-trial distribution figures pool the 18 participants × 25 mazes at each trial position (450 records per trial). Each of trials 1–10 has its own PNG, using identical axes and integer-centered, **one-transition-wide bins**, so EPL=0 is isolated rather than combined with adjacent values. Stacked colors separate successful trials with a grid-goal visit, failure-labeled trials with a grid-goal visit, and trajectories that never reach the grid goal. Histogram percentages always use all 450 records in that trial as the denominator. Negative observed values remain visible in full-range plots. The near-zero overview displays EPL 0–10 without renormalizing or deleting the other records; its annotations still summarize the full distribution.

The concentration plot and summary CSV report both all observed records and the successful/grid-goal subset, with explicit group-specific denominators. “Near zero” means **0 ≤ EPL ≤ 2**, excluding negative incomplete-route arithmetic. These are descriptive pooled distributions; repeated observations are not treated as independent statistical samples. To regenerate only these 13 figures and their summary tables, run `python phase_02_epl/src/trial_distributions.py`. The full Phase 02 runner also generates them.

## Outputs

- `results/human_epl.csv`: all 4,500 trials, required EPL fields, node counts, starts, success, censoring flags, and first-goal sensitivity endpoints.
- `results/human_epl_by_trial.csv`: both plotted learning curves with participant-level mean/SD/SEM/count.
- `results/astar_validation.csv`: every traversable state-to-goal pair in all 25 mazes, with Python, literal MATLAB-style translation, and independent BFS distances.
- `results/validation.json`: validation status, checks, and observed summaries.
- `figures/epl_distribution.png`: observed EPL distribution, with other/censored trials distinguished.
- `figures/epl_by_trial.png`: mean EPL across trials 1–10.
- `figures/epl_distribution_trial_01.png` through `epl_distribution_trial_10.png`: ten separate distributions with common axes, zero-reference lines, and all-record/conditional summary annotations.
- [Full-range trial overview](figures/epl_distribution_by_trial.png): all ten distributions on a common scale.
- [Near-zero trial overview](figures/epl_distribution_near_zero_by_trial.png): EPL 0–10 detail; shaded band marks EPL 0–2.
- [Concentration summary](figures/epl_concentration_by_trial.png): mean EPL, exact-zero proportion, and EPL 0–2 proportion across trials.
- `results/epl_distribution_by_trial_summary.csv`: 20 rows (10 trials × 2 groups), with mean/median/90th percentile, zero and near-zero counts/percentages, right-tail percentages, failure/censoring counts, and path-length means.
- `results/epl_distribution_by_trial_bins.csv`: exact category counts and percentages for every integer-valued bin and trial.

## Validation

**PASS** for the stated numerical checks.

All **2,124 traversable state-to-goal pairs** across the 25 layouts match both a direct array-based translation of `ASTARPATH.m` and independent breadth-first search. Every trial has a finite optimal route; all 4,500 trials are retained. EPL arithmetic is exact and full paths that reached the goal have nonnegative EPL.

**Scope:** MATLAB/Octave is unavailable in this environment. The original MATLAB executable was not run, and the report explicitly records `matlab_runtime_executed: false`. The validation combines an independent algorithm with inspected source logic; it is not a claim of direct MATLAB runtime comparison.

Two original edge-case defects are fixed and tested in the public Python A* interface: source no-route handling accidentally returns one node (`size([inf],1)`), and source start-equals-goal reconstruction would index zero. Python returns infinite distance for no route and zero edges/one node for start at goal. Both conditions are explicit, avoiding silent incorrect lengths. The MB likelihood port separately reproduces any original behavior required by its target.

Mean all-observed EPL is **4.4753** transitions; mean EPL among successful trials visiting the grid goal is **3.2436**. There are **244 censored routes** and **21 negative observed EPL values**; these describe incomplete routes and are retained with flags. This phase does not assert replication of a stored original EPL table: the release does not supply one for these trials.

The trial-specific distributions show **an overall reduction in the right tail, not monotonic concentration at exactly zero**. From trial 1 to trial 10, all-record mean EPL declines from **8.81 to 2.83**, EPL=0 rises from **38.9% to 47.1%**, EPL 0–2 rises from **51.8% to 71.8%**, and EPL>10 falls from **32.7% to 5.6%**. The median is 2 in both trials. Exact-zero mass peaks at trial 4 and falls at trial 7, so a claim of improvement at every consecutive trial would be false.

The successful/grid-goal subset also shows reduced mean EPL (**5.59 to 2.26**) and a higher EPL 0–2 fraction (**61.8% to 73.7%**), while its exact-zero fraction changes only from **46.4% to 48.5%**. Incomplete routes decrease from 69 to 11 per trial position, so composition also changes. Starts differ across trials: mean actual optimal length rises from 9.84 to 16.40, while mean recorded length is 18.65 versus 19.23. Thus the descriptive EPL shift alone does not isolate a causal learning effect from start geometry and outcome selection.

## Next step

Phase 03: reproduce SR, then MB, then MF total and participant/trial likelihoods from original parameters before fitting or adding memory decay.
