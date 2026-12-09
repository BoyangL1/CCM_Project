# Phase 7 — All-memory forgetting

[Shared methods](../README.md) · [Local Hybrid](../hybrid/README.md) · [Dose response](figures/dose_response.png)

Does forgetting successful routes and maze visits add to the effect of SR forgetting? This experiment compares three memory rules in the same fixed local Hybrid. It retains the original prior-reversion condition, changes no fitted parameters, and uses the shared simulator.

## Memory rules

Let `M` be SR, `H` maze-level visit counts, and `E` successful directed-edge counts. Apply each rule **after every generated trial**, including failures:

| Rule | Trial-end update |
| --- | --- |
| Prior reversion | `M ← (1−δ)M + δM0` |
| SR-only forgetting | `M ← (1−δ)M + δI` |
| All-memory forgetting | Same SR-only forgetting, plus `H ← (1−δ)(H + trial_visits)` and `E ← (1−δ)(E + successful_trial_edges)` |

`M0` is the informative goal-directed open-maze prior before human learning. Identity-target forgetting instead shrinks non-goal values of the stored column `M[:,goal]` toward zero, while the terminal goal value stays one. Failed trials add no successful edges but still decay existing `E`. Counts decay before the policy computes `log1p(H)` and `log1p(E)`.

“All-memory” names **these three stores only**. Within-trial visits, heading, position, goal coordinates, Manhattan progress, and online learning remain active. SR persists across trials and mazes; `H` and `E` reset at each new maze. State is private to each participant/seed/condition. δ=0 reproduces baseline; δ=1 still permits within-trial learning and other information use.

## Design and findings

Doses are δ={0,.01,.05,.2,.5,1}; prediction remains unrestricted and ε=0. Training warmup uses human mazes 1–15; generated calibration/evaluation use 16–20/21–25. Main seeds 1000–1099 are paired across conditions; each has 90,000 evaluation trials. All failures remain included. The reused mazes and healthy-human parameters make this exploratory, not clinical validation.

| Condition | δ | Success | Revisits | Penalized excess (moves) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0 | 79.10% | 27.36% | 13.525 |
| Prior reversion | .5 | 79.55% | 28.15% | 13.374 |
| SR-only forgetting | .5 | 75.84% | 28.23% | 15.090 |
| All-memory forgetting | .5 | 66.21% | 30.78% | 18.821 |
| All-memory forgetting | 1 | 52.14% | 32.96% | 22.800 |

At δ=.5, SR-only forgetting lowers success by 3.26 percentage points (paired 95% Monte Carlo interval 2.62–3.91). Adding route and visit decay lowers it by another 9.62 points (9.10–10.15). Intervals use 100 seed cohorts, conditional on fixed participants, parameters, and tasks.

The additional loss supports a contribution from cross-trial histories when SR is impaired. Both histories were decayed together; their separate contributions and a factorial compensatory interaction were not tested. Policy weights remain fixed, so the result does not show adaptive switching. These same-δ conditions are not severity matched. Recovery of these forgetting rules and clinical fitting were not performed.

The paper's later approximately matched all-memory/lapse comparison and clinical ratios are implemented separately in the sibling `CCM_paper/` project. Increasing success loss at δ=.5 must not be confused with a monotonic increase in path-cost ratios.

## Outputs and reproduction

[Summary](results/summary.csv) · [Baseline contrasts](results/paired_effects.csv) · [All-memory minus SR-only](results/scope_effects.csv) · [Protocol](results/protocol.json) · [Validation](results/validation.json)

The [dose response](figures/dose_response.png) shows success, penalized excess, revisits, and reversals. [Behavior profiles](figures/behavior_profiles.png) compare trial and shortest-path groups at δ=.5. Four `routes_*.png` pages show fixed tasks for P9/P17/P10, seed 1000, under baseline and the three rules. Examples follow the shared outcome-independent selection; they are illustrations, not population estimates. All figures are 350-dpi PNGs.

Run from `CCM_Project/`:

```bash
# Redraw saved summaries and fixed examples.
python phase_07_cognitive_constraints/all_memory_forgetting/run.py --stage figures
# Full experiment, or a calibration-only pilot.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/all_memory_forgetting/run.py
python phase_07_cognitive_constraints/all_memory_forgetting/run.py --stage pilot
```

Checks compare all null conditions and archived prior-reversion trajectories exactly, repeat seeds, and verify private state, raw-count ordering, failures, and maze resets. Focused tests are in `tests/test_all_memory_forgetting.py`. The runner stages outputs in a temporary directory and replaces only this experiment's final output folders after checks pass.
