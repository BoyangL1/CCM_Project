# Phase 7 — Cognitive constraints

Test how memory decay, limited prediction, and random lapses change navigation in [Pure SR](pure_sr/README.md) and [local Hybrid](hybrid/README.md). The separate [all-memory study](all_memory_forgetting/README.md) tests forgetting SR predictions and the Hybrid's route and visit histories. Participant parameters and policy coefficients remain fixed; online learning continues.

These are exploratory simulations using healthy-human fits. No TBI data are fitted, and constraint strengths are not clinical severity scores.

## Main results

Success on evaluation mazes 21–25, averaged over 100 paired seed cohorts:

| Condition | Pure SR | Local Hybrid |
| --- | ---: | ---: |
| Unconstrained | 12.73% | 79.10% |
| Prior reversion, δ=.5 | 24.12% | 79.55% |
| Prediction horizon, k=4 | 10.07% | 77.35% |
| Lapses, ε=.35 | 9.19% | 38.15% |

Prior reversion restores useful initial predictions and can improve navigation. In local Hybrid, forgetting toward identity instead gives 75.84% success at δ=.5; additionally forgetting route and visit histories gives 66.21%. This supports a contribution from retained histories under SR impairment, not adaptive strategy switching or an identified TBI mechanism.

Lapse effects also depend on the policy: at ε=.35, revisits rise from 27.36% to 44.57% in local Hybrid, but change from 62.50% to 62.17% in Pure SR. The policies have different baseline performance and information; equal constraint values do not mean equal impairment. Pure SR's low success is specific to this softmax/TD(0) protocol, not the original simulator reproduced in Phase 3.5.

## Models, split, and information

- **Fixed inputs:** participant α/γ/β from [Phase 6](../phase_06_behavior/results/sr_parameters.csv). Local Hybrid uses the saved [checkpoint](hybrid/results/map_information_model.json), with 11 retained feature weights fitted on mazes 1–15 and temperature calibrated on 16–20.
- **Simulation:** replay human histories on mazes 1–15, then generate actions and continue learning on 16–25. Calibration uses 16–20; evaluation uses 21–25. No evaluation actions are supplied to autonomous agents. The same participants and previously inspected mazes make this exploratory evaluation, not a new confirmatory holdout.
- **Pure SR:** legal-action softmax of the candidate next-cell SR value, using fitted β. No Hybrid heading, visit, route, or Manhattan features.
- **Local Hybrid:** SR plus known position/goal, Manhattan progress, heading, within-trial visits, maze visits, and successful edges. Full-layout distance, degree, and dead-end features are removed. An informative open-maze SR prior remains in both models.
- **Full-map benchmark:** the separate `map_information.py` diagnostic compares original, frozen feature removal, and refitted local policies. The original Hybrid has extra layout information; it is not an information-matched competitor.

The local feature builder accepts only the current cell's legal-action row. Complete-map shortest paths are available to the evaluator; they do not enter the local policy. Removed features computed during fitting have exact zero coefficients, with equivalence to the strict local builder checked in tests.

## Constraints

| Mechanism | Operation | Meaning |
| --- | --- | --- |
| Prior reversion, δ | After each trial, `M ← (1−δ)M + δM0` | `M0` is the initial goal-directed open-maze prior, before human learning; it is informative. |
| Finite prediction, k | Learn `v_h(s) ← v_h(s) + α[γv_(h−1)(s′)−v_h(s)]` from old lower-layer values | Initialize each layer with `Σ_(j=0)^h γ^j P0^j e_goal`; fix `v_0=e_goal`. k counts transitions beyond the candidate next cell. This is prediction truncation, not tree search or reduced γ. |
| Lapses, ε | `(1−ε)P(a|s) + ε/number_of_legal_moves` | Uniform random choice over the same legal actions, with β/temperature unchanged. ε is not an observed error rate. |

Levels are δ={0,.01,.05,.2,.5,1}, k={∞,16,8,6,4,1}, and ε={0,.05,.15,.35,.65,1}. Infinity is stored as `-1`. Unconstrained settings reproduce their baselines. The [all-memory study](all_memory_forgetting/README.md) defines identity-target forgetting separately; the original decay results are retained as a comparison.

SR and finite-horizon values persist across trials and mazes. Hybrid maze visits and successful edges reset per maze; heading and within-trial visits reset per trial. Each participant/seed/condition has private state. Decay follows every generated trial, including failures; all online updates remain active. Combined δ+k conditions decay each positive horizon layer toward its own initial prior.

## Design and outcomes

Main seeds are 1000–1099; calibration pilots use 200–209. Every condition uses the same 18 participants, recorded starts, goal, 10 trials per maze, and 45-move cap: 180,000 generated trials, including 90,000 evaluation trials. Seeds are paired, but unequal path lengths can shift subsequent random draws. Route-length groups use calibration-derived cutoffs: ≤12, 13–15, and >15 shortest-path moves.

| Outcome | Definition |
| --- | --- |
| Success | Goal reached by move 45; timeouts retained |
| Penalized excess | `L−d*` on success; `46−d*` on timeout |
| Revisit rate | Moves entering a previously visited trial cell / all moves |
| Reversal rate | Immediate A→B→A moves / all moves |

`L` is observed moves and `d*` is shortest-path length. Timeout penalties are assigned losses, not eventual failed-journey lengths. Tables also retain capped excess. Rates pool moves within a seed cohort; 95% Student-t Monte Carlo intervals use 100 seed cohorts, not independent actions. Contrasts pair seeds. Intervals condition on the fixed participants, parameters, and mazes. Trial curves also reflect changing starts.

Original three-family severity matching was unsuccessful; the selected pairs and failures remain in each `matching.json`. The paper's later approximately matched all-memory/lapse comparison is a separate analysis in the sibling `CCM_paper/` project, not a three-family match here.

## Recovery

Candidates compute the probability of each recorded action from their current state, then update from that observed transition. A 31-candidate grid selects strength within a family using mazes 16–20; evaluation likelihood on 21–25 compares selected families. Exact ties remain sets and are propagated, not broken using evaluation data.

Seven generating settings (baseline and two strengths per family), 20 seeds, and 18 participants yield 2,520 individual histories per architecture. Architecture and baseline parameters are known. Pooled analyses combine all 18 participants under a shared-strength assumption; they do not establish individual accuracy.

Recovery covers prior reversion, finite prediction, and lapses. **Identity-target and all-memory forgetting, joint constraints, and clinical inference were not recovered.** Local-Hybrid lapse strength is recovered reliably at the tested strengths, but unconstrained histories have 41.11% unique false positives. See each model's recovery summary for errors, ties, and strength estimates.

## Code and retained outputs

| Script or directory | Purpose |
| --- | --- |
| `common.py` | Load fixed inputs, simulate, audit paths, summarize cohorts, and compute paired effects |
| `memory_decay.py`, `limited_planning.py`, `lapses.py` | Each constraint's mechanism and tested levels |
| `local_features.py` | Policy boundary excluding nonlocal layout features |
| `run.py`, `recovery.py` | Single-constraint sweeps and synthetic recovery |
| `explore.py`, `plot_exploration.py` | Supplementary 2×2×2 joint settings and fixed route examples |
| `map_fit.py`, `map_information.py` | Local feature refit and full/frozen/refitted diagnostic |
| `plot.py`, `compare.py` | Figures from saved tables and paired policy comparison |
| `all_memory_forgetting/` | Memory-target/scope experiment using the shared simulator |

`results/` retains cohort sufficient statistics, compact summaries, pilot/matching decisions, recovery outcomes, fitted checkpoints, and provenance checks. Full simulated trajectory dumps are not retained. Example JSON contains only fixed illustrated paths. Historical validation hashes describe the original result-generating source versions; formatting changes do not rewrite those records.

All figures are 350-dpi PNGs. Dose-response panels have independent y scales. Recovery panels A/B show individual/pooled family identification; C/D show strength recovery within the known family. Route pages use seed 1000, participants selected by α rank, and tasks nearest the median shortest distance within predefined strata; no simulated outcomes select examples. Timeouts remain visible. Details are stored with the examples and protocols.

## Run

From `CCM_Project/`, after installing the root requirements:

```bash
# Redraw saved results without simulation or refitting.
python phase_07_cognitive_constraints/run.py --stage figures
python phase_07_cognitive_constraints/explore.py --figures-only
python phase_07_cognitive_constraints/all_memory_forgetting/run.py --stage figures
python phase_07_cognitive_constraints/compare.py

# Full simulations and recovery; saved checkpoints are reused.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/run.py
python phase_07_cognitive_constraints/explore.py
python phase_07_cognitive_constraints/all_memory_forgetting/run.py

# Separate information diagnostic; fits only if its saved local checkpoint is absent.
python phase_07_cognitive_constraints/map_information.py
```

Use `--model pure_sr` or `--model hybrid` for one architecture, and `--stage pilot` for a calibration-only trial run. Full runs stage outputs in temporary directories before replacing the corresponding final results. Focused checks are in `tests/test_phase7.py` and `tests/test_all_memory_forgetting.py`; they cover baseline equivalence, information access, state isolation, deterministic replay, finite-horizon convergence, and failure accounting.
