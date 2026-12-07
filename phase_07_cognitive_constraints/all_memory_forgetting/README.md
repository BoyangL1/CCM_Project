# Phase 7 — All-memory forgetting

[Phase 7](../README.md) · [Original Hybrid](../hybrid/README.md) · [Dose response](figures/dose_response.png)

Does forgetting the Hybrid's successful routes and maze visit history add to the effect of SR forgetting? This separate experiment retains the fixed **no-layout Hybrid** and compares three trial-end memory rules. Original Hybrid, Pure SR, and Phase 6 results remain unchanged. Only PNG figures are exported.

## Findings

Evaluation uses mazes 21–25 and 100 paired seeds. The intervals below are 95% Monte Carlo intervals across seed cohorts, each pooling the same 18 participants.

| Condition | δ per trial | Success, 95% MC interval | Revisit | Penalized excess |
|---|---:|---:|---:|---:|
| Baseline | 0 | 79.10% [78.69, 79.51] | 27.36% | 13.525 |
| Prior reversion | 0.5 | 79.55% [79.20, 79.91] | 28.15% | 13.374 |
| SR forgetting | 0.5 | 75.84% [75.42, 76.25] | 28.23% | 15.090 |
| All-memory forgetting | 0.5 | 66.21% [65.82, 66.60] | 30.78% | 18.821 |
| Prior reversion | 1 | 79.60% [79.25, 79.96] | 28.22% | 13.331 |
| SR forgetting | 1 | 75.87% [75.50, 76.24] | 28.01% | 15.238 |
| All-memory forgetting | 1 | 52.14% [51.86, 52.42] | 32.96% | 22.800 |

At δ=.5, SR forgetting lowers success by **3.26 percentage points [2.62, 3.91]** from baseline. Adding successful-route and maze-visit forgetting lowers it by a further **9.62 points [9.10, 10.15]**. All-memory forgetting increases revisits from 27.36% to 30.78% and penalized excess from 13.525 to 18.821 moves. Immediate reversals remain near 1.4–1.5%.

At δ=1, all-memory success is 52.14%, versus 75.87% for SR-only forgetting; the paired scope difference is −23.73 points [−24.17, −23.30]. At δ=.01/.05 the additional scope effects are small and their success intervals include zero. See [paired baseline effects](results/paired_effects.csv) and [all-memory minus SR-only effects](results/scope_effects.csv).

These results support a role for the two extra cross-trial memories **within this fixed Hybrid**. They do not isolate which of those memories is responsible, prove that all forgetting is harmful, or establish a TBI mechanism. The three rules are not matched for behavioral impairment. No new recovery or clinical-data fitting was performed.

## Memory rules

Let `v=M[:,goal]`, `H` be raw maze-level visit counts, `E` raw successful directed-edge counts, and `V` the current trial's visit counts.

1. **Prior reversion — original comparison:**

   \[
   M\leftarrow(1-\delta)M+\delta M_0.
   \]

   `M0` is the original goal-directed open-maze SR before human learning. It contains useful predictive information. `H` and `E` retain their original accumulation rules.

2. **SR forgetting — new control:**

   \[
   M\leftarrow(1-\delta)M+\delta I.
   \]

   `I` retains present-state occupancy without future-route predictions. For the stored goal column, non-goal values multiply by `1−δ` and `v(goal)=1` stays fixed. This removes predictive values, including their prior contribution, while retaining the known immediate goal reward. It is not a change in γ or a new planning algorithm. The goal is terminal and its value is not learned through outgoing transitions, so multiplying the goal value toward zero would confound forgetting with erasing the reward itself.

3. **All-memory forgetting — new main condition:** use the same SR rule and, after accumulating the current trial,

   \[
   H\leftarrow(1-\delta)(H+V),\qquad
   E\leftarrow(1-\delta)(E+E_{\mathrm{successful\ trial}}).
   \]

   A failed trial adds no successful edges but still decays existing `E`. Forgetting acts on raw counts before calculating `log1p(H)` (`log_maze_visits`) and `log1p(E)` (`successful_edge`), not on the logged feature values.

All rules apply after every generated trial, including success, timeout, and an empty trial starting at the goal. The first generated trial has no preceding intervention. Online TD updates and memory accumulation continue normally. δ=0 exactly restores the original baseline. δ=1 removes the designated cross-trial predictions/counts after each trial, while within-trial learning continues.

“All-memory” means **these three cross-trial stores**. Within-trial visits, heading, known position and goal, Manhattan progress, and the fixed policy remain available. Step-by-step forgetting of within-trial visits is not included.

SR carries across trials and mazes. `H` and `E` carry across trials within a maze and reset at the next maze. Within-trial visits and heading reset per trial. All simulation state is private to each participant, seed, and condition.

The fitted maze-visit coefficient is positive (+0.47655), favoring familiar cells; successful-edge memory also has a positive weight (+1.42452). Within-trial visits have a separate negative coefficient (−0.57647) that stays intact. Their behavioral effects therefore should not be described as a generic memory penalty. SR's contribution changes with trial, and shrinking SR also changes choice-score amplitude; identity-directed forgetting is an operational definition, not a validated memory-capacity scale.

## Design and measures

- **Frozen model:** Phase 6 participant α/γ/β and the saved [local Hybrid checkpoint](../hybrid/results/map_information_model.json). No refitting or temperature changes. No full-layout policy features; complete-map shortest paths are used only for evaluation.
- **Split:** human histories from mazes 1–15 warm SR. The agent generates actions on 16–25; calibration uses 16–20 and evaluation 21–25. These participants/mazes were used before; this is exploratory evaluation.
- **Other constraints:** infinite horizon and ε=0. The only changes are the specified memory targets and scopes.
- **Doses:** δ={0,.01,.05,.2,.5,1}, fixed from existing Phase 7 experiments. A calibration-only pilot with seeds 200–209 confirmed a useful range; no levels or seeds were retuned. Profiles/routes use δ=.5, selected before simulation.
- **Main simulation:** seeds 1000–1099, the same 18 participants, 10 trials per maze, recorded starts, goal cell 33, and maximum 45 moves. Each condition has 180,000 generated and 90,000 evaluation trials. There are 16 distinct conditions after merging the three identical null settings.
- **Pairing:** same `seed+p*100003` and one draw per move. Different trial lengths can shift later random streams. Baseline and scope effects use paired seed differences.
- **Success:** goal reached within 45 moves, including move 45. Every timeout remains in the analysis.
- **Penalized excess:** `L−d*` on success, `45−d*+1` on timeout. This is an assigned capped loss, not an estimate of eventual failed-route length.
- **Revisits:** moves into cells already visited in the same trial divided by all moves. **Reversals:** immediate A→B→A moves divided by all moves.
- **Uncertainty:** 95% Student-t intervals across 100 seed cohorts pooling the fixed participants; not individual steps. Intervals exclude population and parameter-fitting uncertainty. Trial curves also reflect changing starts and shortest-route lengths.

## Figures

All six figures are 350 dpi PNGs. Tables and audit metadata are in `results/`.

| Figure | Question and caption |
|---|---|
| [Dose response](figures/dose_response.png) | How do the three memory rules change success, penalized excess, revisits and reversals? The x-axis is actual δ on a linear scale; bands are 95% seed-cohort intervals. Gray dashed: prior reversion; blue: SR forgetting; purple: all-memory forgetting. |
| [Behavior profiles](figures/behavior_profiles.png) | At δ=.5, how do success and revisits vary across trials and route-length strata? The same rules and baseline are shown; route strata use calibration cutoffs of 12 and 15 moves. This is not an isolated learning estimate. |
| [Short, early routes](figures/routes_short_early.png) | Maze 22 / trial 3; shortest route 11 moves. |
| [Short, late routes](figures/routes_short_late.png) | Maze 21 / trial 6; shortest route 11 moves. |
| [Medium, late routes](figures/routes_medium_late.png) | Maze 21 / trial 8; shortest route 14 moves. |
| [Long, late routes](figures/routes_long_late.png) | Maze 21 / trial 9; shortest route 17 moves. |

Route pages use the existing outcome-independent task selection: P9/P17/P10 in rows, seed 1000, and four columns (baseline, prior reversion, SR forgetting, all-memory forgetting). Nonzero δ=.5. There are 12 tasks and 48 paths. Gray cells are walls; S is start and a star is goal; thick edges show repeated traversal. Timeouts are retained. Examples illustrate fixed tasks, not population effects or selected extreme cases.

## Reproduce and validate

From `CCM_Project/`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/all_memory_forgetting/run.py
# Calibration-only pilot
python phase_07_cognitive_constraints/all_memory_forgetting/run.py --stage pilot
# Redraw from saved tables and fixed examples
python phase_07_cognitive_constraints/all_memory_forgetting/run.py --stage figures
```

The new runner reuses `common.py` for simulation and measures and `explore.py` for fixed task selection. `common.simulate_constraints` adds optional `sr_forgetting`, `history_decay`, and `route_decay` arguments; original defaults are unchanged. No second simulation engine or duplicated fitting pipeline was introduced.

All six old prior-reversion conditions reproduce archived paths and metric intervals exactly. All three δ=0 conditions reproduce the baseline. Each condition repeats its first seed exactly after intervening simulation; shared arrays remain unchanged. Independent full-matrix/count oracles verify raw-count ordering, successful/failed/empty trials, maze resets, unchanged within-trial visits, and local information access. All 179 project tests passed, including seven new forgetting checks. Numerical records are in [validation.json](results/validation.json); the full study setup is in [protocol.json](results/protocol.json).
