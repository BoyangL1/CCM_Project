# Phase 7 — Cognitive constraints in navigation

Test memory decay, limited prediction, and random lapses in **Pure SR** and the **refitted no-layout Hybrid**. The two folders retain separate single-constraint sweeps, recovery, joint studies, and route figures. Both use the same Phase 6 participant α/γ/β, tasks, constraint levels, seeds, and step cap. Each policy stays fixed across constraints; online learning continues. Phase 6 is unchanged.

Removing layout information is a **TBI-motivated modeling hypothesis**. The Hybrid was fitted to healthy-human behavior, not clinical TBI navigation or questionnaires. Neither the information restriction nor the constraint settings are validated clinical severity measures.

[Pure SR results and figures](pure_sr/README.md) · [Hybrid results and figures](hybrid/README.md)

## Main findings

Success rates on mazes 21–25, using 100 paired seeds:

| Condition | δ | k | ε | Pure SR success | Local Hybrid success |
|---|---:|---:|---:|---:|---:|
| Baseline | 0 | ∞ | 0 | 12.73% | 79.10% |
| Memory | .5 | ∞ | 0 | 24.12% | 79.55% |
| Horizon | 0 | 4 | 0 | 10.07% | 77.35% |
| Lapse | 0 | ∞ | .35 | 9.19% | 38.15% |
| Memory + horizon | .5 | 4 | 0 | 25.96% | 78.00% |
| Memory + lapse | .5 | ∞ | .35 | 15.23% | 38.30% |
| Horizon + lapse | 0 | 4 | .35 | 8.47% | 37.63% |
| All three | .5 | 4 | .35 | 17.58% | 40.29% |

**Pure SR:** δ=.5 increases success by 11.39 percentage points [11.06, 11.72], while k=4 lowers it by 2.65 points [2.36, 2.94] and ε=.35 lowers it by 3.54 points [3.26, 3.82]. Decay restores an informative prior; it is not a monotonic impairment manipulation. The baseline already times out on 87.27% of evaluation trials, limiting the possible absolute decline.

**Behavioral signatures depend on the base policy.** Pure SR revisits are 62.50% at baseline, 58.19% with δ=.5, 64.10% with k=4, and 62.17% with ε=.35. Lapses therefore do not produce the large increase in revisits seen in Hybrid. Neither successful recovery nor different curves establish universal clinical signatures. [Paired model comparison](figures/model_comparison.png) · [Comparison table](results/model_comparison.csv).

**Primary Hybrid:** k=4 lowers success by 1.75 percentage points [1.10, 2.41], while δ=.5 changes it by +0.45 points [−0.08, +0.98]. ε=.35 has a larger effect: success falls to 38.15%, revisits rise from 27.36% to 44.57%, and immediate reversals rise from 1.41% to 12.09%. No severity match was found across mechanisms.

With all three constraints, success is 40.29% and revisits 45.22%. Adding memory + horizon to ε improves success by 2.14 points [1.57, 2.72], while increasing revisits by 0.66 points. More constraints do not necessarily worsen every measure. Intervals are paired 95% Monte Carlo intervals.

## Model and information

Pure SR chooses among current legal moves with `p(a|s) ∝ exp(β v(next(s,a)))`, where `v=M[:,goal]` or its finite-horizon counterpart. It uses no Hybrid coefficients, calibrated temperature, Manhattan-progress feature, visit penalties, or successful-route features. It retains the same informative open-maze prior and normal SR learning. Complete-map distances are available only to the evaluator.

The Hybrid policy adds known-goal Manhattan progress, heading, visits, and successful routes. δ and k affect only its SR features; ε affects the final policy. Non-SR information and memories can compensate for restricted SR predictions. The SR coefficient is `0.395814 − 0.451226*t/9`, scaled by β/temperature, with `t=0…9`; it becomes slightly negative late in the maze. Mechanism effects must be measured rather than assumed monotonic.

This is a comparison of two implemented policies, not an isolated test of the SR representation. Both lack full-layout distance inputs, but Hybrid has additional features, memories, fitted coefficients, and a calibrated temperature. Equal constraint values need not yield equal impairment. Pure SR's autonomous softmax protocol also differs from the original paper's human-history-conditioned ε-greedy/TD(λ) simulator reproduced in Phase 3.5.

Participant parameters come from Phase 6 [model.json](../phase_06_behavior/results/model.json), checked against [sr_parameters.csv](../phase_06_behavior/results/sr_parameters.csv). Primary Hybrid coefficients and temperature come from [map_information_model.json](hybrid/results/map_information_model.json): 11 coefficients fitted on healthy-human mazes 1–15, then temperature calibrated on 16–20. The schedule is `T(t)=.65+.15*exp(-t/.5)`. This rerun reused that checkpoint without fitting again. `local_features.py` enforces the policy boundary; shared code reuses `ccm` and Phase 6 `policy_step`.

## Separate all-memory forgetting study

The [separate all-memory forgetting study](all_memory_forgetting/README.md) extends this phase without replacing its original memory-decay definition. It compares the existing return to `M0`, SR forgetting toward `I`, and the same SR forgetting plus trial-end decay of raw successful-edge and maze-visit counts. Within-trial visits remain intact. At δ=.5, success is 79.55%, 75.84%, and 66.21%, respectively; all-memory versus SR-only loses 9.62 percentage points [9.10,10.15]. It uses the same frozen local Hybrid, 100 paired seeds and evaluation block. Its six PNGs and tables are isolated in `all_memory_forgetting/`. No recovery of these new forgetting rules was run. Reproduce with `python phase_07_cognitive_constraints/all_memory_forgetting/run.py`.

## Historical map-information comparison

The original human experiment used fog to hide nonadjacent modules while retaining a distal directional cue. Participants learned the goal in an open maze before navigating changing layouts. Full-layout shortest distances were not supplied. The original full-map Hybrid therefore made an additional information assumption. [Original paper](https://doi.org/10.1016/j.cub.2022.06.090)

The saved diagnostic removes geodesic progress, its trial/step interactions, next-cell degree, and dead-end status (indices 1,9,10,11,14). The local policy receives only the current legal-action row. It still assumes exact position, known goal coordinates, an informative open-maze SR prior, and its own visit/route memories.

| Policy | Autonomous success | Revisit moves | Human next-action accuracy | Human NLL |
|---|---:|---:|---:|---:|
| Original full map | 99.43% | 5.78% | 84.02% | .4020 |
| Remove layout, freeze coefficients | 57.43% | 30.67% | 81.91% | .4749 |
| Remove layout, refit — current primary | 79.10% | 27.36% | 82.66% | .4619 |

Frozen removal tests the original policy's dependence on layout features; it is not a refitted competitor. The refitted arm is now the primary model. Choice scores use identical observed human histories (13,849 actions), whereas autonomous simulations generate their own histories (90,000 evaluation trials per setting). The historical diagnostic stays separate from the new primary sweeps.

Refitting recovers part of the navigation loss. However, the refitted model's 79.10% success remains below the observed human 97.78% in the same capped evaluation block ([reference](../phase_06_behavior/heatmap_comparison/results/metrics.csv)). More plausible information access does not by itself establish a better behavioral or clinical model.

[Map-information figure](hybrid/figures/map_information.png) · [Diagnostic summary](hybrid/results/map_information_summary.csv) · [Human-choice scores](hybrid/results/map_information_choices.csv) · [Protocol](hybrid/results/map_information_protocol.json). All eight new primary joint-study path hashes reproduce this diagnostic's refitted arm. The new primary recovery study is reported below.

## Constraint definitions

**Memory decay (δ).** After every generated trial, including timeouts:

\[
M\leftarrow(1-\delta)M+\delta M_0.
\]

The fixed-goal implementation stores `v=M[:,goal]`. The prior `M₀=(I−γP₀)⁻¹` is computed before human learning from `train_T.mat`. It encodes goal-directed transitions in an open maze; it is not blank memory. Each simulation has private state. The first generated trial has no preceding decay; δ=0 restores baseline.

**Limited prediction (k).** SR has no explicit search. We truncate predicted occupancy using finite-horizon values:

\[
v_h^0=\sum_{j=0}^{h}\gamma^jP_0^je_g,\qquad
v_h(s)\leftarrow v_h(s)+\alpha[\gamma v_{h-1}(s')-v_h(s)].
\]

Updates use the previous values of all layers; `v₀=e_goal` stays fixed. All layers receive the same training history. The policy reads `v_k` at candidate next cells: k counts future transitions beyond that cell, reaching at most k+1 moves from the current position. γ and β do not change. The same simulator retains the original infinite-horizon TD control (`k=-1` on disk); k=1024 convergence was checked on fixed histories.

With δ and k together, every positive-horizon layer decays toward its own pre-learning prior, as does the infinite-horizon value. This constrains the representation actually used for decisions.

**Lapses (ε).**

\[
p_\varepsilon(a|s)=(1-\varepsilon)p_{model}(a|s)+\varepsilon U(a|s).
\]

U is uniform over the same legal moves. Walls and invalid actions have zero probability. ε is the random-action mixture probability, not the error rate. Temperature is unchanged; learning continues after random actions. ε=0 restores baseline; ε=1 gives a uniform legal random walk.

Single-constraint levels are δ={0,.01,.05,.2,.5,1}, k={∞,16,8,6,4,1}, and ε={0,.05,.15,.35,.65,1}. The joint study uses all eight combinations in the results table.

## Simulation and uncertainty

- **Data:** 18 participants, 25 mazes, 10 trials per maze. Mazes 1–15 supply human training histories; 16–20 are used for calibration; 21–25 for evaluation. Later blocks use generated actions only. These people and mazes were previously examined, so evaluation is exploratory, not a new confirmatory holdout.
- **Trials:** recorded starts, goal cell 33, maximum 45 moves. Arrival on move 45 counts as success; all timeouts are retained.
- **State:** SR and finite-horizon values persist across trials and mazes, resetting for each participant/seed/condition. Hybrid visit history and successful-route memory reset per maze; heading and within-trial visits reset per trial. These additional memories do not decay.
- **Seeds:** pilot 200–209, main 1000–1099. Conditions share `seed+p*100003`, with one random draw per executed move. Different path lengths can shift later trial streams. Joint levels were fixed from existing single-constraint runs, without retuning on evaluation outcomes.
- **Size:** each condition has 180,000 generated trials, including 90,000 evaluation trials. There are 16 distinct single-constraint conditions and 8 joint-study conditions; repeated controls are not independent evidence.
- **Intervals:** 95% Student-t Monte Carlo intervals over 100 seed cohorts, each pooling the same 18 participants. Contrasts use paired seed differences. Intervals exclude population and fitted-parameter uncertainty.

Severity matching uses calibration-only targets relative to each model's baseline success and is stored separately in `matching.json`. Hybrid has no qualifying match: δ/k settings were much less impaired than lapse settings. The cross-model comparison uses fixed common conditions, not severity-matched conditions. Equal parameter settings are not equal impairment.

For Pure SR, the pilot selected k=6 versus ε=.35 and k=1 versus ε=.65. The first pair does not retain the ≤1 percentage point success gap on evaluation (11.59% versus 9.19%). The stronger pair does (5.66% versus 5.85%), with similarly close aggregate revisit rates (62.04% versus 61.99%). Both pairs are retained; neither was chosen using evaluation outcomes. There is no three-family impairment match because decay improves navigation.

## Measures

Let L be observed moves and d* the shortest route length.

| Measure | Definition |
|---|---|
| Success | Goal reached within 45 moves |
| Capped excess | L−d*, including truncated failures |
| Failure-penalized excess | L−d* on success; 45−d*+1 on timeout |
| Revisits | Moves into previously visited trial cells / all moves; start counts as visited |
| Reversals | Immediate A→B→A moves / all moves |
| Route length | Short ≤12, medium 13–15, long >15 moves; calibration-based cutoffs |

Failure-penalized excess is an assigned loss, not estimated eventual path length. Report it with success rate. Full-map shortest paths are used only for evaluation, not as primary-policy inputs. Trial curves also reflect changing starts and route lengths. [Paired effects](hybrid/results/paired_effects.csv) report changes from the unconstrained Hybrid baseline.

## Recovery

The recovery figures ([Pure SR](pure_sr/figures/recovery.png), [Hybrid](hybrid/figures/recovery.png)) test a controlled question: **after generating synthetic paths with a known constraint, can candidate models recover what generated them?** The mechanism-selection routine does not receive the generating constraint label; the base architecture, participant α/γ/β, and policy remain known and fixed. Recovery runs separately within each architecture; it does not select SR versus Hybrid. This is not inference on TBI patients.

The same seven settings—baseline, δ=.05/.5, k=6/1, ε=.35/.65—use 20 seeds (2000–2019), 18 participants, and 100 trials per sequence: 2,520 individual sequences and 140 pooled cohorts per model. Candidate strengths are selected on mazes 16–20; mechanism likelihoods are compared on 21–25.

- **A: individual mechanism recovery.** Rows are true generating families; columns are recovered families. The diagonal is correct recovery; off-diagonal cells are errors. Non-null rows combine two strengths (720 sequences per family); baseline has 360. “Ambiguous” means retaining exact ties and all valid tie resolutions leaves more than one possible winning family.
- **B: pooled mechanism recovery.** The same analysis combines all 18 participants' likelihoods, retaining their distinct fixed parameters while assuming a shared constraint family and strength. Each non-null row has 40 cohorts, baseline 20. Pooling supplies more information; it is not individual accuracy.
- **C/D: individual/pooled strength recovery.** Here the correct family is supplied. The x-axis is the generating value; higher recovery is better. Solid circles require a uniquely correct value. Hollow squares mean the true value belongs to the optimal set, allowing ties and including unique successes.

Null settings are merged. Exact ties use total-NLL tolerance 1e−8. Descriptive near ties (ΔNLL≤2) are separate from the figure's exact-ambiguity column and are not confidence intervals. Individual intervals use 20 seed-cohort fractions; pooled intervals use Wilson bounds.

The rerun Hybrid uniquely recovers δ=.05/.5 mechanisms in 71.39%/83.61% of individual sequences, but their strengths only in 24.44%/18.33%. Strength recovery is 72.50%/92.22% for k=6/1 and 99.72%/100% for ε=.35/.65. Pooling 18 people raises δ strength recovery to 75%/60%; it does not establish individual identifiability.

Hybrid baseline recognition is 48.06%, with 41.11% unique false positives and 10.83% exact ambiguity. Thus strong lapse recovery does not establish reliable detection of whether any constraint exists. These fixed-parameter synthetic checks do not validate clinical mechanisms; simultaneous-constraint recovery was not run. See [Hybrid recovery results](hybrid/results/recovery_summary.json) and [Pure SR recovery results](pure_sr/results/recovery_summary.json).

Pure SR individual mechanism recovery is 94.44% for memory, 91.39% for horizon, and 93.33% for lapses (each merges the two generating strengths). Baseline recognition is 52.50%, with 40.83% false positives and 6.67% ambiguity. Individual exact strength recovery is 80.00%/61.67% for δ=.05/.5, 96.67%/93.89% for k=6/1, and 56.11%/61.94% for ε=.35/.65. Pooled strength recovery is 100% at all six non-null settings, conditional on the known architecture and anchors. Twenty successful cohorts still have a Wilson lower bound of 83.89%; this does not establish individual identifiability or clinical validity.

## Figures

All final figures are 350 dpi PNGs: nine in `pure_sr/figures/`, ten in `hybrid/figures/`, one shared comparison in `figures/`, and six in the separate `all_memory_forgetting/figures/` experiment. Labels and captions are in English. Result tables and JSON metadata stay outside figure directories.

| Figure | Question and display |
|---|---|
| `figures/model_comparison.png` | At the same strengths, how do the policies differ? A/B show absolute success/revisits; C/D show each model's paired change from its own baseline, in percentage points. Hollow circles are Pure SR; filled squares are Local Hybrid. The 95% t intervals use 100 matched seed cohorts. The table also retains the between-model difference in changes. Severity is not matched. |
| `dose_response.png` | How does constraint strength affect success, penalized excess, and revisits? Each panel has an independent y axis; compare numeric values rather than visual slopes. |
| `lapse_effects.png` | How do success, revisits, and immediate reversals change with ε? All six tested levels use their actual numeric spacing. |
| `hybrid/figures/map_information.png` | Separate historical full-map/frozen/refitted comparison; its refitted arm is the current primary. |
| `behavior_profiles.png` | How does behavior vary with trial and route length? Conditions are not necessarily severity matched. |
| `recovery.png` | Can the generating mechanism and strength be recovered? Individual/pooled confusion and strength recovery. |
| `exploration_effects.png` | How do eight joint settings affect success, penalized excess, and revisits? |
| `exploration_routes_*.png` | What paths occur in fixed task examples? Four figures, each with 3 participants × 5 conditions. |

Performance intervals use the seed cohorts above; some are narrower than markers. Profile trial bins contain 9,000 evaluation paths. Recovery intervals use the units described above. The [lapse plot](hybrid/figures/lapse_effects.png) shows increases in revisits and immediate reversals under this model; these are not established universal signatures of lapses.

Route rows are P9, P17, P10; columns are baseline, δ=.5, k=4, ε=.35, and all three. S marks the start, a star the goal, and gray cells the walls. Thicker edges indicate repeated traversal. Each panel shows moves and outcome.

| Fixed task | Maze / trial | d* | Figure |
|---|---|---:|---|
| Short, early | 22 / 3 | 11 | [PNG](hybrid/figures/exploration_routes_short_early.png) |
| Short, late | 21 / 6 | 11 | [PNG](hybrid/figures/exploration_routes_short_late.png) |
| Medium, late | 21 / 8 | 14 | [PNG](hybrid/figures/exploration_routes_medium_late.png) |
| Long, late | 21 / 9 | 17 | [PNG](hybrid/figures/exploration_routes_long_late.png) |

Selection uses no simulated outcomes: sort participants by α, breaking ties by ID, and take zero-based ranks `floor((18−1)*q)` for q=.25/.5/.75. Within each task stratum, choose the distance nearest its median, breaking ties by maze then trial. Early means trials 1–5; late means 6–10. There are no long/early tasks in this schedule. All examples use seed 1000 and the same tasks across conditions. These 60 paths illustrate behavior; they are not population estimates or isolated learning effects.

## Reproduction and checks

Run from `CCM_Project/`:

```bash
# Both models: single-constraint experiments and recovery; reuse saved parameters
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/run.py --model both
# Eight joint settings per model
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/explore.py --model both
# Cross-model comparison from saved paired cohorts
python phase_07_cognitive_constraints/compare.py
# Separate historical map diagnostic; reuse its saved checkpoint when present
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/map_information.py
# Refresh fixed-seed routes; preserve aggregate tables
python phase_07_cognitive_constraints/explore.py --examples-only
# Redraw saved PNGs
python phase_07_cognitive_constraints/explore.py --figures-only
python phase_07_cognitive_constraints/run.py --stage figures
python phase_07_cognitive_constraints/map_information.py --figures-only
```

`run.py` and `explore.py` default to both models. Use `--model pure_sr` or `--model hybrid` to run one. `run.py --stage pilot` runs calibration-only simulations. Pure SR reuses the Phase 6 anchors; Hybrid reuses the saved no-layout checkpoint. `map_information.py` fits that checkpoint only if missing and otherwise reuses it for the separate diagnostic. Shared simulation and measures live in `common.py`; `local_features.py` enforces local Hybrid inputs, and `map_fit.py` reuses Phase 6 fitting/calibration. Results are staged and checked before publication.

Numerical checks cover constraint oracles, horizon convergence, legal actions, stopping, seeds, state isolation, and recovery scoring. Pure SR baseline trajectories exactly match the independent Phase 6 SR simulator. Local-input tests verify Hybrid independence from remote geometry/distances and equivalence to zeroing the excluded features. The Hybrid baseline and all eight joint settings reproduce the saved refitted diagnostic paths. Each original model has 60 fixed-task example paths; the separate all-memory study adds 48 paths. All 179 regression tests passed, including seven new forgetting checks. All final PNGs were opened and checked; the existing ten Hybrid PNGs redraw byte for byte. Phase 6 and all retained Hybrid/Pure SR numerical artifacts are unchanged. See [validation.json](validation.json) and each experiment's result audits.

Storage keeps final summaries, paired seed statistics, recovery session outcomes, fixed route examples, checkpoints, and audit records. The main `pilot.csv` is retained to document severity selection. Unused candidate-fit profiles, fixed-setting pilot tables, and participant-level map-diagnostic score tables are not saved. All final PNGs can be redrawn from the retained files without rerunning simulations.
