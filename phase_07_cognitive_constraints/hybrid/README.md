# Phase 7 — No-layout Hybrid

[Shared methods](../README.md). This directory contains the **refitted no-layout Hybrid**, its constraint sweeps, recovery, joint experiments, and route figures. [Pure SR](../pure_sr/README.md) is evaluated separately using the same tasks, anchors, seeds, and constraints. This directory contains ten final PNGs; `map_information.png` remains a separate historical comparison of Hybrid information assumptions.

## Model and interpretation

The primary [checkpoint](results/map_information_model.json) fits 11 retained coefficients to healthy-human mazes 1–15 and calibrates temperature on 16–20: `T(t)=.65+.15*exp(-t/.5)`, with zero-based trial t. It removes geodesic progress, its trial/step interactions, next-cell degree, and dead-end features (indices 1,9,10,11,14). The policy receives only the current legal-action row, with no full-layout distance input.

Phase 6 participant α/γ/β, the saved coefficients, and temperature remain fixed across every constraint setting. No new fitting was done for this rerun. Known position/goal coordinates, the informative open-maze SR prior, heading, visits, and successful-route memories remain. δ/k constrain SR only; ε mixes random legal actions into the complete policy.

Reduced layout information is a **TBI-motivated hypothesis**, not a fit to TBI data. The checkpoint was fitted to healthy behavior. Its 82.66% conditional human-action accuracy does not establish an adequate healthy autonomous baseline: success is 79.10%, versus observed human 97.78%.

Agents replay human mazes 1–15, then generate their own actions through 16–25; evaluation uses 21–25. The same 18 people and previously inspected mazes make this exploratory. Main sweeps use 100 seeds (1000–1099), paired across conditions, and 16 distinct settings: 2.88 million generated trials, including 1.44 million evaluation trials. Phase 6 is unchanged.

## Single constraints

Intervals are 95% Monte Carlo intervals over 100 fixed-participant seed cohorts. Excess is failure-penalized excess path length; all timeouts remain included.

| Condition | Success, 95% MC interval | Excess | Revisit |
|---|---:|---:|---:|
| Baseline | 79.10% [78.69, 79.51] | 13.525 | 27.36% |
| δ=.5 | 79.55% [79.20, 79.91] | 13.374 | 28.15% |
| k=6 | 78.62% [78.27, 78.97] | 13.636 | 28.79% |
| k=4 | 77.35% [76.91, 77.78] | 14.127 | 29.96% |
| k=1 | 77.05% [76.70, 77.40] | 14.536 | 27.99% |
| ε=.35 | 38.15% [37.73, 38.57] | 26.607 | 44.57% |
| ε=.65 | 12.17% [11.95, 12.39] | 31.545 | 53.06% |
| ε=1 | 1.92% [1.82, 2.01] | 33.155 | 62.22% |

δ=.5 changes success by +0.45 percentage points [−0.08,+0.98]; it is not a reliable impairment scale. k=4 lowers success by 1.75 points [1.10,2.41]. Lapses have much larger effects: ε=.35 also raises immediate reversals from 1.41% to 12.09%. Pilot severity matching failed; these mechanisms are not equally impairing.

## Recovery

The [figure](figures/recovery.png) asks whether a known synthetic constraint can be recovered from its generated paths. Candidate mechanism selection does not receive the generating label; it does know the fixed participant parameters and policy. This checks the recovery method, not whether patients have a particular impairment.

- **A/B identify the mechanism:** rows are true families, columns recovered families; diagonal entries are correct. A fits each participant separately. B combines all 18 participants' likelihoods, with distinct fixed α/γ/β but a shared constraint family and strength. Pooling is not individual accuracy.
- **C/D recover strength within the known correct family:** C is individual, D pooled. Higher is better. Solid circles require the uniquely correct value; hollow squares count the true value anywhere in the optimal set, including unique successes and ties.
- **Ambiguity differs from error:** in A/B, retaining exact ties and all valid tie resolutions can leave more than one possible winning family (NLL tolerance 1e−8). Descriptive near ties (ΔNLL≤2) are reported separately. Off-diagonal unique choices are errors.

Seven generating conditions use seeds 2000–2019: 2,520 individual and 140 pooled 100-trial sequences. Strength selection uses mazes 16–20; mechanism comparison uses 21–25, with base parameters fixed.

| Generating condition | Individual mechanism uniquely correct | Strength uniquely exact | Pooled mechanism uniquely correct |
|---|---:|---:|---:|
| baseline:0 | 48.06% | — | 70.00% |
| memory_decay:0.05 | 71.39% | 24.44% | 100.00% |
| memory_decay:0.5 | 83.61% | 18.33% | 100.00% |
| limited_planning:6 | 78.06% | 72.50% | 100.00% |
| limited_planning:1 | 94.44% | 92.22% | 100.00% |
| lapses:0.35 | 100.00% | 99.72% | 100.00% |
| lapses:0.65 | 100.00% | 100.00% | 100.00% |

Panel A combines the two strengths per family: correct mechanism recovery is 77.50% for memory, 86.25% for horizon, and 100% for lapses. Nevertheless, baseline recognition is only 48.06%: 41.11% are unique false positives and 10.83% exact ambiguities. Strong lapse recovery therefore does not establish reliable detection of whether any constraint exists.

δ strength remains weak; pooling gives 75%/60% exact recovery for δ=.05/.5. [Full recovery results](results/recovery_summary.json) retain ties and intervals; pooled 20/20 has Wilson interval [83.89%,100%]. These fixed-parameter, discrete-grid checks do not validate TBI mechanisms. Simultaneous-constraint recovery was not run.

## Combined constraints

All eight combinations share the frozen primary checkpoint and 100 seeds. Joint δ+k decays finite SR layers toward their pretraining priors; h=0 stays fixed.

| Condition | Success, 95% MC interval | Excess | Revisit |
|---|---:|---:|---:|
| Baseline | 79.10% [78.69, 79.51] | 13.525 | 27.36% |
| δ=.5 | 79.55% [79.20, 79.91] | 13.374 | 28.15% |
| k=4 | 77.35% [76.91, 77.78] | 14.127 | 29.96% |
| ε=.35 | 38.15% [37.73, 38.57] | 26.607 | 44.57% |
| δ=.5 + k=4 | 78.00% [77.65, 78.34] | 13.585 | 31.16% |
| δ=.5 + ε=.35 | 38.30% [37.91, 38.68] | 26.575 | 44.70% |
| k=4 + ε=.35 | 37.63% [37.26, 38.00] | 26.699 | 45.28% |
| All three | 40.29% [39.90, 40.68] | 26.183 | 45.22% |

All three improve success by 2.14 points [1.57,2.72] relative to ε alone, while increasing revisits by 0.66 points. More constraints do not necessarily mean worse performance. All eight rerun path hashes match the saved refitted arm of the map-information experiment.

## Historical map-information comparison

The original human task used fog to hide nonadjacent modules while retaining a distal cue ([de Cothi et al., 2022](https://doi.org/10.1016/j.cub.2022.06.090)). The separate diagnostic compares three policies:

| Unconstrained policy | Success | Revisit | Human-action accuracy |
|---|---:|---:|---:|
| Original full map | 99.43% | 5.78% | 84.02% |
| Layout removed, coefficients frozen | 57.43% | 30.67% | 81.91% |
| Layout removed, refitted — current primary | 79.10% | 27.36% | 82.66% |

Frozen removal diagnoses the existing policy's dependence on five features; it is not a refitted competitor. [Diagnostic results](results/map_information_summary.csv) and [choice scores](results/map_information_choices.csv) remain separate from the new primary sweeps.

## Figures and files

- [Dose response](figures/dose_response.png): primary δ/k/ε effects. Panels have independent y scales; compare numbers, not visual distances.
- [Lapse effects](figures/lapse_effects.png): primary success, revisits, and reversals across six ε levels.
- [Behavior profiles](figures/behavior_profiles.png): trial and route-length patterns; severity is unmatched.
- [Recovery](figures/recovery.png): A/B mechanism confusion; C/D strength recovery within the true family. Left panels are individual, right panels pool 18 participants; ties are retained.
- [Combined effects](figures/exploration_effects.png): eight primary settings and 95% MC intervals.
- [Map information](figures/map_information.png): separate full/frozen/refitted historical comparison.

Route pages show P9/P17/P10 in rows and baseline/δ/k/ε/all three in columns (A–O), using seed 1000: 12 cases, 60 paths. Thick edges indicate repeated traversal; failures remain visible.

| Route PNG | Maze / trial | Optimal steps |
|---|---|---:|
| [Short, early](figures/exploration_routes_short_early.png) | 22 / 3 | 11 |
| [Short, late](figures/exploration_routes_short_late.png) | 21 / 6 | 11 |
| [Medium, late](figures/exploration_routes_medium_late.png) | 21 / 8 | 14 |
| [Long, late](figures/exploration_routes_long_late.png) | 21 / 9 | 17 |

Examples were selected by α rank and median distance without simulated outcomes. Conditions share tasks and seed. No long/early task exists; geometry and starting-position differences prevent a pure learning interpretation.

[Main summary](results/summary.csv) · [Joint summary](results/exploration_summary.csv) · [Paired contrasts](results/exploration_contrasts.csv) · [Protocol](results/protocol.json)

Run from `CCM_Project/`:

```bash
# Reuse the saved no-layout checkpoint; no refitting.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/run.py --model hybrid
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/explore.py --model hybrid
# Refresh routes only, or redraw saved joint results.
python phase_07_cognitive_constraints/explore.py --model hybrid --examples-only
python phase_07_cognitive_constraints/explore.py --model hybrid --figures-only
# Separate map diagnostic; reuse its saved checkpoint when present.
python phase_07_cognitive_constraints/map_information.py
python phase_07_cognitive_constraints/map_information.py --figures-only
```

The primary commands default to both models; `--model hybrid` selects this model only. Existing Hybrid numerical results are retained when adding Pure SR.
