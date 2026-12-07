# Phase 7 — Pure SR

[Shared methods](../README.md) · [Local Hybrid](../hybrid/README.md) · [Model comparison](../figures/model_comparison.png)

Pure SR uses learned successor values to choose among current legal moves: `p(a|s) ∝ exp(β v(next(s,a)))`. It reuses Phase 6 participant α/γ/β and the informative open-maze prior. There are no Hybrid coefficients, calibrated temperature, Manhattan-progress, heading, visit, or successful-route features. Full-layout distances are used only to evaluate paths.

Both models replay human mazes 1–15, then generate their own actions on 16–25; evaluation uses 21–25. The same 18 participants, starts, seeds, goal and 45-move cap are used. This is exploratory reuse of existing mazes, not new clinical data. Base parameters are never refitted to offset constraints, and normal online learning remains active.

## Single constraints

Each condition uses 100 seeds (1000–1099): 180,000 generated trials, including 90,000 evaluation trials. The 16 distinct settings yield 2.88 million generated trials. Intervals are 95% Student-t Monte Carlo intervals over seed cohorts pooling the fixed 18 participants. They do not include population or parameter-fitting uncertainty. All failures are retained.

| Condition | Success, 95% MC interval | Penalized excess | Revisit |
|---|---:|---:|---:|
| Baseline | 12.73% [12.49, 12.96] | 31.308 | 62.50% |
| δ=.5 | 24.12% [23.87, 24.37] | 29.333 | 58.19% |
| k=6 | 11.59% [11.38, 11.80] | 31.412 | 64.00% |
| k=4 | 10.07% [9.89, 10.26] | 31.695 | 64.10% |
| k=1 | 5.66% [5.53, 5.79] | 32.530 | 62.04% |
| ε=.35 | 9.19% [8.98, 9.40] | 31.985 | 62.17% |
| ε=.65 | 5.85% [5.70, 6.00] | 32.541 | 61.99% |
| ε=1 | 1.92% [1.82, 2.01] | 33.155 | 62.22% |

- **Memory:** δ=.5 improves success by 11.39 percentage points [11.06, 11.72]. Trial-end decay restores an informative pre-learning prior; it does not erase memory to a blank state. These results do not support treating δ as monotonic impairment severity.
- **Prediction:** k=4 lowers success by 2.65 points [2.36, 2.94] and increases revisits. k limits learned predictive occupancy beyond the candidate next cell, not explicit search or γ.
- **Lapses:** ε=.35 lowers success by 3.54 points [3.26, 3.82]. Revisits slightly decrease from 62.50% to 62.17%, unlike the large increase in Hybrid. ε is a probability of drawing a uniform legal action, not the probability of an error.
- **Baseline floor:** 87.27% of unconstrained SR trials already time out. Smaller absolute losses than Hybrid cannot establish lower cognitive sensitivity. This autonomous softmax/TD(0) implementation is not the original paper's human-history-conditioned simulator reproduced in Phase 3.5.

Penalized excess is `L−d*` on success and `45−d*+1` on timeout, in moves; it is an assigned loss, not estimated eventual path length. Revisits count moves into cells already visited in that trial, divided by all moves. SR and finite-horizon memory persist across trials/mazes and reset per participant, seed, and condition. δ acts after every generated trial, including failures; k and ε retain the same legal actions and fixed β.

## Similar impairment and recovery

The calibration pilot selected two horizon/lapse pairs. k=6 versus ε=.35 does not remain matched within one percentage point on evaluation (11.59% versus 9.19% success). k=1 versus ε=.65 does (5.66% versus 5.85%), with close revisits (62.04% versus 61.99%). Both remain in the profile figure. Memory improves performance, so a three-family impairment match is unavailable. Curves across trials also reflect changing starts and route lengths.

Recovery uses the same seven generating settings and 20 seeds (2000–2019) as Hybrid: 2,520 individual sequences and 140 pooled cohorts. Each has 100 trials. Candidates score the actual observed action before updating their own memory. Strength is selected on mazes 16–20 and mechanisms are compared on 21–25. The architecture and α/γ/β are known; the generating constraint label is hidden for mechanism selection. This does not test SR versus Hybrid architecture selection.

| Generating condition | Individual mechanism uniquely correct | Strength uniquely exact | Pooled mechanism uniquely correct |
|---|---:|---:|---:|
| baseline:0 | 52.50% | — | 90.00% |
| memory_decay:0.05 | 94.44% | 80.00% | 100.00% |
| memory_decay:0.5 | 94.44% | 61.67% | 100.00% |
| limited_planning:6 | 87.78% | 96.67% | 100.00% |
| limited_planning:1 | 95.00% | 93.89% | 100.00% |
| lapses:0.35 | 94.44% | 56.11% | 100.00% |
| lapses:0.65 | 92.22% | 61.94% | 100.00% |

The mechanism confusion rows merge two strengths: memory 94.44%, horizon 91.39%, lapses 93.33% correct. Baseline recognition is 52.50%, with 40.83% unique false positives and 6.67% ambiguity. Pooled non-null strength recovery is 100% for all six settings; 20/20 has Wilson interval [83.89%, 100%]. Pooling assumes one common constraint and strength across 18 known participant anchors and does not establish individual identification.

Compared with Hybrid, individual δ strength is easier to recover, while ε strength is harder. Equal trial counts do not equal matched action counts or impairment. These conditional, grid-based synthetic checks do not identify clinical TBI mechanisms; simultaneous-constraint recovery was not run.

## Joint constraints and routes

The eight fixed joint settings are listed in the [shared comparison table](../README.md#main-findings). With δ=.5, k=4, ε=.35 together, success is 17.58% and revisits 60.76%. Memory plus horizon reaches 25.96% success, so more constraints do not uniformly worsen behavior.

The joint study uses the same 100 seeds. Its baseline and single-constraint paths match the main study exactly. Repeating a seed after intervening simulations gives identical paths; shared initialization is unchanged. Under δ+k, all positive finite-horizon layers decay toward their own priors, while the fixed goal-reward layer stays unchanged.

The four route pages show 12 fixed tasks and 60 paths: P9/P17/P10 in rows, baseline/δ=.5/k=4/ε=.35/all three in columns, seed 1000. Selection uses participant α ranks and median route distance without simulated outcomes; tasks match Hybrid exactly. Gray cells are walls, S marks the start, a star the goal, and thicker edges repeated traversal. Timeouts are shown.

## Figures

All nine figures are 350 dpi PNGs; tables and audit JSON remain in `results/`.

| Figure | Question |
|---|---|
| [Dose response](figures/dose_response.png) | How do success, penalized excess and revisits change with δ/k/ε? Panels use independent y scales. |
| [Lapse effects](figures/lapse_effects.png) | How does ε affect success, revisits and immediate reversals? |
| [Behavior profiles](figures/behavior_profiles.png) | Do the two calibration-selected horizon/lapse pairs differ across trials or route lengths? |
| [Recovery](figures/recovery.png) | A/B: individual/pooled mechanism confusion. C/D: strength recovery within the supplied true family; solid points require a unique exact value, hollow squares include tied optima. |
| [Joint effects](figures/exploration_effects.png) | How do the eight joint settings change success, penalized excess and revisits? |
| [Short, early routes](figures/exploration_routes_short_early.png) | Maze 22 / trial 3; shortest route 11 moves. |
| [Short, late routes](figures/exploration_routes_short_late.png) | Maze 21 / trial 6; shortest route 11 moves. |
| [Medium, late routes](figures/exploration_routes_medium_late.png) | Maze 21 / trial 8; shortest route 14 moves. |
| [Long, late routes](figures/exploration_routes_long_late.png) | Maze 21 / trial 9; shortest route 17 moves. |

Performance intervals use 100 seed cohorts. Individual recovery intervals use 20 seed-cohort fractions; pooled intervals use Wilson bounds. Exact NLL ties use tolerance 1e−8 and remain ambiguous; near ties within 2 NLL units are descriptive only. Route illustrations are not population estimates.

## Reproduce

From `CCM_Project/`:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/run.py --model pure_sr
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_07_cognitive_constraints/explore.py --model pure_sr
python phase_07_cognitive_constraints/compare.py
# Redraw without rerunning simulations
python phase_07_cognitive_constraints/run.py --model pure_sr --stage figures
python phase_07_cognitive_constraints/explore.py --model pure_sr --figures-only
```

The baseline matches the independent Phase 6 SR simulator exactly, and its saved success/EPL agree with Phase 6. [Main results](results/summary.csv) · [Joint results](results/exploration_summary.csv) · [Recovery results](results/recovery_summary.json) · [Protocol](results/protocol.json) · [Numerical audit](results/validation.json).
