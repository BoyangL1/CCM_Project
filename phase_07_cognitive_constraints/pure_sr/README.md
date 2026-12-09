# Phase 7 — Pure SR

[Shared methods and commands](../README.md) · [Local Hybrid](../hybrid/README.md) · [Paired comparison](../figures/model_comparison.png)

Pure SR chooses legal moves with `P(a|s) ∝ exp[βv(next(s,a))]`. It reuses Phase 6 participant α/γ/β and the informative open-maze prior, without Hybrid spatial, heading, visit, or successful-route features. Parameters stay fixed and learning continues under constraints. Complete-map distances are used only for evaluation.

Human mazes 1–15 initialize memory; the agent generates actions on 16–25, with evaluation on 21–25. The same 18 participants, starts, seeds, and 45-move cap are used as for local Hybrid. Previously inspected mazes make this exploratory evaluation.

## Results

Each condition has 90,000 evaluation trials across 100 seed cohorts. All timeouts remain included; excess is the assigned loss defined in the shared methods.

| Condition | Success | Penalized excess (moves) | Revisits |
| --- | ---: | ---: | ---: |
| Baseline | 12.73% | 31.308 | 62.50% |
| Prior reversion, δ=.5 | 24.12% | 29.333 | 58.19% |
| Horizon, k=4 | 10.07% | 31.695 | 64.10% |
| Lapses, ε=.35 | 9.19% | 31.985 | 62.17% |

Prior reversion improves success by 11.39 percentage points (paired 95% Monte Carlo interval 11.06–11.72), because it restores useful initial predictions. It is not forgetting toward a blank state. k=4 and ε=.35 reduce success, but the low baseline limits further absolute loss. This softmax/TD(0) result does not describe the original simulator reproduced in Phase 3.5.

Lapses do not increase Pure SR revisits as they do in local Hybrid. Behavioral signatures therefore depend on the starting policy. Calibration-selected k=1 and ε=.65 remain approximately matched on evaluation (5.66%/5.85% success), while k=6 and ε=.35 do not (11.59%/9.19%). Both selected pairs are retained; no three-family impairment match was available.

## Recovery and supplementary analyses

Individual family identification is correct in 94.44% of prior-reversion, 91.39% of horizon, and 93.33% of lapse histories, pooling two strengths per non-null family. Baseline recognition is 52.50%, with 40.83% false positives and 6.67% ambiguity. Pooled strength recovery is 100% for the six non-null settings, conditional on known parameters and a common strength across all 18 participants; it is not individual accuracy.

The joint experiment reaches 17.58% success with δ=.5, k=4, and ε=.35 together. The joint study's baseline and single-constraint controls reproduce the archived single-constraint paths. Combined constraints and the new identity-target forgetting rules were not included in recovery.

## Outputs and reproduction

Start with [dose response](figures/dose_response.png), [lapse effects](figures/lapse_effects.png), and [recovery](figures/recovery.png). [Behavior profiles](figures/behavior_profiles.png), [joint effects](figures/exploration_effects.png), and four `exploration_routes_*.png` pages are supplementary. Route examples use the same fixed task selection as Hybrid and show failures as well as successes.

[Main table](results/summary.csv) · [Paired effects](results/paired_effects.csv) · [Recovery](results/recovery_summary.json) · [Joint table](results/exploration_summary.csv) · [Protocol](results/protocol.json)

Run from `CCM_Project/`:

```bash
python phase_07_cognitive_constraints/run.py --model pure_sr --stage figures
# Recompute simulations/recovery using fixed Phase 6 parameters:
python phase_07_cognitive_constraints/run.py --model pure_sr
python phase_07_cognitive_constraints/explore.py --model pure_sr
python phase_07_cognitive_constraints/compare.py
```
