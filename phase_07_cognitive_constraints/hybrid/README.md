# Phase 7 — Local Hybrid

[Shared methods and commands](../README.md) · [Pure SR](../pure_sr/README.md) · [All-memory forgetting](../all_memory_forgetting/README.md)

This is the refitted Hybrid without five full-layout features. Its [checkpoint](results/map_information_model.json) retains 11 feature weights fitted on healthy-human mazes 1–15, with temperature calibrated on 16–20: `T(t)=.65+.15 exp(−t/.5)`, zero-based within each maze. Participant α/γ/β, coefficients, and temperature remain fixed under constraints.

The policy still knows position and goal and uses an informative SR prior, Manhattan progress, heading, visits, and successful routes. δ and k constrain SR only; ε mixes the complete policy with legal random actions. Removing layout features is a modeling assumption, not a validated TBI manipulation.

## Results

Evaluation mazes 21–25; 100 seed cohorts, each pooling the same 18 participants. Excess includes timeout penalties as defined in the shared methods.

| Condition | Success | Penalized excess (moves) | Revisits |
| --- | ---: | ---: | ---: |
| Baseline | 79.10% | 13.525 | 27.36% |
| Prior reversion, δ=.5 | 79.55% | 13.374 | 28.15% |
| Horizon, k=4 | 77.35% | 14.127 | 29.96% |
| Lapses, ε=.35 | 38.15% | 26.607 | 44.57% |

At these strengths, δ changes success by +0.45 percentage points (paired 95% Monte Carlo interval −0.08 to +0.98), whereas k=4 lowers it by 1.75 points (1.10–2.41). Lapses also increase immediate reversals from 1.41% to 12.09%. These conditions are not severity matched. The separate all-memory experiment tests which retained histories contribute under SR forgetting.

The supplementary joint experiment gives 40.29% success with δ=.5, k=4, and ε=.35 together, compared with 38.15% for lapses alone. More constraints need not worsen every outcome.

## Recovery and information diagnostic

Individual family identification is correct in 77.50% of prior-reversion, 86.25% of horizon, and 100% of lapse histories, pooling two strengths per non-null family. Exact strength recovery within the known family is only 24.44%/18.33% for δ=.05/.5, versus 99.72%/100% for ε=.35/.65. Unconstrained recognition is 48.06%, with 41.11% false positives and 10.83% ambiguity. These known-parameter simulations do not establish clinical identification; all-memory recovery was not run.

| Unconstrained information condition | Success | Human-action accuracy |
| --- | ---: | ---: |
| Full-map Hybrid | 99.43% | 84.02% |
| Layout features removed, coefficients frozen | 57.43% | 81.91% |
| Layout features removed and refitted: local Hybrid | 79.10% | 82.66% |

Frozen removal measures dependence on the original features; it is not a refitted competitor. Human-action scores condition on observed histories, whereas autonomous success follows generated histories. Full-map performance uses extra information and does not establish a better cognitive account. Human success within the same 45-move cap is 97.78%.

## Outputs and reproduction

Start with [dose response](figures/dose_response.png), [lapse effects](figures/lapse_effects.png), and [recovery](figures/recovery.png). [Behavior profiles](figures/behavior_profiles.png), [joint effects](figures/exploration_effects.png), four `exploration_routes_*.png` pages, and the [map diagnostic](figures/map_information.png) are supplementary. Intervals use seed cohorts; the reused evaluation mazes make all extensions exploratory.

[Single-constraint table](results/summary.csv) · [Paired effects](results/paired_effects.csv) · [Recovery](results/recovery_summary.json) · [Joint table](results/exploration_summary.csv) · [Protocol](results/protocol.json)

Run from `CCM_Project/`:

```bash
python phase_07_cognitive_constraints/run.py --model hybrid --stage figures
# Recompute simulations/recovery using the saved policy:
python phase_07_cognitive_constraints/run.py --model hybrid
python phase_07_cognitive_constraints/explore.py --model hybrid
# Independent diagnostic, or redraw its saved results:
python phase_07_cognitive_constraints/map_information.py --figures-only
```
