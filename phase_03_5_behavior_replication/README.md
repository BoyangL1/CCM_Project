# Phase 3.5 — Original behavioral simulator

Reproduce the original **human-history-conditioned SR simulator**, separately from Phase 03 likelihood scoring. This is a supplementary protocol check, not the paper's autonomous navigation experiment.

## Run

From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_all.py --phase 3.5
# Redraw the three saved summaries without simulation:
python phase_03_5_behavior_replication/src/plot_results.py
```

The full run generates 450,000 trials: 18 published participant parameter pairs × 100 seeds × 25 mazes × 10 trials. Source and implementation hashes are recorded in `results/protocol.json`; [source_audit.md](source_audit.md) explains the original MATLAB conventions.

## Protocol

The agent uses epsilon-greedy choices (ε=.10 to .01 over trials), exact-value random ties, TD eligibility traces with λ=.5, design starts, and a 45-move cap. Simulated SR state carries across trials within a maze. A separate state replays complete human paths; at the next maze, its accumulated prior-maze state replaces the simulated state. Current or future human experience is not supplied before it occurs. The source's post-goal replay is retained.

This protocol therefore conditions later mazes on human history; it is not autonomous learning across all mazes. Trial position changes start location and epsilon as well as accumulated experience.

## Saved result

| Measure | Released simulations | Python |
|---|---:|---:|
| Goal reaching | 75.6578% | 75.4629% |
| Trial 1 goal reaching | 62.4289% | 62.5156% |
| Trial 10 goal reaching | 92.7956% | 92.4156% |
| Observed EPL, all trials | 13.42362 | 13.65204 |
| EPL among successes | 7.44927 | 7.69524 |

The predefined aggregate-agreement checks pass. These engineering tolerances are not statistical equivalence tests: mean success and EPL intervals do not overlap, original RNG seeds are unknown, and exact original trajectories were not reproduced. Full-matrix replay and legality checks pass independently. Phase 04's failed parameter recovery remains failed.

## Retained outputs

- `learning_curves.csv`, `participant_comparison.csv`, `maze_comparison.csv`: aggregate comparisons.
- `seed_cohort_learning_curves.csv`: independent cohort summaries for Monte Carlo uncertainty.
- `simulation_trials.csv` and `simulated_trajectories.npz`: complete replayable evidence, required by Phase 05's zero-decay audit.
- `protocol.json`, `validation.json`, `artifact_audit.json`: provenance and checks.
- `figures/`: PNG success, EPL, and participant comparisons.

EPL is observed moves minus shortest-path moves. Timeout EPL is censored arithmetic; success-only EPL conditions on outcome. Bands are 95% Student-t Monte Carlo intervals across 100 full seed cohorts, conditional on the 18 parameter sets and fixed mazes. They are not participant-population intervals. Phase 05 extends this protocol with decay; Phase 07 uses a different baseline.
