# Phase 3.5 — Original behavior simulation replication

## Purpose

Separate original **behavior generation** from Phase 3's **likelihood evaluation**. This phase holds the 18 published human alpha/gamma estimates fixed and reproduces the human configuration of `original_code/Modelling/SR/SR_TD.m` at delta=0. Its result is **PASS** against the predeclared engineering agreement criteria. The memory-decay extension is evaluated separately in [Phase 5](../phase_05_memory_decay/README.md).

## Inputs and method

All original input files are unchanged and checked against `data/raw/manifest.json`. The saved reference contains 18 participant blocks of 100 simulations, supported by the original human analysis code; the released simulator defaults to 10 samples and activates rat inputs. This port explicitly selects the human branch and 100 replicates to match the saved human artifact. It generates 450,000 trials: 18 participants × 100 seeds × 25 mazes × 10 trials.

The policy is epsilon-greedy, with epsilon 0.10, 0.09, ..., 0.01 within each maze. Exploration samples legal actions uniformly, including maximizing actions; exploitation samples uniformly among **exactly equal** maxima. The SR update uses accumulating eligibility traces with lambda=0.5. Initialization is the full inverse `(I - gamma*T)^-1`, with fixed reward at zero-based goal33 (MATLAB34). All trials use the original design starts and stop at the goal or after45 transitions.

There are two separate representations. Simulated `M` carries across the ten trials within one maze. After each trial, the complete original human trajectory updates a separate `old_M`, including human transitions after goal arrival. At the next maze, simulated `M` is reset to this human-replayed `old_M`; previous simulated mazes do not carry over. Eligibility traces reset each trial. Preparing deterministic human snapshots in advance is equivalent to this ordering and does not expose current or future maze experience to the simulated agent.

Thus this is a **human-history-conditioned behavioral simulation**, not autonomous learning from an empty map. Trial progression also changes epsilon and start location. This comparison does not by itself isolate the contribution of learning from these factors.

See [source audit](source_audit.md), [declared configuration](../config/behavior_replication_protocol.json) and [exact run protocol/hashes](results/protocol.json). The fixed-reward goal-column optimization is closed under the full matrix update; an independent full-matrix replay checks all450 participant/maze snapshots and all76,875 human transitions, including post-goal transitions.

## Results

| Measure | Original saved simulation | Python replication |
|---|---:|---:|
| Overall success | 75.6578% | 75.4629% |
| Trial1 success | 62.4289% | 62.5156% |
| Trial10 success | 92.7956% | 92.4156% |
| Observed EPL, all trials | 13.42362 | 13.65204 |
| EPL, successful trials only | 7.44927 | 7.69524 |

- [Success vs trial](figures/success_by_trial.png), [PDF](figures/success_by_trial.pdf).
- [EPL vs trial](figures/epl_by_trial.png), [PDF](figures/epl_by_trial.pdf).
- [Success by participant](figures/participant_success.png), [PDF](figures/participant_success.pdf).
- [Trial comparison](results/learning_curves.csv), [participant comparison](results/participant_comparison.csv), [maze comparison](results/maze_comparison.csv).
- [All simulated trial measurements](results/simulation_trials.csv), [replayable padded trajectories](results/simulated_trajectories.npz), [validation](results/validation.json).

EPL is observed transition count minus shortest-route transition count from the design start. Failed trials are censored at45 steps: their arithmetic EPL is not a completed route's extra cost. Success-only EPL is descriptive and conditions on a changing subset. The cap-only reference is arithmetic, not an additional simulated agent. Error bands are95% t Monte Carlo intervals over100 independent full cohorts, conditional on the fixed18 participants and maze design; they are not population confidence intervals. Archived RNG seeds are unavailable, so matching replicate indices across archives and Python does not imply paired random streams.

## Validation

| Predeclared metric | Absolute gap | Tolerance | Result |
|---|---:|---:|---|
| overall_success_absolute_gap | 0.001949 | 0.020 | PASS |
| maximum_trial_success_absolute_gap | 0.004311 | 0.030 | PASS |
| mean_observed_epl_absolute_gap_edges | 0.228420 | 1.000 | PASS |
| maximum_participant_success_absolute_gap | 0.016480 | 0.050 | PASS |

These are pragmatic distribution-agreement tolerances chosen before the Python run, not formal statistical equivalence tests. The archive and Python use different random streams. Numerical inverse differences near machine precision can change exact greedy tie sets; MATLAB was not executed and exact saved trajectory reproduction is not claimed. Agreement is assessed at overall, trial and participant levels; detailed maze comparisons are also saved. Full-matrix replay maximum error: 0.

Residual differences remain: the Python mean observed EPL differs by 0.22842 transitions. The overall success intervals overlap: **False**; the mean EPL intervals overlap: **False**. Passing the engineering tolerances does not establish identical distributions or explain these residuals as ordinary Monte Carlo noise. Initialization/tie sensitivity and unknown archival runtime settings are possible contributors, not established causes.

All450,000 archived paths and450,000 Python paths are checked for valid states, legal transitions, design starts, goal stopping and the45-step cap. Archive goal-derived success matches the saved `SR_succ` labels. Original-source hashes, fixed parameters, deterministic seeds and kernel hashes are recorded. Independent kernel tests in `tests/test_sr_behavior.py` also check full-matrix simulated paths, exact ties, eligibility ordering, no future-human leakage and seed replay.

## Reproduce and next step

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ccm-matplotlib python scripts/run_all.py --phase 3.5
```

Likelihood replication, behavior replication and parameter recovery remain separate validations. Phase 4's existing softmax-generator recovery status is **FAIL**; it is not changed or reinterpreted by this result. [Phase 5](../phase_05_memory_decay/README.md) extends this original behavior protocol with post-trial decay toward the pretrained representation, applied to both simulated `M` and human-replayed `old_M`. Its delta=0 simulations must reproduce this phase's seeded trajectories exactly. Phase 5 records its own extension rules, validation status and decay results; those results are not part of this baseline replication.
