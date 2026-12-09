# Phase 03 — Original likelihood replication

Reproduce the released SR, MB, and MF log likelihoods using the published human parameters, before fitting extensions. No human parameters are refitted here.

## Run

From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_03_replication/src/run.py
```

Inputs are the original trajectories, maze layouts, model parameter files, SR transition prior, MF initial values, and stored action likelihoods. All policies use legal actions and inverse-temperature-one softmax. Learned state persists across trials and mazes and resets between participants; scoring stops at each trial's first goal visit.

## Implementation details preserved from the source

- **SR:** initialize `M0 = (I − γT)⁻¹` and learn by TD(0). Fixed goal reward makes the goal column sufficient; tests compare it with full-matrix updates. The MATLAB softmax function omits its action output; Python uses the observed legal action when scoring.
- **MB:** assume no internal walls initially, then observe the current cell and four neighbors. Plan on those beliefs, retaining the original node-count discount and unreachable-path conventions. This is not access to the true full maze.
- **MF:** initialize `Q = γ^PreQ`, replacing NaNs with zero. The source scores successor-state maximum Q-values, including unavailable action entries; this unusual convention is retained.

## Saved result

| Model | Released log likelihood | Reproduced log likelihood | Absolute difference |
|---|---:|---:|---:|
| SR | −83,151.16447658 | −83,151.16444458 | 0.00003200 |
| MB | −83,733.60361680 | −83,733.60361680 | < 10⁻⁹ |
| MF | −85,081.54189215 | −85,081.54189214 | < 10⁻⁸ |

**PASS:** SR > MB > MF on the same 75,554 actions. Agreement is numerical, not bit-exact. The declared tolerances are 0.001 for total likelihood and 0.0001 for individual trial/action comparisons. Stored MATLAB outputs provide the independent reference; MATLAB was not rerun.

`results/{sr,mb,mf}_likelihood.csv` holds participant totals; `*_trial_likelihood.csv` holds every trial comparison; `validation.json` records the checks. [model_replication.png](figures/model_replication.png) visualizes the totals.

This replicates likelihood evaluation. Phase 3.5 separately checks the original epsilon-greedy, eligibility-trace behavioral simulator with human-history replay. Its success rates must not be conflated with the autonomous softmax/TD(0) simulations in Phases 06–07 or the paper.
