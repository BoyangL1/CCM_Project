# Phase 05 — Decay in the original behavioral simulator

This supplementary experiment extends Phase 3.5's **epsilon-greedy/TD(λ=.5), human-history-conditioned SR simulator**. It is separate from the paper's Phase 07 softmax/TD(0) constraints.

**Saved status: numerical PASS, original-behavior agreement PASS, exploratory study PARTIAL.** Phase 04 parameter recovery remains FAIL; these results do not establish a clinical impairment mechanism.

## Run

From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_all.py --phase 5
# Inspect saved results without simulation or file changes:
python phase_05_memory_decay/src/report.py
# Redraw PNGs from saved summaries:
python phase_05_memory_decay/src/plot_results.py
# Independently verify persisted trajectories and summaries:
python phase_05_memory_decay/src/audit_outputs.py
```

The full experiment uses the declared protocol in `config/memory_decay_protocol.json`. It requires the saved Phase 3.5 trajectories for its exact zero-decay comparison.

## What decays

Each participant retains the published α and γ. After every trial, including failures:

```text
Simulated state:      M     ← (1 − δ) M     + δ M0
Human-replayed state: old_M ← (1 − δ) old_M + δ M0
Next maze starts:     M     ← copy(old_M)
```

`M` learns from the agent's own paths within a maze. Separate `old_M` learns from complete human paths and initializes only the next maze; current-maze human updates do not overwrite ongoing simulation. Both states decay once after their respective trials. **M0 is an informative prior**, so returning toward it need not hurt performance. This historical protocol also retains the original simulator's goal treatment and post-goal human replay.

The design uses 18 parameter pairs × five δ values × 100 seed cohorts × 250 trials = **2,250,000 trials**, with legal actions, design starts, and a 45-move cap. Seeds are paired across δ, although different path lengths can shift later random draws. Parameters are not refitted.

## Saved results

| δ | Mean observed EPL (moves) | EPL slope (moves/trial) | Goal reaching |
|---|---:|---:|---:|
| 0 | 13.6520 | −1.44411 | 75.46% |
| .10 | 10.3145 | −.91740 | 86.10% |
| .25 | 10.4381 | −.54299 | 86.25% |
| .50 | 11.8087 | −.32928 | 82.92% |
| .75 | 13.7688 | −.05452 | 77.47% |

All **450,000 δ=0 trajectories** match the seeded Phase 3.5 output exactly. Slopes move toward zero over this grid, but success and EPL are nonmonotonic. Returning to a useful prior and retaining fixed human replay prevent interpreting δ as a monotonic clinical severity scale.

EPL is observed moves minus shortest-path moves; failed paths remain censored arithmetic. OLS slopes summarize ten trial-position means per seed cohort. Starts and epsilon also change across trials: even the arithmetic always-45-moves reference has slope −.663515. A negative EPL slope alone does not demonstrate learning. Bands are 95% Student-t Monte Carlo intervals across 100 cohorts, conditional on fixed participants, histories, and mazes.

## Retained files

- `results/memory_decay_simulation.csv.gz`: complete trial table; compression is lossless and verified by `config/result_archives.json`.
- `results/simulated_trajectories.npz`: complete paths, needed for independent legality and zero-decay checks.
- `seed_cohort_learning_curves.csv`, `epl_by_trial_and_decay.csv`, `learning_slopes.csv`, `learning_slope_summary.csv`: cohort data, plotted summaries, paired contrasts, and intervals.
- `cap_only_reference.csv`: the start-schedule arithmetic reference.
- `protocol.json`, `validation.json`, `gate_status.json`, `artifact_audit.json`: archived provenance and validation. Cleanup does not rewrite their historical scientific findings.
- `figures/`: four PNGs for EPL, slope, trial success, and overall success.

The audit reads the compressed table directly when the CSV is absent. Rerunning the experiment produces an uncompressed table; the project packaging script can restore the compact archive. Reports print to the terminal and do not overwrite this README.
