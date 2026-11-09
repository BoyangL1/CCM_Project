# Phase 05 — Original-behavior SR memory-decay simulation

## Purpose and status

This experiment extends the **`original_behavior_sr_td`** simulator validated in [Phase 3.5](../phase_03_5_behavior_replication/README.md). Each participant's published fitted α and γ remain fixed; only between-trial decay δ varies. The current outputs replace the earlier likelihood-based Phase 05 experiment.

**Overall status: PARTIAL; numerical validation: PASS; original behavior validation: PASS; upstream parameter recovery: FAIL.** Numerical agreement with the original behavior simulator does not establish a clinical memory-impairment model. The Phase 04 recovery result is preserved.

The two main questions are whether mean EPL changes over repeated trials at each δ, and whether the OLS slope changes with δ. Success rates accompany both analyses because incomplete trajectories can distort EPL interpretation.

## Inputs and fixed parameters

- `../data/raw/Modelling/SR/human_params.mat`: published α/γ estimates fitted to the 18 real participants. These are fitted estimates, not known human ground truth or the artificial parameter-recovery grid.
- `../data/raw/Modelling/SR/train_T.mat`: the pretrained transition matrix used to initialize `M0`, retaining the source simulator's goal treatment.
- Original maze layouts, design starts and full recorded human trajectories: the same inputs and order used in Phase 3.5.
- `../phase_03_5_behavior_replication/results/validation.json` and its saved trajectories: upstream behavior validation and the δ=0 comparison target.
- `../phase_04_recovery/results/validation.json`: preserved recovery evidence.
- `../config/memory_decay_protocol.json` and `results/protocol.json`: declared extension settings and the saved execution/provenance snapshot.

## Behavior protocol and two decaying representations

Navigation follows the original **ε-greedy** policy, with ε decreasing from 0.10 to 0.01 across trials 1–10 in each maze, randomized exact-value ties, and **TD eligibility traces with λ=0.5**. The source participant parameters, allowed transitions, goal detection, design starts and 45-transition limit remain fixed.

The source behavior simulator maintains two separate representations:

1. **Simulated representation `M`:** at the start of each maze, initialize it from the human-history representation `old_M`. Within that maze, update it from the agent's simulated trajectory and carry it between the ten simulated trials.
2. **Human-history representation `old_M`:** separately update it using each full recorded human trial, including the source protocol's post-goal samples. Its accumulated state is copied into `M` only at the next maze's start. Current-maze human updates do not overwrite the running simulated representation.

The declared extension applies the same δ once to each representation after its respective trial, including failed simulated trials:

```text
After the simulated trial:       M     ← (1 − δ) M     + δ M0
After the full human replay:     old_M ← (1 − δ) old_M + δ M0
At the start of the next maze:   M     ← copy(old_M)
```

These are separate updates to separate states; neither state is decayed twice for one trial. The simulated state from the preceding maze is replaced by the updated human-history state at a maze boundary, exactly as in the source reset protocol. All representations and histories restart for a new participant/seed/δ session.

`M0` is an informed pretrained prior. Returning either representation toward this prior can help or hurt navigation; a larger δ is not guaranteed to increase EPL, lower success, or move the learning slope toward zero. The experiment also remains conditional on the same recorded human histories at every δ. It does not model impaired humans generating different replay experiences.

## Simulation and summaries

Decay levels are 0, 0.1, 0.25, 0.5, 0.75. The design contains **18 participants × 5 decay levels × 100 seed cohorts × 25 mazes × 10 trials = 2,250,000 simulated trials**. Seed cohorts match Phase 3.5 and are paired across δ; trajectories of different lengths can consume different numbers of random draws. α and γ are never refitted or tuned to obtain a preferred trend.

For each trial, `EPL = observed agent transitions − A* optimal transitions` from the actual simulated start. A trial ends when the grid goal is first reached or at 45 transitions. This cap counts transitions; it does not reconstruct elapsed time. All trials enter the primary EPL summary. For an unsuccessful trial, EPL is capped observed-length arithmetic, not a completed-route inefficiency estimate. `completed_EPL` is reported only when the goal was reached; conditioning on successful trials changes the sample.

Each seed cohort pools the 18 fixed participant parameter pairs and 25 mazes at each trial position. An ordinary-least-squares line with an intercept is fitted to its ten mean EPL values. The slope has units of **grid transitions per trial**. The plotted slope is the mean across cohorts; paired slope contrasts subtract the δ=0 slope from the same cohort. No monotonic constraint, smoothing or synthetic curve is applied.

Ribbons and error bars are **95% Student-t Monte Carlo intervals across 100 independent seed cohorts**, conditional on fitted parameters, mazes and fixed recorded human histories. They describe simulation randomness, not fitted-parameter uncertainty, uncertainty about the model or a population confidence interval. Success is the fraction of trials reaching the grid goal within the cap; success curves use the same cohort aggregation.

The cap-only arithmetic reference is `EPL = 45 − optimal_distance`, with slope **-0.663515** across changing trial starts. It is not a simulated nonlearning agent. A negative raw EPL slope by itself does not demonstrate learning; interpret it together with goal-reaching rates and this reference.

## Outputs and reproduction

- **Main figure 1:** [EPL versus trial](figures/epl_by_trial_and_decay.png), [PDF](figures/epl_by_trial_and_decay.pdf).
- **Main figure 2:** [Learning slope versus δ](figures/learning_slope_vs_decay.png), [PDF](figures/learning_slope_vs_decay.pdf). A local inset appears only when necessary to show the same estimates and intervals at a readable scale.
- **Diagnostic 1:** [Success versus trial](figures/success_by_trial_and_decay.png), [PDF](figures/success_by_trial_and_decay.pdf).
- **Diagnostic 2:** [Overall success versus δ](figures/success_rate_vs_decay.png), [PDF](figures/success_rate_vs_decay.pdf).
- `results/memory_decay_simulation.csv`: all 2,250,000 trials, fixed parameters, δ, seeds, path and optimal lengths, EPL, success/censoring flags, starts and endpoints.
- `results/simulated_trajectories.npz`: generated paths with zero-based state IDs, padding and node counts; participant, δ and seed arrays identify each simulation case.
- `results/seed_cohort_learning_curves.csv`, `results/epl_by_trial_and_decay.csv`: cohort curves and plotted aggregate curves, including success intervals.
- `results/learning_slopes.csv`, `results/learning_slope_summary.csv`: cohort slopes, paired contrasts and the aggregate table below.
- `results/cap_only_reference.csv`: the trial-start arithmetic reference.
- `results/protocol.json`, `results/validation.json`, `results/gate_status.json`: execution provenance, numerical/scientific status and prerequisite checks.

Run the experiment from the project root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ccm-matplotlib python scripts/run_all.py --phase 5
```

To regenerate only figures and this README from existing summaries, without another simulation:

```bash
MPLCONFIGDIR=/tmp/ccm-matplotlib python - <<'REGENERATE'
import json
from pathlib import Path
import pandas as pd
from phase_05_memory_decay.src.plot_results import make_figures
from phase_05_memory_decay.src.report import write_readme
results = Path('phase_05_memory_decay/results')
config = json.loads((results / 'protocol.json').read_text())
report = json.loads((results / 'validation.json').read_text())
curves = pd.read_csv(results / 'epl_by_trial_and_decay.csv')
summary = pd.read_csv(results / 'learning_slope_summary.csv')
reference = pd.read_csv(results / 'cap_only_reference.csv')
make_figures(curves, summary, reference, config)
write_readme(report, summary, config)
REGENERATE
```

## Validation and actual results

The δ=0 check compared **450,000 trajectories** against the saved original-behavior Phase 3.5 output. Every compared δ=0 trajectory matches the saved Phase 3.5 trajectory exactly. This checks the unchanged behavioral baseline across participant fits, maze boundaries, replay histories and matched seeds. Nonzero δ additionally requires the extension's numerical tests; agreement at δ=0 alone cannot verify decay.

The execution checks legal transitions, fixed fitted parameters, complete trial accounting and preservation of the upstream recovery record. Numerical validation is **PASS**; the scientific result remains **PARTIAL**, with upstream recovery **FAIL**.

Intervals in the following table are 95% Monte Carlo intervals.

| δ | Mean observed EPL [interval] | Learning slope [interval] | Paired slope change vs δ=0 [interval] | Goal-reaching rate [interval] |
|---|---|---|---|---|
| 0 | 13.6520 [13.6326, 13.6714] | -1.44411 [-1.45091, -1.43731] | +0.00000 [+0.00000, +0.00000] | 75.46% [75.38%, 75.54%] |
| 0.1 | 10.3145 [10.2953, 10.3337] | -0.91740 [-0.92576, -0.90904] | +0.52670 [+0.51538, +0.53803] | 86.10% [86.03%, 86.17%] |
| 0.25 | 10.4381 [10.4175, 10.4587] | -0.54299 [-0.55034, -0.53564] | +0.90112 [+0.89101, +0.91123] | 86.25% [86.18%, 86.32%] |
| 0.5 | 11.8087 [11.7854, 11.8321] | -0.32928 [-0.33711, -0.32146] | +1.11483 [+1.10416, +1.12550] | 82.92% [82.84%, 83.00%] |
| 0.75 | 13.7688 [13.7470, 13.7907] | -0.05452 [-0.06175, -0.04730] | +1.38958 [+1.38017, +1.39900] | 77.47% [77.38%, 77.56%] |

The mean slopes increase monotonically over these sampled decay levels. This is a descriptive result conditional on this experiment, not a population or clinical dose-response finding.

At δ=0, mean observed EPL is **13.6520**, the learning slope is **-1.44411**, and goal-reaching rate is **75.46%**. At δ=0.75, these are **13.7688**, **-0.05452**, and **77.47%**, respectively. The paired slope change is **+1.38958** with interval **[+1.38017, +1.39900]**. The corresponding change in goal-reaching rate is **+2.01 percentage points**; the mean observed EPL change is **+0.1168 transitions**.

Across the sampled δ values, goal-reaching rates range from **75.46%** to **86.25%**. Incomplete paths remain part of the all-trial EPL calculation, so compare the main curves with the success diagnostics before attributing a slope change to learning. These outcomes describe the declared return-to-prior intervention in a simulator with fixed human-history replay; they do not by themselves establish cognitive or clinical impairment.

Phase 02 describes recorded human EPL. Phase 3.5 validates the original behavior simulation. Phase 05 compares simulated navigation under the declared decay extension; it does not refit human behavior or change the Phase 04 recovery conclusion.
