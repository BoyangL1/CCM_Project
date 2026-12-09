# Phase 06 — Full-map Hybrid

This phase fits a shared feature policy around participant-specific SR estimates. It supplies the paper's full-map performance benchmark. [Phase 07](../phase_07_cognitive_constraints/README.md) uses a separately refitted local Hybrid for the main constraint experiments.

## Model and protocol

The legal-action softmax combines 16 features: SR progress, complete-map shortest distances, Manhattan distance, heading, visits, successful-route counts, local geometry, and trial/step interactions. SR starts from an informative open-maze prior with a known goal. Complete-map features give Hybrid more information than the locally observing MB baseline; performance differences do not establish human strategy mixing.

| Block | Use |
|---|---|
| Mazes 1–15 | Fit each participant's alpha/gamma/beta, then shared feature weights |
| Mazes 16–20 | Calibrate temperature against human behavior, subject to an NLL safeguard |
| Mazes 21–25 | Evaluate the fixed policy in the same 18 participants |

The selected temperature is **constant T=0.8**. The calibration objective, candidate counts, seeds, and selection rule are in [model.json](results/model.json). Conditional prediction scores each action before updating from it. Autonomous simulation warms SR on human mazes 1–15, then follows its own actions through mazes 16–25. Recorded starts are task inputs; human evaluation paths are not replayed. SR persists across mazes; route/maze-visit histories reset per maze and within-trial memory resets per trial.

Each generated path stops at the goal or 45 moves. All 90,000 evaluation trials are retained: 18 participants × 100 seeds × 50 trials. **Evaluation mazes were inspected during earlier development**, so this is exploratory evaluation, not an untouched confirmatory test or a test on new participants. Fitted parameters are not validated clinical measurements.

## Saved results

| Outcome | Hybrid | Meaning |
|---|---:|---|
| Next-action accuracy | 84.02% | 13,849 observed actions |
| Action NLL | 0.4020 | Nats/action; lower is better |
| Goal reaching | 99.43% | Human: 97.78% under the same cap |
| Whole-path exact match | 7.21% | Same participant/maze/trial; every seed included |
| Mean capped EPL | 3.032 | Human: 2.808 moves |

Here EPL is observed moves minus shortest distance, including timeouts; it is not the eventual length of failed journeys. Phase 07 instead assigns a 46-move timeout penalty. Accuracy intervals resample participants; learning-curve intervals reflect seed variability conditional on fixed participants and fits. The [heatmap comparison](heatmap_comparison/README.md) is a supplementary occupancy diagnostic.

## Reproduce

Run from the project root after installing `requirements.txt`:

```bash
# Check saved results; no refitting or simulation.
python phase_06_behavior/src/audit.py
# Redraw PNGs and this guide from saved outputs.
python -m phase_06_behavior.src.report
# Expensive: regenerate paths using the saved checkpoint.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/run.py --stage evaluate
# Expensive: refit, calibrate, and evaluate.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/run.py --stage all
```

Checkpoint reuse checks fitted-model source hashes. Changing these dependencies requires explicit refitting; stored provenance is not rewritten to hide changes.

## Code and retained files

| Module | Purpose |
|---|---|
| `src/features.py` | Pre-action SR, geometry, and history features |
| `src/policy.py` | Penalized likelihood fit and softmax probabilities |
| `src/simulation.py` | Training warmup, causal rollouts, and behavioral metrics |
| `src/run.py` | Fit → calibrate → evaluate; stage outputs in a temporary directory |
| `src/audit.py` | Recompute choice scores and check saved paths independently |
| `src/report.py`, `src/plot_parameters.py` | PNGs and this guide from saved results |
| `src/compare_heatmaps.py`, `src/plot_heatmaps.py` | Supplementary baseline occupancy comparison |

`results/` retains the checkpoint, SR estimates, aggregate/per-participant/per-trial metrics, learning curves, validation record, and one compressed path archive. The archive is needed for independent audits, heatmaps, and paper route examples. `figures/` contains only the five final PNGs.
