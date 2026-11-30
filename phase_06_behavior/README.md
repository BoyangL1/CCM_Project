# Phase 06 — One interpretable hybrid

**Retained model: hybrid.** Next-human-action accuracy: **84.02%**; complete generated-path exact match: **7.21%**. These evaluate different tasks. The primary results contain one checkpoint and seven supporting files; the requested baseline heatmaps are a separate diagnostic gallery.

## Results

| Metric | Hybrid | Reference / meaning |
|---|---:|---|
| Next-action accuracy | 84.02% | 13,849 observed actions, mazes 21–25 |
| Accuracy 95% interval | [82.35%, 85.61%] | Participant-cluster bootstrap; fitted model fixed |
| Action NLL | 0.4020 | Nats per action; lower is better |
| Whole-path exact match | 7.21% | Same sequence and length as the corresponding human trial |
| Visited-state Jaccard | 54.78% | Cell-set overlap, ignoring order and repeated visits |
| Mean capped EPL | 3.032 | Human: 2.808 transitions |
| Goal-reaching rate | 99.43% | Human: 97.78%; distinct from prediction accuracy |
| Trial-curve EPL RMSE | 1.309 | Transitions; lower is better |
| Trial-curve success MAE | 1.68% | Lower is better |

All 90,000 generated paths contribute: 18 participants × 100 seeds × 5 mazes × 10 trials. There is no best-seed matching or successful-path filtering. Exact match compares each simulation with the single recorded human path for that participant, maze and trial.

## Model and limits

The policy combines SR values, full-map shortest-distance progress, heading, reversals, visit counts, successful-route memory and trial/step interactions through 16 shared coefficients and a legal-action softmax. Each participant retains three SR parameters fitted on mazes 1–15 and fixed during hybrid fitting: **alpha** updates SR values, **gamma** discounts successor occupancy, and **beta** scales SR-value sensitivity. Beta's effective policy contribution is `beta_p * (w_sr + w_trial_sr * t/9) / T(t)`; it is not the only determinant of choice concentration. Coefficients and parameters are in `model.json`.

**Initialization assumes the optimal open-maze SR representation and a known goal.** It is computed analytically rather than learned through a finite sequence of open-maze trials. The hybrid also receives complete maze geometry for shortest-distance features. Subsequent transition learning continues, but these assumptions do not establish that people start with equivalent knowledge.

The temperature schedule is `T(t) = late + (early - late) * exp(-t/tau)`, for `t=0..9`. The selected temperature is constant **T=0.8**. The tested varying schedules did not improve eligible refined validation scores; stored tau=1 is inactive, not an estimated learning rate. Temperature changes probabilities and autonomous rollouts; it does not change the top-ranked action at a fixed observed history.

Parameters are predictive descriptions, not validated psychological measurements. Phase 04's failed parameter-recovery conclusion remains; Phase 06 does not estimate Phase 05's impairment/decay parameter. Mazes 21–25 were inspected in earlier iterations, so these results are **reused exploratory evaluation**, not an untouched confirmatory test or evidence of generalization to new people.

## Training and evaluation

Mazes **1–15 train, 16–20 calibrate, 21–25 evaluate**, within the same 18 participants. Calibration screens 34 temperature settings with 20 seed cohorts, then refines 5 settings with seeds 500–599. Selection minimizes `evolution_score = behavior_score + EPL curve RMSE + 10 * success curve MAE`, where `behavior_score = mean maze/trial EPL Wasserstein + 10 * maze/trial success MAE + 5 * maze occupancy TV`, subject to validation NLL ≤ constant-0.8 NLL + 0.03. These weights encode explicit matching priorities. Final simulation uses seeds 1000–1099.

Selected validation evolution score: **3.233**; constant-0.8 reference: **3.233**. The selected checkpoint's validation EPL curve RMSE is **0.564 transitions**. Selection settings and protocol are embedded in `model.json`.

Conditional prediction scores each action before updating from the observed action. Autonomous simulation warms memory on human mazes 1–15 and then generates its own actions from maze 16 onward; observed validation/test paths are not replayed. Each trial receives its recorded starting cell. SR values carry across mazes; visit and successful-route memories reset per maze.

Paths stop at first goal arrival or 45 transitions, retaining failures. EPL is path length minus shortest-path length, including incomplete paths. Reversal and revisit rates divide their respective move counts by all moves. Curve ribbons show Monte Carlo uncertainty over 100 seed cohorts; accuracy intervals use 5,000 participant-cluster resamples. Both condition on the fitted model and observed mazes.

## Retained files

| Main `results/` file | Purpose |
|---|---|
| [model.json](results/model.json) | Single hybrid checkpoint, coefficients, selection and protocol |
| [sr_parameters.csv](results/sr_parameters.csv) | Participant alpha, gamma, beta and fit-boundary flags |
| [test_metrics.json](results/test_metrics.json) | Overall prediction and trajectory metrics |
| [participant_prediction.csv](results/participant_prediction.csv) | Prediction metrics for each participant |
| [prediction_by_trial.csv](results/prediction_by_trial.csv) | Prediction metrics across trial positions |
| [test_learning_curves.csv](results/test_learning_curves.csv) | Human and hybrid behavioral evolution |
| [paths_hybrid.npz](results/paths_hybrid.npz) | Simulated paths: participant / seed / maze / trial / state; -1 padding |
| [validation.json](results/validation.json) | Execution checks, provenance and artifact audit |

The five primary PNGs are [learning curves](figures/learning_curves.png), [prediction accuracy](figures/prediction_accuracy.png), [fixed path examples](figures/fixed_case_paths.png), [shared coefficients and temperature](figures/interpretable_parameters.png), and [individual alpha, beta and gamma](figures/participant_alpha_beta_gamma.png).

The [participant heatmap gallery](heatmap_comparison/README.md) compares human, hybrid, pure SR, model-based and model-free occupancy. Its separate results contain only `baseline_parameters.csv`, `metrics.csv`, `occupancy.npz` and `validation.json`; its figures are PNG. Human paths are reconstructed from source data, and intermediate candidate tables and duplicate prediction arrays are not retained.

## Reproduce

Run from the project root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_all.py --phase 6
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/run.py --stage evaluate
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/audit.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/compare_heatmaps.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_phase6.py -q
```

The first command fits, calibrates and evaluates; `--stage evaluate` reuses the retained checkpoint. The heatmap command regenerates the diagnostic baselines; `--figures-only` redraws its saved occupancy. Source modules separate features, policy fitting, simulation, reporting and checks.
