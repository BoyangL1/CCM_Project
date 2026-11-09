# Phase 04 — Base SR parameter recovery

## Purpose

Test whether the original likelihood model's learning rate α and discount γ can be recovered before interpreting an added memory parameter. This is a finite-sample recovery experiment, not proof of global identifiability.

## Input

Unmodified v1 `train_T.mat`, 25 `mazes.mat` layouts and the ten labeled starts in each maze. No human observations are refit. Original SR parameters are visualized separately and inspected for the boundary diagnostic: 6/18 human α fits are at least 0.99999. The SR replication gate is rerun against all 4,500 stored trial likelihoods before generating synthetic data.

## Methods

The generator and fitted model both use the validated `SR_lik.m` mechanism: `M0 = inv(I − γT)`, fixed reward at MATLAB state 34, TD(0), softmax inverse temperature 1, and a map that carries across all trials and mazes. The map resets only for a new synthetic dataset. Each simulation uses all 25 mazes × 10 trials with a 45-transition cap, preserving failed paths as observed transitions. Starts follow maze labels, including the two design/recording inconsistencies documented in Phase 01.

This generator is intentionally the likelihood model. It is **not** a replication of `SR_TD.m`, which instead uses ε-greedy action choice, eligibility traces, and human-history replay between mazes. Mixing those mechanisms into likelihood recovery would make the generating and fitted models different.

Grid: α ∈ {0.2, 0.4, 0.7, 0.95, 1.0}, γ ∈ {0.6, 0.8, 0.9}, 10 seeds per cell; 150 complete synthetic datasets. Seeds are shared across parameter cells. Four fixed optimizer starts are used for every dataset: [(0.25, 0.65), (0.65, 0.85), (0.95, 0.75), (0.5, 0.95)]. L-BFGS-B uses analytic likelihood gradients; bounds are α ∈ [0,1], γ ∈ [0.00001,0.99999]. γ=1 is excluded because the original inverse is singular. The best likelihood across starts is selected; if an optimizer reports failed convergence but is within 1e-8 NLL of a converged solution, the converged numerical tie is selected and recorded. All candidate results remain in `optimizer_starts.csv`. The true parameters are never used as an optimizer start.

Before simulation, practical PASS thresholds were set to α RMSE ≤ 0.10 and γ RMSE ≤ 0.05 in every grid cell, with every selected optimizer converged. A localized threshold failure is PARTIAL. Clear failure is pooled α RMSE > 0.20, pooled γ RMSE > 0.10, more than half of grid cells outside thresholds, or a nonconverged selected fit. These are transparent project diagnostics, not literature-standard cutoffs. Across-seed SD describes empirical simulation spread; it is not a confidence interval for one participant. 10 seeds per cell provide a limited assessment of tails and boundary effects.

The human fitted-parameter figures are a separate empirical display. `data/raw/Modelling/SR/human_params.mat` contains the published `ppt_params` estimates from real human behavior: row i is participant i, column 1 is fitted α and column 2 is fitted γ. They are named `alpha_hat` and `gamma_hat` in the new CSV. The human ground-truth parameters are unknown. This display imports the original estimates, whose likelihoods were reproduced in Phase 03; it does not perform a new human refit.

These quantities must be distinguished from synthetic recovery: `alpha_true` / `gamma_true` are manually chosen generating values, while `alpha_fit` / `gamma_fit` in `sr_parameter_recovery.csv` are estimates obtained by fitting synthetic trajectories. The new **human** plots do not use either synthetic column pair. Participant indices in the human plots are real dataset row indices, not simulation seeds. Each participant has a separate figure; the overview uses a hat on each parameter and highlights the six α estimates within 10⁻⁵ of the upper bound. Point estimates are plotted without invented uncertainty intervals.

## Outputs

- [Human SR fitted estimates: all 18 participants](figures/human_sr_fitted_parameters_by_participant.png), also saved as a vector PDF with the same basename.
- [Individual human parameter figures](figures/human_participant_fits/README.md): 18 PNGs, one pair of fitted estimates per participant.
- `results/human_sr_fitted_parameters.csv`: original human `alpha_hat` / `gamma_hat` estimates at source precision, participant IDs, bound flags, and provenance.
- `results/human_fitted_parameters_validation.json`: checksum verification and exact CSV-to-source comparison for this empirical display; separate from the recovery gate.
- `results/sr_parameter_recovery.csv`: one row per dataset, true/fitted parameters, seed, errors, likelihoods, convergence, boundary and multistart diagnostics.
- `results/recovery_by_parameter_cell.csv`: bias, RMSE, empirical SD, boundary fractions, success/cap-failure rates and likelihood gain over a legal-action uniform policy.
- `results/optimizer_starts.csv`: all four optimization results per dataset.
- `results/synthetic_trajectories.npz`: integer padded trajectories and lengths, no pickle needed; array axis order is dataset, maze, trial, time, with zero-based states and −1 padding.
- `results/validation.json`: numerical checks, declared criteria and the next-phase gate.
- `figures/alpha_recovery.png` and `figures/gamma_recovery.png`: true versus recovered values with y=x.
- `figures/likelihood_surfaces.png` and `results/likelihood_surfaces.csv`: ΔNLL surfaces at seed 0 for true (α,γ)=(0.4,0.8) and (0.95,0.9). A white ΔNLL=2 contour is a descriptive likelihood contour, not a calibrated confidence region; its coverage is not established at parameter boundaries.

Run from the repository root: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_04_recovery/src/run.py`.

Generate only the human fitted-parameter plots and table with `python phase_04_recovery/src/human_fitted_parameters.py`; this does not rerun synthetic recovery. The full Phase 04 runner also regenerates this empirical display.

## Validation

**FAIL**

Pooled α RMSE = 0.349032; γ RMSE = 0.208758. Pooled biases are -0.020026 and -0.009850. Selected optimizer convergence is 100.0%. 13/15 grid cells exceed a practical RMSE threshold. Weak cells: α=0.2, γ=0.6 (α RMSE 0.512, γ RMSE 0.225); α=0.2, γ=0.8 (α RMSE 0.295, γ RMSE 0.086); α=0.2, γ=0.9 (α RMSE 0.351, γ RMSE 0.076); α=0.4, γ=0.6 (α RMSE 0.333, γ RMSE 0.279); α=0.4, γ=0.8 (α RMSE 0.348, γ RMSE 0.264); α=0.4, γ=0.9 (α RMSE 0.259, γ RMSE 0.059); α=0.7, γ=0.6 (α RMSE 0.413, γ RMSE 0.255); α=0.7, γ=0.8 (α RMSE 0.343, γ RMSE 0.199); α=0.7, γ=0.9 (α RMSE 0.185, γ RMSE 0.054); α=0.95, γ=0.6 (α RMSE 0.474, γ RMSE 0.306); α=0.95, γ=0.8 (α RMSE 0.335, γ RMSE 0.256); α=1, γ=0.6 (α RMSE 0.535, γ RMSE 0.325); α=1, γ=0.8 (α RMSE 0.328, γ RMSE 0.256)

For the requested example α=0.4, γ=0.8, mean recovered α=0.645404 and γ=0.775676; α RMSE=0.348107, γ RMSE=0.263566. The overall α boundary-hit fraction is 26.0%; boundary estimates are expected for true α=1 and cannot be read as unconstrained unbiased estimates.

The analytic gradient agrees with central finite differences to 1.17e-08. An independent full-matrix TD update agrees with the recovery objective to 0; the likelihood scorer agrees to 2.27e-13. Best-fit negative log likelihood never exceeds its generating-parameter value by more than -0.00509 (negative values are expected). Maximum multistart NLL spread is 6.41836; inspect `optimizer_starts.csv` for any poor local solutions.

Mean synthetic success is only 4.85%, so 95.15% of trials terminate at the 45-transition cap without finding the goal. Across parameter cells, success ranges from 4.24% to 5.64%. The generating model's mean NLL advantage over uniform legal-action choices is 6.639 over approximately 11080 choices per dataset. The fixed inverse-temperature-1 softmax policy therefore supplies weak behavioral information in these capped synthetic sessions. These results do **not** establish a validated healthy behavioral baseline. The data and optimization checks pass, but parameter-recovery validation fails; the poor recovery must not be hidden behind successful numerical tests.

The separate [Phase 3.5](../phase_03_5_behavior_replication/README.md) validates the original human-conditioned behavioral protocol; it does not change this likelihood-consistent recovery result. Any behavioral simulation must also account for the trial-start schedule. Mean optimal distance rises from 9.84 transitions on trial 1 to 16.40 on trial 10. Even a nonlearning agent whose path length is always capped at 45 produces a negative raw EPL slope of approximately −0.6635 transitions/trial. Consequently, a decreasing capped EPL curve alone cannot demonstrate learning. Future memory-decay analysis should report censoring and compare matched start schedules with an appropriate nonlearning control before interpreting slope changes.

## Next step

Stop before interpreting memory decay. Improve the recovery design or establish why recovery fails; the new impairment parameter is not validated.
