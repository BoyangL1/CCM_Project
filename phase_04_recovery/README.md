# Phase 04 — Base SR parameter recovery

Test whether known learning rates α and discounts γ can be recovered from synthetic behavior under the original **softmax/TD(0), β=1** likelihood model. This is a finite-sample diagnostic, not a new human fit.

## Run

From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_04_recovery/src/run.py
# Display the published human estimates without synthetic recovery:
python phase_04_recovery/src/human_fitted_parameters.py
```

The recovery run first checks Phase 03 likelihood agreement. It uses α ∈ {.2,.4,.7,.95,1}, γ ∈ {.6,.8,.9}, and 10 seeds per cell: 150 sessions of 25 mazes × 10 trials. Each trial uses a design start and 45-move cap. SR state carries across trials and mazes; there is no human-history replay.

Each session is fitted by L-BFGS-B with analytic gradients and four fixed starts. The generating parameters are not supplied as starts. Bounds are α∈[0,1] and γ∈[.00001,.99999]. All optimizer starts are retained, including poor solutions.

## Saved result: recovery FAIL

| Quantity | Result |
|---|---:|
| Pooled α RMSE | 0.349032 |
| Pooled γ RMSE | 0.208758 |
| Cells exceeding a practical threshold | 13/15 |
| Selected fits converged | 100% |
| Simulated goal reaching | 4.85% |

The declared cell criteria are α RMSE ≤.10, γ RMSE ≤.05, and converged selected fits. These are project diagnostics, not universal identifiability thresholds. Gradients, full-matrix likelihoods, and optimization checks pass, but they do not rescue the failed recovery. Under this cap and value scale, β=1 supplies weakly informative, near-uniform choices; this is not a general claim about every β=1 model.

## Files

- `results/sr_parameter_recovery.csv`, `recovery_by_parameter_cell.csv`: session estimates and cell summaries.
- `results/optimizer_starts.csv`: multistart convergence and objective values.
- `results/synthetic_trajectories.npz`: replayable synthetic paths; retained for verification.
- `results/likelihood_surfaces.csv`: two diagnostic ΔNLL surfaces; contour levels are not calibrated confidence regions.
- `results/protocol.json` and `validation.json`: design, numerical checks, and the failed scientific gate.
- `figures/{alpha_recovery,gamma_recovery,likelihood_surfaces}.png`: recovery diagnostics.

The separate human display imports `ppt_params` from the public `human_params.mat`; it does not refit participants. [The overview](figures/human_sr_fitted_parameters_by_participant.png), 18 individual PNGs in `figures/human_participant_fits/`, and `results/human_sr_fitted_parameters.csv` show published estimates, not human ground truth. Six α estimates lie within 10⁻⁵ of 1; no unsupported uncertainty intervals are added. Provenance is in `human_fitted_parameters_validation.json`.

Phase 04.5 tests free inverse temperature. Phase 3.5's behavior agreement uses a different simulator and does not change this recovery failure. Changing trial starts can also create a declining capped EPL curve without learning, so slope alone is not evidence of learning.
