"""Simulate and refit the validated likelihood SR, with declared recovery gates."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', '/tmp/ccm-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from ccm.data import load_dataset, allowed_next
from ccm.sr import (simulate_sr, pack_trajectories, sr_objective, sr_likelihood,
                    initial_representation)

PHASE = ROOT / 'phase_04_recovery'
ALPHAS = [0.2, 0.4, 0.7, 0.95, 1.0]
GAMMAS = [0.6, 0.8, 0.9]
STARTS = [(0.25, 0.65), (0.65, 0.85), (0.95, 0.75), (0.5, 0.95)]
BOUNDS = [(0., 1.), (1e-5, 1.-1e-5)]
CRITERIA = {
    'alpha_rmse_max': 0.1,
    'gamma_rmse_max': 0.05,
    'all_selected_optimizers_converged': True,
    'clear_failure_pooled_alpha_rmse_above': 0.2,
    'clear_failure_pooled_gamma_rmse_above': 0.1,
    'clear_failure_fraction_grid_cells_outside_thresholds_above': 0.5,
    'note': 'Declared in code before simulation; practical diagnostics, not universal identifiability guarantees.'
}


def independent_full_matrix_ll(trajectories, mazes, alpha, gamma, transition):
    """Direct matrix TD(0) implementation independent of the compiled scorer."""
    matrix = initial_representation(gamma, transition)
    allowed = allowed_next(mazes)
    reward = np.eye(100)[33]
    total = 0.
    for m, t in np.ndindex(trajectories.shape):
        for state, nxt in zip(trajectories[m, t][:-1], trajectories[m, t][1:]):
            values = matrix @ reward
            neighbors = allowed[m, state]
            neighbors = neighbors[neighbors >= 0]
            total += values[nxt] - logsumexp(values[neighbors])
            target = np.eye(100)[state] + gamma * matrix[nxt]
            matrix[state] += alpha * (target - matrix[state])
            if nxt == 33:
                break
    return float(total)


def validate_objective(dataset, allowed):
    paths = simulate_sr(dataset.mazes[:1], 0.4, 0.8, dataset.train_T, seed=9401,
                        allowed=allowed[:1])
    packed = pack_trajectories(paths)
    x = np.array([0.4, 0.8])
    value, gradient = sr_objective(x, packed, allowed[:1], dataset.train_T)
    numeric = np.empty(2)
    for j in range(2):
        step = np.zeros(2)
        step[j] = 1e-5
        plus = sr_objective(x+step, packed, allowed[:1], dataset.train_T)[0]
        minus = sr_objective(x-step, packed, allowed[:1], dataset.train_T)[0]
        numeric[j] = (plus-minus)/2e-5
    matrix_ll = independent_full_matrix_ll(paths, dataset.mazes[:1], *x, dataset.train_T)
    scorer_ll = sr_likelihood(paths, dataset.mazes[:1], *x, dataset.train_T,
                              allowed=allowed[:1]).total_ll
    errors = {'gradient_max_absolute_error': float(np.max(np.abs(gradient-numeric))),
              'objective_vs_full_matrix_absolute_error': float(abs(value+matrix_ll)),
              'objective_vs_likelihood_absolute_error': float(abs(value+scorer_ll))}
    if errors['gradient_max_absolute_error'] > 1e-4:
        raise RuntimeError(f'Analytic gradient failed finite-difference check: {errors}')
    if max(errors['objective_vs_full_matrix_absolute_error'],
           errors['objective_vs_likelihood_absolute_error']) > 1e-8:
        raise RuntimeError(f'Synthetic scorer disagrees with independent matrix update: {errors}')
    return errors


def validate_sr_gate(dataset, allowed):
    total = 0.
    max_trial_error = 0.
    for p in range(len(dataset.trajectories)):
        result = sr_likelihood(dataset.trajectories[p], dataset.mazes,
                               *dataset.params['SR'][p], dataset.train_T, allowed=allowed)
        total += result.total_ll
        max_trial_error = max(max_trial_error, float(np.max(np.abs(result.trial_ll-dataset.stored_ll['SR'][p]))))
    original = float(dataset.stored_ll['SR'].sum())
    passed = abs(total-original) <= 1e-3 and max_trial_error <= 1e-4
    if not passed:
        raise RuntimeError('SR replication failed; parameter recovery is gated off')
    return {'status': 'PASS', 'original_ll': original, 'python_ll': total,
            'max_trial_absolute_error': max_trial_error}


def recovery_status(frame):
    metrics = []
    for (alpha, gamma), group in frame.groupby(['alpha_true', 'gamma_true']):
        da = group.alpha_fit-group.alpha_true
        dg = group.gamma_fit-group.gamma_true
        metrics.append({'alpha_true': alpha, 'gamma_true': gamma, 'runs': len(group),
                        'alpha_bias': float(da.mean()), 'gamma_bias': float(dg.mean()),
                        'alpha_rmse': float(np.sqrt(np.mean(da**2))),
                        'gamma_rmse': float(np.sqrt(np.mean(dg**2))),
                        'alpha_fit_sd': float(group.alpha_fit.std(ddof=1)),
                        'gamma_fit_sd': float(group.gamma_fit.std(ddof=1)),
                        'alpha_boundary_fraction': float(group.alpha_at_boundary.mean()),
                        'mean_success_rate': float(group.success_rate.mean()),
                        'mean_cap_failure_rate': float(1-group.success_rate.mean()),
                        'mean_true_nll_gain_over_uniform': float((group.nll_uniform-group.nll_true).mean()),
                        'optimizer_converged_fraction': float(group.optimizer_success.mean())})
    summary = pd.DataFrame(metrics)
    alpha_rmse = float(np.sqrt(np.mean((frame.alpha_fit-frame.alpha_true)**2)))
    gamma_rmse = float(np.sqrt(np.mean((frame.gamma_fit-frame.gamma_true)**2)))
    bad_cells = (summary.alpha_rmse > CRITERIA['alpha_rmse_max']) | (summary.gamma_rmse > CRITERIA['gamma_rmse_max'])
    clear_failure = (alpha_rmse > CRITERIA['clear_failure_pooled_alpha_rmse_above'] or
                     gamma_rmse > CRITERIA['clear_failure_pooled_gamma_rmse_above'] or
                     bad_cells.mean() > CRITERIA['clear_failure_fraction_grid_cells_outside_thresholds_above'])
    if clear_failure or not frame.optimizer_success.all():
        status = 'FAIL'
    elif bad_cells.any() or alpha_rmse > CRITERIA['alpha_rmse_max'] or gamma_rmse > CRITERIA['gamma_rmse_max']:
        status = 'PARTIAL'
    else:
        status = 'PASS'
    return summary, {'status': status, 'allow_memory_decay': status != 'FAIL',
                     'alpha_rmse': alpha_rmse, 'gamma_rmse': gamma_rmse,
                     'alpha_bias': float((frame.alpha_fit-frame.alpha_true).mean()),
                     'gamma_bias': float((frame.gamma_fit-frame.gamma_true).mean()),
                     'grid_cells_outside_practical_thresholds': int(bad_cells.sum()),
                     'grid_cells_total': len(summary),
                     'selected_optimizer_convergence_fraction': float(frame.optimizer_success.mean()),
                     'alpha_boundary_fraction': float(frame.alpha_at_boundary.mean()),
                     'max_multistart_nll_spread': float(frame.multistart_nll_spread.max()),
                     'max_best_nll_minus_true_nll': float((frame.nll_fit-frame.nll_true).max()),
                     'mean_simulated_success_rate': float(frame.success_rate.mean()),
                     'mean_true_nll_gain_over_uniform': float((frame.nll_uniform-frame.nll_true).mean()),
                     'criteria': CRITERIA}


def make_plots(frame):
    for parameter, symbol in [('alpha', 'α'), ('gamma', 'γ')]:
        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
        for g, group in frame.groupby('gamma_true'):
            ax.scatter(group[parameter+'_true'], group[parameter+'_fit'], s=28, alpha=.55,
                       label=f'True γ = {g:g}')
        ax.plot([0, 1], [0, 1], '--', color='0.35', lw=1.2, label='y = x')
        ax.set(xlabel=f'True {symbol}', ylabel=f'Recovered {symbol}', xlim=(-.03, 1.03), ylim=(-.03, 1.03),
               title=f'SR {symbol} recovery · 250 trials per dataset')
        ax.legend(frameon=False, fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        fig.savefig(PHASE/'figures'/f'{parameter}_recovery.png', dpi=180)
        plt.close(fig)


def make_likelihood_surfaces(dataset, allowed, frame):
    """Two fixed examples illustrate recovery uncertainty, without changing gates."""
    examples = [(0.4, 0.8), (0.95, 0.9)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    rows = []
    for ax, (alpha, gamma) in zip(axes, examples):
        fitted = frame[(frame.alpha_true == alpha) & (frame.gamma_true == gamma) & (frame.seed == 0)].iloc[0]
        trajectories = simulate_sr(dataset.mazes, alpha, gamma, dataset.train_T, seed=0, allowed=allowed)
        packed = pack_trajectories(trajectories)
        aa = np.unique(np.r_[np.linspace(0, 1, 51), alpha, fitted.alpha_fit])
        gg = np.unique(np.r_[np.linspace(.01, .99, 51), gamma, fitted.gamma_fit])
        surface = np.empty((len(gg), len(aa)))
        for i, g in enumerate(gg):
            for j, a in enumerate(aa):
                nll = sr_objective([a, g], packed, allowed, dataset.train_T)[0]
                surface[i, j] = nll-fitted.nll_fit
                rows.append({'alpha_true': alpha, 'gamma_true': gamma, 'seed': 0,
                             'alpha_grid': a, 'gamma_grid': g, 'nll': nll,
                             'delta_nll_from_selected_fit': surface[i, j]})
        mesh = ax.pcolormesh(aa, gg, surface, shading='auto', cmap='viridis', vmin=0, vmax=10)
        if surface.min() < 2 and surface.max() > 2:
            ax.contour(aa, gg, surface, levels=[2], colors='white', linewidths=1)
        ax.scatter([alpha], [gamma], marker='*', s=170, color='red', edgecolor='white', label='True', zorder=3)
        ax.scatter([fitted.alpha_fit], [fitted.gamma_fit], marker='X', s=75, color='white', edgecolor='black', label='Fit', zorder=4)
        ax.set(xlabel='α', ylabel='γ', title=f'True α={alpha:g}, γ={gamma:g}; seed 0', xlim=(0,1), ylim=(0,1))
        ax.legend(loc='lower right', framealpha=.9, fontsize=9)
    fig.colorbar(mesh, ax=axes, label='NLL − selected minimum (color capped at 10)', extend='max')
    fig.savefig(PHASE/'figures/likelihood_surfaces.png', dpi=180)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(PHASE/'results/likelihood_surfaces.csv', index=False)


def write_readme(validation, frame, summary):
    example = summary[(summary.alpha_true == .4) & (summary.gamma_true == .8)].iloc[0]
    weak = summary[(summary.alpha_rmse > .1) | (summary.gamma_rmse > .05)]
    weak_text = '; '.join(f'α={r.alpha_true:g}, γ={r.gamma_true:g} (α RMSE {r.alpha_rmse:.3f}, γ RMSE {r.gamma_rmse:.3f})'
                         for r in weak.itertuples()) or 'None at the declared practical thresholds.'
    text = f'''# Phase 04 — Base SR parameter recovery

## Purpose

Test whether the original likelihood model's learning rate α and discount γ can be recovered before interpreting an added memory parameter. This is a finite-sample recovery experiment, not proof of global identifiability.

## Input

Unmodified v1 `train_T.mat`, 25 `mazes.mat` layouts and the ten labeled starts in each maze. No human observations are refit. Original SR parameters are visualized separately and inspected for the boundary diagnostic: 6/18 human α fits are at least 0.99999. The SR replication gate is rerun against all 4,500 stored trial likelihoods before generating synthetic data.

## Methods

The generator and fitted model both use the validated `SR_lik.m` mechanism: `M0 = inv(I − γT)`, fixed reward at MATLAB state 34, TD(0), softmax inverse temperature 1, and a map that carries across all trials and mazes. The map resets only for a new synthetic dataset. Each simulation uses all 25 mazes × 10 trials with a 45-transition cap, preserving failed paths as observed transitions. Starts follow maze labels, including the two design/recording inconsistencies documented in Phase 01.

This generator is intentionally the likelihood model. It is **not** a replication of `SR_TD.m`, which instead uses ε-greedy action choice, eligibility traces, and human-history replay between mazes. Mixing those mechanisms into likelihood recovery would make the generating and fitted models different.

Grid: α ∈ {{0.2, 0.4, 0.7, 0.95, 1.0}}, γ ∈ {{0.6, 0.8, 0.9}}, {frame.seed.nunique()} seeds per cell; {len(frame)} complete synthetic datasets. Seeds are shared across parameter cells. Four fixed optimizer starts are used for every dataset: {STARTS}. L-BFGS-B uses analytic likelihood gradients; bounds are α ∈ [0,1], γ ∈ [0.00001,0.99999]. γ=1 is excluded because the original inverse is singular. The best likelihood across starts is selected; if an optimizer reports failed convergence but is within 1e-8 NLL of a converged solution, the converged numerical tie is selected and recorded. All candidate results remain in `optimizer_starts.csv`. The true parameters are never used as an optimizer start.

Before simulation, practical PASS thresholds were set to α RMSE ≤ 0.10 and γ RMSE ≤ 0.05 in every grid cell, with every selected optimizer converged. A localized threshold failure is PARTIAL. Clear failure is pooled α RMSE > 0.20, pooled γ RMSE > 0.10, more than half of grid cells outside thresholds, or a nonconverged selected fit. These are transparent project diagnostics, not literature-standard cutoffs. Across-seed SD describes empirical simulation spread; it is not a confidence interval for one participant. {frame.seed.nunique()} seeds per cell provide a limited assessment of tails and boundary effects.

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

**{validation['status']}**

Pooled α RMSE = {validation['alpha_rmse']:.6f}; γ RMSE = {validation['gamma_rmse']:.6f}. Pooled biases are {validation['alpha_bias']:.6f} and {validation['gamma_bias']:.6f}. Selected optimizer convergence is {validation['selected_optimizer_convergence_fraction']:.1%}. {validation['grid_cells_outside_practical_thresholds']}/{validation['grid_cells_total']} grid cells exceed a practical RMSE threshold. Weak cells: {weak_text}

For the requested example α=0.4, γ=0.8, mean recovered α={.4+example.alpha_bias:.6f} and γ={.8+example.gamma_bias:.6f}; α RMSE={example.alpha_rmse:.6f}, γ RMSE={example.gamma_rmse:.6f}. The overall α boundary-hit fraction is {validation['alpha_boundary_fraction']:.1%}; boundary estimates are expected for true α=1 and cannot be read as unconstrained unbiased estimates.

The analytic gradient agrees with central finite differences to {validation['numerical_checks']['gradient_max_absolute_error']:.3g}. An independent full-matrix TD update agrees with the recovery objective to {validation['numerical_checks']['objective_vs_full_matrix_absolute_error']:.3g}; the likelihood scorer agrees to {validation['numerical_checks']['objective_vs_likelihood_absolute_error']:.3g}. Best-fit negative log likelihood never exceeds its generating-parameter value by more than {validation['max_best_nll_minus_true_nll']:.3g} (negative values are expected). Maximum multistart NLL spread is {validation['max_multistart_nll_spread']:.6g}; inspect `optimizer_starts.csv` for any poor local solutions.

Mean synthetic success is only {validation['mean_simulated_success_rate']:.2%}, so {1-validation['mean_simulated_success_rate']:.2%} of trials terminate at the 45-transition cap without finding the goal. Across parameter cells, success ranges from {summary.mean_success_rate.min():.2%} to {summary.mean_success_rate.max():.2%}. The generating model's mean NLL advantage over uniform legal-action choices is {validation['mean_true_nll_gain_over_uniform']:.3f} over approximately {frame.n_actions.mean():.0f} choices per dataset. The fixed inverse-temperature-1 softmax policy therefore supplies weak behavioral information in these capped synthetic sessions. These results do **not** establish a validated healthy behavioral baseline. The data and optimization checks pass, but parameter-recovery validation fails; the poor recovery must not be hidden behind successful numerical tests.

The separate [Phase 3.5](../phase_03_5_behavior_replication/README.md) validates the original human-conditioned behavioral protocol; it does not change this likelihood-consistent recovery result. Any behavioral simulation must also account for the trial-start schedule. Mean optimal distance rises from 9.84 transitions on trial 1 to 16.40 on trial 10. Even a nonlearning agent whose path length is always capped at 45 produces a negative raw EPL slope of approximately −0.6635 transitions/trial. Consequently, a decreasing capped EPL curve alone cannot demonstrate learning. Future memory-decay analysis should report censoring and compare matched start schedules with an appropriate nonlearning control before interpreting slope changes.

## Next step

{'Recovery passes, but Phase 05 also requires Phase 3.5 original behavior validation and a compatible, independently checked decay extension.' if validation['allow_memory_decay'] else 'Stop before interpreting memory decay. Improve the recovery design or establish why recovery fails; the new impairment parameter is not validated.'}
'''
    (PHASE/'README.md').write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, default=10, help='Replicates per parameter cell (default 10)')
    args = parser.parse_args()
    if args.seeds < 5:
        parser.error('At least five seeds are required for this recovery protocol')
    for folder in ['results', 'figures']:
        (PHASE/folder).mkdir(parents=True, exist_ok=True)
    # Save the protocol before observing any recovery results.
    protocol = {'alphas': ALPHAS, 'gammas': GAMMAS, 'seeds': list(range(args.seeds)),
                'optimizer_starts': STARTS, 'bounds': BOUNDS, 'criteria': CRITERIA,
                'max_steps': 45, 'policy': 'softmax_beta_1', 'update': 'TD0', 'delta': 0}
    (PHASE/'results/protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    started = time.monotonic()
    with threadpool_limits(limits=1):
        data = load_dataset()
        from phase_04_recovery.src.human_fitted_parameters import generate_human_fitted_parameter_plots
        generate_human_fitted_parameter_plots()
        allowed = allowed_next(data.mazes)
        sr_gate = validate_sr_gate(data, allowed)
        checks = validate_objective(data, allowed)
        rows, starts_rows, synthetic, length_rows, true_rows = [], [], [], [], []
        for alpha in ALPHAS:
            for gamma in GAMMAS:
                for seed in range(args.seeds):
                    paths = simulate_sr(data.mazes, alpha, gamma, data.train_T, seed=seed, allowed=allowed)
                    packed = pack_trajectories(paths)
                    objective = lambda x: sr_objective(x, packed, allowed, data.train_T)
                    fits = []
                    for start_id, x0 in enumerate(STARTS):
                        fit = minimize(objective, x0=x0, method='L-BFGS-B', jac=True,
                                       bounds=BOUNDS, options={'ftol': 1e-12, 'gtol': 1e-6, 'maxiter': 500, 'maxls': 40})
                        fits.append(fit)
                        starts_rows.append({'alpha_true': alpha, 'gamma_true': gamma, 'seed': seed,
                                            'start_id': start_id, 'alpha_start': x0[0], 'gamma_start': x0[1],
                                            'alpha_fit': fit.x[0], 'gamma_fit': fit.x[1], 'nll': fit.fun,
                                            'success': bool(fit.success), 'message': str(fit.message),
                                            'iterations': fit.nit, 'evaluations': fit.nfev})
                    best = min(fits, key=lambda x: x.fun)
                    selected_converged_tie = False
                    if not best.success:
                        tied = [f for f in fits if f.success and f.fun-best.fun <= 1e-8]
                        if tied:
                            best = min(tied, key=lambda x: x.fun)
                            selected_converged_tie = True
                    af, gf = best.x
                    legal_counts = np.sum(allowed[packed[2], packed[0]] >= 0, axis=1)
                    rows.append({'alpha_true': alpha, 'alpha_fit': af, 'gamma_true': gamma,
                                 'gamma_fit': gf, 'seed': seed, 'n_trials': paths.size,
                                 'n_actions': len(packed[0]),
                                 'success_rate': float(np.mean([p[-1] == 33 for p in paths.flat])),
                                 'nll_true': objective([alpha, gamma])[0], 'nll_fit': best.fun,
                                 'nll_uniform': float(np.log(legal_counts).sum()),
                                 'alpha_error': af-alpha, 'gamma_error': gf-gamma,
                                 'optimizer_success': bool(best.success), 'optimizer_message': str(best.message),
                                 'selected_converged_numerical_tie': selected_converged_tie,
                                 'alpha_at_boundary': bool(af <= 1e-5 or af >= 1-1e-5),
                                 'gamma_at_boundary': bool(gf <= 2e-5 or gf >= 1-2e-5),
                                 'multistart_nll_spread': float(max(f.fun for f in fits)-best.fun),
                                 'converged_starts': sum(bool(f.success) for f in fits)})
                    padded = np.full((25, 10, 46), -1, dtype=np.int16)
                    lengths = np.empty((25, 10), dtype=np.int16)
                    for ix in np.ndindex(paths.shape):
                        padded[ix][:len(paths[ix])] = paths[ix]
                        lengths[ix] = len(paths[ix])
                    synthetic.append(padded); length_rows.append(lengths); true_rows.append([alpha, gamma, seed])
                print(f'Recovered α={alpha:g}, γ={gamma:g}: {args.seeds} seeds ({len(rows)} datasets)', flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(PHASE/'results/sr_parameter_recovery.csv', index=False)
        pd.DataFrame(starts_rows).to_csv(PHASE/'results/optimizer_starts.csv', index=False)
        np.savez_compressed(PHASE/'results/synthetic_trajectories.npz',
                            states=np.stack(synthetic), lengths=np.stack(length_rows),
                            alpha_gamma_seed=np.array(true_rows))
        summary, validation = recovery_status(frame)
        summary.to_csv(PHASE/'results/recovery_by_parameter_cell.csv', index=False)
        validation.update({'numerical_checks': checks, 'sr_gate': sr_gate, 'datasets': len(frame),
                           'seeds_per_cell': args.seeds, 'elapsed_seconds': time.monotonic()-started})
        (PHASE/'results/validation.json').write_text(json.dumps(validation, indent=2)+'\n')
        make_plots(frame)
        make_likelihood_surfaces(data, allowed, frame)
        write_readme(validation, frame, summary)
        print(json.dumps(validation, indent=2), flush=True)


if __name__ == '__main__':
    main()
