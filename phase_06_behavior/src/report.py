"""Render the single hybrid's saved metrics and fixed examples, as PNG only."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from ccm.data import GOAL, load_dataset
from phase_06_behavior.src.features import NAMES
from phase_06_behavior.src.plot_parameters import plot_parameters
from phase_06_behavior.src.simulation import human_paths


COLORS = {'human': '#20262d', 'hybrid': '#187f6d'}


def save_figure(fig, directory, name):
    fig.savefig(directory / f'{name}.png', bbox_inches='tight', dpi=150)
    plt.close(fig)


def write_report(phase):
    results, figures = phase/'results', phase/'figures'
    figures.mkdir(exist_ok=True)
    plot_parameters(phase)
    metrics = json.loads((results/'test_metrics.json').read_text())
    model = json.loads((results/'model.json').read_text())
    curves = pd.read_csv(results/'test_learning_curves.csv')
    participants = pd.read_csv(results/'participant_prediction.csv')
    trials = pd.read_csv(results/'prediction_by_trial.csv')
    temperature = model['temperature']
    constant_temperature = temperature['early'] == temperature['late']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 150})

    columns = [('epl', 'Mean capped EPL (transitions)'), ('success', 'Goal-reaching rate'),
               ('reverse_rate', 'Immediate reversal rate'), ('revisit_rate', 'Within-trial revisit rate')]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for ax, (column, label) in zip(axes.flat, columns):
        if column not in curves:
            ax.set_visible(False)
            continue
        for name in ('human', 'hybrid'):
            rows = curves[curves.model == name].sort_values('trial')
            ax.plot(rows.trial, rows[column], '-o', label=name.title(), color=COLORS[name], markersize=4)
            if name == 'hybrid' and column+'_mc_low' in rows:
                low, high = rows[column+'_mc_low'], rows[column+'_mc_high']
                ax.fill_between(rows.trial, low, high, color=COLORS[name], alpha=.17)
        ax.set(xlabel='Trial within maze', ylabel=label, xticks=range(1, 11))
        if column != 'epl':
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.15)
    axes[0, 0].legend()
    fig.suptitle('Human and hybrid behavior across repeated trials — mazes 21–25')
    save_figure(fig, figures, 'learning_curves')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    axes[0].bar(participants.participant, participants.accuracy, color=COLORS['hybrid'])
    axes[0].set(xlabel='Participant', xticks=range(1, 19), ylabel='Next-action accuracy')
    axes[1].plot(trials.trial, trials.accuracy, '-o', color=COLORS['hybrid'])
    axes[1].set(xlabel='Trial within maze', xticks=range(1, 11))
    for ax in axes:
        ax.axhline(metrics['accuracy'], color=COLORS['human'], linestyle='--',
                   label=f"Pooled: {metrics['accuracy']:.2%}")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc='lower right')
    fig.suptitle('Predicting the next human action from observed history')
    save_figure(fig, figures, 'prediction_accuracy')

    data = load_dataset()
    human = human_paths(data, 20, 25)
    with np.load(results/'paths_hybrid.npz') as saved:
        simulated = saved['paths']
    # Cases and first seed are fixed before looking at generated outcomes.
    fig, axes = plt.subplots(2, 3, figsize=(10, 8), layout='constrained')
    for j, (p, m, t) in enumerate([(0, 0, 0), (1, 2, 4), (2, 4, 9)]):
        for row, paths in enumerate([human, simulated]):
            ax = axes[row, j]
            ax.imshow(data.mazes[20+m] < 0, cmap='Greys', vmin=0, vmax=1)
            path = paths[p, 0, m, t]
            path = path[path >= 0]
            ax.plot(path % 10, path // 10, '-o', color=COLORS['hybrid'], markersize=3)
            ax.scatter(GOAL % 10, GOAL // 10, marker='*', s=150, c='#c34c35', zorder=4)
            ax.scatter(path[0] % 10, path[0] // 10, marker='s', s=45, c='#3776ab', zorder=4)
            status = 'goal' if path[-1] == GOAL else 'incomplete'
            title = 'Human' if row == 0 else 'Hybrid / seed 1000'
            ax.set_title(f'{title}\nP{p+1}, maze {m+21}, trial {t+1}; {len(path)-1} steps, {status}')
            ax.set_xticks([]); ax.set_yticks([])
    save_figure(fig, figures, 'fixed_case_paths')

    focus = ['sr_value', 'geodesic_progress', 'straight', 'reverse',
             'log_trial_visits', 'log_maze_visits', 'successful_edge']
    weights = pd.Series(model['coefficients'], index=NAMES).loc[focus]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    axes[0].barh(weights.index, weights.values, color=COLORS['hybrid'])
    axes[0].axvline(0, color='#555555', linewidth=.7)
    axes[0].set_xlabel('Shared logit coefficient before temperature calibration')
    t = np.arange(10)
    temps = temperature['late'] + (temperature['early']-temperature['late'])*np.exp(-t/temperature['tau'])
    axes[1].plot(t+1, temps, '-o', color=COLORS['hybrid'])
    axes[1].set(xlabel='Trial within maze', ylabel='Softmax temperature', xticks=range(1, 11),
                title='Selected constant temperature' if constant_temperature else 'Selected temperature schedule')
    save_figure(fig, figures, 'interpretable_parameters')

    write_readme(phase, metrics, model)


def write_readme(phase, metrics, model):
    """Summarize the retained checkpoint without duplicating intermediate outputs."""
    selection = model['selection']
    chosen, reference = selection['selected'], selection['constant_reference']
    temperature = model['temperature']
    if temperature['early'] == temperature['late']:
        temperature_note = (
            f"The selected temperature is constant **T={temperature['early']:.3g}**. "
            "The tested varying schedules did not improve eligible refined validation scores; "
            "stored tau=1 is inactive, not an estimated learning rate."
        )
    else:
        temperature_note = (
            f"The selected schedule is **early={temperature['early']:.3g}, "
            f"late={temperature['late']:.3g}, tau={temperature['tau']:.3g} trials**."
        )
    text = f'''# Phase 06 — One interpretable hybrid

**Retained model: hybrid.** Next-human-action accuracy: **{metrics['accuracy']:.2%}**; complete generated-path exact match: **{metrics['trajectory_exact_match']:.2%}**. These evaluate different tasks. The primary results contain one checkpoint and seven supporting files; the requested baseline heatmaps are a separate diagnostic gallery.

## Results

| Metric | Hybrid | Reference / meaning |
|---|---:|---|
| Next-action accuracy | {metrics['accuracy']:.2%} | {metrics['actions']:,} observed actions, mazes 21–25 |
| Accuracy 95% interval | [{metrics['accuracy_low']:.2%}, {metrics['accuracy_high']:.2%}] | Participant-cluster bootstrap; fitted model fixed |
| Action NLL | {metrics['nll']:.4f} | Nats per action; lower is better |
| Whole-path exact match | {metrics['trajectory_exact_match']:.2%} | Same sequence and length as the corresponding human trial |
| Visited-state Jaccard | {metrics['trajectory_state_jaccard']:.2%} | Cell-set overlap, ignoring order and repeated visits |
| Mean capped EPL | {metrics['mean_epl']:.3f} | Human: {metrics['human_epl']:.3f} transitions |
| Goal-reaching rate | {metrics['success']:.2%} | Human: {metrics['human_success']:.2%}; distinct from prediction accuracy |
| Trial-curve EPL RMSE | {metrics['epl_curve_rmse']:.3f} | Transitions; lower is better |
| Trial-curve success MAE | {metrics['success_curve_mae']:.2%} | Lower is better |

All 90,000 generated paths contribute: 18 participants × 100 seeds × 5 mazes × 10 trials. There is no best-seed matching or successful-path filtering. Exact match compares each simulation with the single recorded human path for that participant, maze and trial.

## Model and limits

The policy combines SR values, full-map shortest-distance progress, heading, reversals, visit counts, successful-route memory and trial/step interactions through 16 shared coefficients and a legal-action softmax. Each participant retains three SR parameters fitted on mazes 1–15 and fixed during hybrid fitting: **alpha** updates SR values, **gamma** discounts successor occupancy, and **beta** scales SR-value sensitivity. Beta's effective policy contribution is `beta_p * (w_sr + w_trial_sr * t/9) / T(t)`; it is not the only determinant of choice concentration. Coefficients and parameters are in `model.json`.

**Initialization assumes the optimal open-maze SR representation and a known goal.** It is computed analytically rather than learned through a finite sequence of open-maze trials. The hybrid also receives complete maze geometry for shortest-distance features. Subsequent transition learning continues, but these assumptions do not establish that people start with equivalent knowledge.

The temperature schedule is `T(t) = late + (early - late) * exp(-t/tau)`, for `t=0..9`. {temperature_note} Temperature changes probabilities and autonomous rollouts; it does not change the top-ranked action at a fixed observed history.

Parameters are predictive descriptions, not validated psychological measurements. Phase 04's failed parameter-recovery conclusion remains; Phase 06 does not estimate Phase 05's impairment/decay parameter. Mazes 21–25 were inspected in earlier iterations, so these results are **reused exploratory evaluation**, not an untouched confirmatory test or evidence of generalization to new people.

## Training and evaluation

Mazes **1–15 train, 16–20 calibrate, 21–25 evaluate**, within the same 18 participants. Calibration screens {selection['coarse_count']} temperature settings with 20 seed cohorts, then refines {selection['refined_count']} settings with seeds 500–599. Selection minimizes `evolution_score = behavior_score + EPL curve RMSE + 10 * success curve MAE`, where `behavior_score = mean maze/trial EPL Wasserstein + 10 * maze/trial success MAE + 5 * maze occupancy TV`, subject to validation NLL ≤ constant-0.8 NLL + 0.03. These weights encode explicit matching priorities. Final simulation uses seeds 1000–1099.

Selected validation evolution score: **{chosen['evolution_score']:.3f}**; constant-0.8 reference: **{reference['evolution_score']:.3f}**. The selected checkpoint's validation EPL curve RMSE is **{chosen['epl_curve_rmse']:.3f} transitions**. Selection settings and protocol are embedded in `model.json`.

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
'''
    (phase/'README.md').write_text(text)
