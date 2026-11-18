"""Checks of chronological prediction, matched recovery and declared criteria."""
from dataclasses import replace
import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from ccm.data import GOAL, ROOT, allowed_next, load_dataset
from ccm.sr import initial_representation
from phase_04_5_inverse_temperature.src import experiment as exp


@pytest.fixture(scope='module')
def data():
    with threadpool_limits(limits=1):
        yield load_dataset()


def test_heldout_score_uses_training_memory_and_scores_before_updates(data):
    paths, mazes = data.trajectories[0, :3], data.mazes[:3]
    allowed = allowed_next(mazes)
    fit = dict(alpha=.43, gamma=.81, beta=5.)
    matrix = initial_representation(fit['gamma'], data.train_T)
    expected = 0.
    for maze, trial in np.ndindex(paths.shape):
        for state, nxt in zip(paths[maze, trial][:-1], paths[maze, trial][1:]):
            neighbors = allowed[maze, state]
            neighbors = neighbors[neighbors >= 0]
            if maze >= 2:
                expected += (fit['beta'] * matrix[nxt, GOAL]
                             - logsumexp(fit['beta'] * matrix[neighbors, GOAL]))
            indicator = np.zeros(100)
            indicator[state] = 1.
            matrix[state] += fit['alpha'] * (
                indicator + fit['gamma'] * matrix[nxt] - matrix[state])
            if nxt == GOAL:
                break
    actual = exp.heldout_score(paths, mazes, data.train_T, fit, allowed, split=2)
    assert actual == pytest.approx(expected, abs=1e-10)
    cold = exp.heldout_score(paths[2:], mazes[2:], data.train_T, fit, allowed[2:], split=0)
    assert abs(actual - cold) > .01


def test_train_fit_inputs_exclude_future_trajectories_and_published_parameters(data, monkeypatch):
    calls = []

    def fitting_spy(packed, allowed, transition, *, free_beta=True, extra_starts=()):
        calls.append((tuple(x.copy() for x in packed), allowed.copy(), extra_starts))
        return dict(alpha=.43, gamma=.81, beta=5. if free_beta else 1.,
                    nll=90. if free_beta else 100.)

    monkeypatch.setattr(exp, 'fit_sr', fitting_spy)
    monkeypatch.setattr(exp, 'DATA', data)
    monkeypatch.setattr(exp, 'ALLOWED', allowed_next(data.mazes))
    original = exp.human_job((1, 'train'))
    modified_paths = data.trajectories.copy()
    modified_paths[0, 20:] = data.trajectories[1, 20:]
    modified_params = dict(data.params)
    modified_params['SR'] = data.params['SR'].copy()
    modified_params['SR'][0] = [.123, .456]
    monkeypatch.setattr(exp, 'DATA', replace(data, trajectories=modified_paths, params=modified_params))
    changed = exp.human_job((1, 'train'))
    assert original['n_trials'] == changed['n_trials'] == 200
    assert original['n_actions'] == changed['n_actions']
    for first, second in zip(calls[:2], calls[2:]):
        for a, b in zip(first[0], second[0]):
            np.testing.assert_array_equal(a, b)
        assert np.max(first[0][2]) == 19
        np.testing.assert_array_equal(first[1], second[1])
        assert first[2] == second[2]
    assert calls[0][2] == ()
    assert calls[1][2] == ((.43, .81, 1.),)
    assert original['heldout_free_ll'] != changed['heldout_free_ll']
    calls.clear()
    exp.human_job((1, 'full'))
    assert calls[0][2] == ((.123, .456),)


def test_beta_one_recovery_matches_archived_phase04_paths_and_control(data, monkeypatch):
    calls = []

    def fitting_spy(packed, allowed, transition, *, free_beta=True, extra_starts=()):
        calls.append((free_beta, extra_starts))
        return dict(alpha=.61, gamma=.79, beta=1., nll=0.)

    monkeypatch.setattr(exp, 'fit_sr', fitting_spy)
    monkeypatch.setattr(exp, 'DATA', data)
    monkeypatch.setattr(exp, 'ALLOWED', allowed_next(data.mazes))
    actual = exp.recovery_job((.4, .8, 1., 0))
    with np.load(ROOT / 'phase_04_recovery/results/synthetic_trajectories.npz') as archive:
        index = np.flatnonzero(np.all(archive['alpha_gamma_seed'] == [.4, .8, 0], axis=1))[0]
        states = archive['states'][index].astype('<i2')
        lengths = archive['lengths'][index].astype('<i2')
    expected_hash = hashlib.sha256(states.tobytes() + lengths.tobytes()).hexdigest()
    assert actual['trajectory_sha256'] == expected_hash
    assert actual['beta1_paths_match_phase04'] is True
    assert actual['n_actions'] == int((lengths - 1).sum())
    assert calls == [(False, ()), (True, ((.61, .79, 1.),))]
    stored = pd.read_csv(ROOT / 'phase_04_recovery/results/sr_parameter_recovery.csv')
    reference = stored[(stored.alpha_true == .4) & (stored.gamma_true == .8) & (stored.seed == 0)].iloc[0]
    assert actual['nll_true'] == pytest.approx(reference.nll_true, abs=1e-9)


@pytest.mark.parametrize('field,value,passes', [
    ('free_alpha', .45, True),
    ('free_alpha', .55, False),
    ('free_gamma', .86, False),
    ('free_beta', 8., False),
    ('free_converged', False, False),
])
def test_recovery_criteria_use_rmse_log_beta_and_convergence(field, value, passes):
    row = dict(alpha_true=.4, gamma_true=.8, beta_true=5.,
               free_alpha=.4, free_gamma=.8, free_beta=5., free_converged=True,
               success_rate=.3, free_boundary_alpha=False,
               free_boundary_gamma=False, free_boundary_beta=False)
    row[field] = value
    summary = exp.recovery_summary(pd.DataFrame([row, row])).iloc[0]
    assert bool(summary.passes_practical_thresholds) is passes
    assert summary.alpha_rmse == pytest.approx(abs(row['free_alpha'] - .4))
    assert summary.gamma_rmse == pytest.approx(abs(row['free_gamma'] - .8))
    assert summary.log_beta_rmse == pytest.approx(abs(np.log(row['free_beta'] / 5.)))


def test_failed_rerun_preserves_published_protocol_and_results(tmp_path, monkeypatch):
    from phase_04_5_inverse_temperature.src import run
    from scripts import run_all
    destination = tmp_path / 'phase'
    (destination / 'results').mkdir(parents=True)
    old = destination / 'results/protocol.json'
    old.write_text('{"previous": true}\n')
    table = destination / 'results/human_fits.csv'
    table.write_text('previous,result\n1,2\n')
    before = old.read_bytes(), table.read_bytes()
    stage = tmp_path / 'pending'
    stage.mkdir()
    monkeypatch.setattr(run, 'PHASE', destination)
    monkeypatch.setattr(run_all, 'check_prerequisites', lambda phase: None)
    monkeypatch.setattr(exp, 'input_provenance', lambda: {})
    monkeypatch.setattr(exp, 'initialize_worker', lambda: None)
    monkeypatch.setattr(exp, 'numerical_checks', lambda: {})

    def fail_before_fitting(**kwargs):
        raise RuntimeError('deliberate execution failure')

    monkeypatch.setattr(run, 'ProcessPoolExecutor', fail_before_fitting)
    with pytest.raises(RuntimeError, match='deliberate execution failure'):
        run.execute(SimpleNamespace(seeds=10, workers=1), stage)
    assert (old.read_bytes(), table.read_bytes()) == before
    assert (stage / 'protocol.json').exists()
