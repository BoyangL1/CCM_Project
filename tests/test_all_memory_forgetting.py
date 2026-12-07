"""Focused oracles for identity-directed SR and cross-trial memory forgetting.

The existing Phase 7 tests cover fitted anchors, ordinary TD learning, local
features and prior reversion. These checks target the additional operators.
"""
import json

import numpy as np
import pytest

from ccm.data import GOAL
from phase_07_cognitive_constraints import common
from phase_07_cognitive_constraints.local_features import action_features


@pytest.fixture(scope='module')
def local_context():
    context = common.prepare_context(model='hybrid')
    # One participant and short rollouts suffice for numerical regressions.
    small = dict(context)
    for key in ('parameters', 'prior', 'prior_bank', 'warm_values', 'warm_bank', 'starts'):
        small[key] = context[key][:1].copy()
    return small


def test_zero_forgetting_and_explicit_prior_reversion_preserve_original_paths(local_context):
    seeds = (17, 41)
    original = common.simulate_constraints(local_context, seeds, last_maze=17)
    for options in (
        dict(sr_forgetting=False, history_decay=0., route_decay=0.),
        dict(sr_forgetting=True),
        dict(sr_forgetting=True, history_decay=0., route_decay=0.),
    ):
        actual = common.simulate_constraints(local_context, seeds, delta=0., last_maze=17, **options)
        np.testing.assert_array_equal(actual, original)
    expected = common.simulate(local_context, 'memory_decay', .5, seeds, last_maze=17)
    explicit = common.simulate_constraints(local_context, seeds, delta=.5, last_maze=17,
        sr_forgetting=False, history_decay=0., route_decay=0.)
    np.testing.assert_array_equal(explicit, expected)


def _scripted_context():
    """Small controlled histories: success, timeout, success, empty, success."""
    matrix = np.eye(100) + np.arange(10000).reshape(100, 100) / 50000.
    matrix[GOAL] = np.eye(100)[GOAL]
    allowed = np.full((25, 100, 4), -1, dtype=np.int64)
    allowed[:, 31, 1] = 32
    allowed[:, 32, 1] = GOAL
    allowed[:, 32, 3] = 31
    starts = np.full((1, 25, 10), 32, dtype=np.int64)
    starts[:, :, 3] = GOAL
    starts[:, :, 4] = 31
    reward = np.eye(100)[GOAL]
    context = dict(model='hybrid', local_only=True, parameters=np.array([[.25, .8, 2.]]),
        # A nonzero predictive prior distinguishes identity forgetting from
        # accidentally reusing the established prior-reversion operator.
        prior=matrix[:, GOAL][None].copy(), warm_values=matrix[:, GOAL][None].copy(),
        prior_bank=reward[None, None].copy(), warm_bank=reward[None, None].copy(),
        allowed=allowed, starts=starts, distance=np.full((25, 100), np.nan),
        coefficients=np.zeros(16), temperature=np.ones(10), max_horizon=0)
    paths = [[32, GOAL], [32, 31] * 23, [32, GOAL], [GOAL], [31, 32, GOAL]]
    paths += [[32, GOAL] for _ in range(5)]
    return context, matrix, paths


def _matrix_and_count_oracle(context, initial, trial_paths, delta, forget_history):
    """Independent full-matrix TD and raw-count bookkeeping on fixed paths."""
    alpha, gamma, _ = context['parameters'][0]
    identity, matrix = np.eye(100), initial.copy()
    records = []
    for maze in (15, 16):
        history, edges = np.zeros(100), np.zeros((100, 4))
        for trial, path in enumerate(trial_paths):
            visits = np.zeros(100)
            visits[path[0]] = 1
            for step, (state, nxt) in enumerate(zip(path[:-1], path[1:])):
                records.append(dict(maze=maze, trial=trial, step=step, state=state,
                    values=matrix[:, GOAL].copy(), history=history.copy(),
                    edges=edges.copy(), visits=visits.copy()))
                matrix[state] += alpha * (identity[state] + gamma * matrix[nxt] - matrix[state])
                visits[nxt] += 1
            history += visits
            if path[-1] == GOAL:
                for state, nxt in zip(path[:-1], path[1:]):
                    action = np.flatnonzero(context['allowed'][maze, state] == nxt)[0]
                    edges[state, action] += 1
            if forget_history:
                history *= 1. - delta
                edges *= 1. - delta
            matrix = (1. - delta) * matrix + delta * identity
    return records


@pytest.mark.parametrize('delta', [.5, 1.])
@pytest.mark.parametrize('forget_history', [False, True], ids=['sr_only', 'all_memory'])
def test_trial_end_forgetting_matches_full_matrix_and_raw_count_oracle(
        delta, forget_history, monkeypatch):
    context, matrix, trial_paths = _scripted_context()
    expected = _matrix_and_count_oracle(context, matrix, trial_paths, delta, forget_history)
    records, action_to_take = [], [None]

    def observe(state, previous, trial, step, values, beta, neighbors, visits, history, edges):
        reference = expected[len(records)]
        assert (state, trial, step) == (reference['state'], reference['trial'], reference['step'])
        for name, actual in (('values', values), ('history', history), ('edges', edges), ('visits', visits)):
            np.testing.assert_allclose(actual, reference[name], atol=2e-14, rtol=1e-13)
        assert values[GOAL] == 1.
        features = action_features.py_func(state, previous, trial, step, values, beta,
                                           neighbors, visits, history, edges)
        for action, nxt in enumerate(neighbors):
            if nxt >= 0:
                # Forget raw counts before feature conversion, never scaled logs.
                assert features[action, 5] == np.log1p(reference['visits'][nxt])
                assert features[action, 6] == np.log1p(reference['history'][nxt])
                assert features[action, 7] == np.log1p(reference['edges'][state, action])
        action_to_take[0] = 3 if trial == 1 and state == 32 else 1
        records.append(reference)
        return features

    def scripted_policy(_features, _neighbors, _coefficients, _temperature):
        probabilities = np.zeros(4)
        probabilities[action_to_take[0]] = 1.
        return probabilities

    def forbidden_full_map(*_args):
        pytest.fail('The forgetting experiment must use only local features')

    # Inspect the real simulator's chronological state at every policy read;
    # use deterministic actions so success/timeout/empty cases cannot disappear.
    monkeypatch.setattr(common, '_simulate', common._simulate.py_func)
    monkeypatch.setattr(common, 'local_action_features', observe)
    monkeypatch.setattr(common, 'policy_step', scripted_policy)
    monkeypatch.setattr(common, 'action_features', forbidden_full_map)
    rate = delta if forget_history else 0.
    actual = common.simulate_constraints(context, [19], delta=delta, last_maze=17,
        sr_forgetting=True, history_decay=rate, route_decay=rate)
    assert len(records) == len(expected)
    for maze in range(2):
        for trial, path in enumerate(trial_paths):
            np.testing.assert_array_equal(actual[0, 0, maze, trial, :len(path)], path)
            assert np.all(actual[0, 0, maze, trial, len(path):] == -1)
    # The timeout adds all 46 visited states, adds no successful edges, and
    # still weakens the successful edge from the preceding trial.
    after_failure = next(r for r in records if (r['maze'], r['trial'], r['step']) == (15, 2, 0))
    q = 1. - delta if forget_history else 1.
    assert after_failure['history'][32] == (q + 23) * q
    assert after_failure['history'][31] == 23 * q
    assert after_failure['edges'][32, 1] == q * q
    # An empty goal-start trial still adds its start visit and applies forgetting.
    after_empty = next(r for r in records if (r['maze'], r['trial'], r['step']) == (15, 4, 0))
    assert after_empty['edges'][32, 1] == (q ** 2 + 1) * q ** 2
    reset = next(r for r in records if (r['maze'], r['trial'], r['step']) == (16, 0, 0))
    np.testing.assert_array_equal(reset['history'], np.zeros(100))
    np.testing.assert_array_equal(reset['edges'], np.zeros((100, 4)))
    # Within-trial counts stay intact even when inter-trial memory is erased.
    end_of_timeout = next(r for r in records if (r['maze'], r['trial'], r['step']) == (15, 1, 44))
    assert end_of_timeout['visits'][32] == 23
    assert end_of_timeout['visits'][31] == 22


def test_new_forgetting_preserves_frozen_inputs_and_ignores_layout(local_context):
    keys = ('parameters', 'prior', 'prior_bank', 'warm_values', 'warm_bank', 'starts',
            'allowed', 'coefficients', 'temperature')
    before = {key: local_context[key].copy() for key in keys}
    files = [common.ROOT / 'phase_06_behavior/results/model.json',
             common.ROOT / 'phase_06_behavior/results/sr_parameters.csv',
             common.PHASE / 'hybrid/results/map_information_model.json',
             common.PHASE / 'hybrid/results/summary.csv']
    hashes = {path: common.digest(path) for path in files}
    poisoned = dict(local_context, distance=np.full(local_context['distance'].shape, np.nan),
                    optimal=np.full(local_context['optimal'].shape, np.nan))
    seeds = (17, 41)
    for rate in (0., .5):
        options = dict(delta=.5, sr_forgetting=True, history_decay=rate, route_decay=rate, last_maze=17)
        original = common.simulate_constraints(local_context, seeds, **options)
        altered = common.simulate_constraints(poisoned, seeds, **options)
        reversed_seeds = common.simulate_constraints(local_context, seeds[::-1], **options)
        np.testing.assert_array_equal(altered, original)
        np.testing.assert_array_equal(reversed_seeds, original[:, ::-1])
    for key in keys:
        np.testing.assert_array_equal(local_context[key], before[key])
    assert {path: common.digest(path) for path in files} == hashes
    phase6 = json.loads(files[0].read_text())
    np.testing.assert_array_equal(local_context['parameters'], np.asarray(phase6['parameters'])[:1])
    assert local_context['local_only'] is True
    np.testing.assert_array_equal(local_context['coefficients'][[1, 9, 10, 11, 14]], np.zeros(5))


def test_forgetting_operator_flag_and_rates_are_validated(local_context):
    for flag in ('identity', 1, None):
        with pytest.raises((TypeError, ValueError)):
            common.simulate_constraints(local_context, [17], sr_forgetting=flag)
    for key in ('history_decay', 'route_decay'):
        for rate in (-.1, 1.1, np.nan):
            with pytest.raises(ValueError):
                common.simulate_constraints(local_context, [17], **{key: rate})
