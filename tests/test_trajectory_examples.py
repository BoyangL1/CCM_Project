"""Source-faithful examples and autonomous, parameter-matched rollouts."""
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from ccm.data import ROOT, allowed_next, load_dataset
from ccm.sr import simulate_sr
from ccm.sr_beta import simulate_sr_beta
from phase_04_5_inverse_temperature.src.trajectory_examples import (
    CASES, MAX_STEPS, build_examples, check_path, first_goal_prefix,
)


@pytest.fixture(scope='module')
def built():
    with threadpool_limits(limits=1):
        data = load_dataset()
        fits = pd.read_csv(ROOT / 'phase_04_5_inverse_temperature/results/human_fits.csv',
                           float_precision='round_trip')
        examples, table, matched = build_examples(data, fits, n_seeds=2)
        yield data, fits, examples, table, matched


def test_human_panels_preserve_the_actual_records_and_failure(built):
    data, _, examples, table, matched = built
    assert len(examples) == 6 and len(table) == 18
    assert matched == len(CASES) * 250
    for example in examples:
        p, m, t = (example[key] - 1 for key in ('participant', 'maze', 'trial'))
        raw = data.trajectories[p, m, t]
        # The selected source records have no post-goal continuation.
        np.testing.assert_array_equal(example['paths']['human'], raw)
        source = example['outcomes']['human']
        assert source['source_success'] == data.success[p, m, t]
        assert source['steps'] == len(raw) - 1
    failed = next(x for x in examples if (x['participant'], x['maze'], x['trial']) == (1, 1, 1))
    assert failed['outcomes']['human'] == dict(steps=42, reached_goal=False, source_success=0)


def test_models_use_published_original_parameters_and_new_full_data_fits(built):
    data, fits, examples, table, _ = built
    full = fits[fits.fit_scope == 'full'].set_index('participant')
    for example in examples:
        p = example['participant']
        expected = (*data.params['SR'][p - 1], 1.)
        assert tuple(example['parameters']['original'].values()) == expected
        fitted = full.loc[p]
        assert tuple(example['parameters']['free'].values()) == (
            fitted.free_alpha, fitted.free_gamma, fitted.free_beta)
        original = table[(table.participant == p) & (table.model == 'original')]
        np.testing.assert_array_equal(original.alpha, np.repeat(expected[0], 2))
        np.testing.assert_array_equal(original.gamma, np.repeat(expected[1], 2))
        assert (original.beta == 1.).all()
    # Participant 1 distinguishes the published estimate from the refitted one.
    assert data.params['SR'][0, 0] != full.loc[1, 'fixed_alpha']


def test_sampled_paths_and_two_seed_summaries_match_full_session_generators(built):
    data, _, examples, table, _ = built
    allowed = allowed_next(data.mazes)
    for participant, maze in CASES:
        selected = [x for x in examples if x['participant'] == participant]
        for model in ('original', 'free'):
            parameters = selected[0]['parameters'][model]
            samples = []
            for seed in range(2):
                if model == 'original':
                    paths = simulate_sr(data.mazes, parameters['alpha'], parameters['gamma'],
                                        data.train_T, seed, allowed=allowed)
                else:
                    paths = simulate_sr_beta(data.mazes, *parameters.values(), data.train_T,
                                             seed, allowed=allowed)
                samples.append(paths)
            for example in selected:
                trial = example['trial']
                path = np.asarray(example['paths'][model])
                np.testing.assert_array_equal(path, samples[0][maze - 1, trial - 1])
                assert path[0] == example['paths']['human'][0]
                assert data.goal not in path[:-1]
                assert len(path) <= MAX_STEPS + 1
                for state, nxt in zip(path[:-1], path[1:]):
                    assert nxt in allowed[maze - 1, state]
                row = table[(table.participant == participant) & (table.trial == trial)
                            & (table.model == model)].iloc[0]
                seed_paths = [x[maze - 1, trial - 1] for x in samples]
                assert row.seed_count == 2 and row.display_seed == 0
                assert row.seed_goal_rate == np.mean([x[-1] == data.goal for x in seed_paths])
                assert row.seed_mean_steps == np.mean([len(x) - 1 for x in seed_paths])


@pytest.mark.parametrize('problem,match', [
    ('wrong_start', 'share the recorded start'),
    ('illegal_transition', 'Non-cardinal or blocked'),
    ('post_goal', 'beyond its first goal'),
    ('premature_stop', 'stopping or step-cap'),
])
def test_path_validation_rejects_invalid_displayed_trajectories(built, problem, match):
    data, _, _, _, _ = built
    maze = data.mazes[0]
    allowed = allowed_next(maze)[0]
    path = data.trajectories[0, 0, 0].copy()
    start = int(path[0])
    simulated = False
    if problem == 'wrong_start':
        start = int(path[1])
    elif problem == 'illegal_transition':
        path = np.array([start, start])
    elif problem == 'post_goal':
        start = data.goal
        neighbor = int(allowed[start][allowed[start] >= 0][0])
        path = np.array([start, neighbor])
    else:
        simulated = True  # Recorded failure stops at 42, not the simulator's45.
    with pytest.raises(AssertionError, match=match):
        check_path(path, maze, start, data.goal, allowed, simulated=simulated)


def test_first_goal_display_does_not_rewrite_source_paths():
    source = np.array([13, 23, 33, 43, 33])
    before = source.copy()
    np.testing.assert_array_equal(first_goal_prefix(source, 33), [13, 23, 33])
    np.testing.assert_array_equal(source, before)
    failure = np.array([13, 23, 13])
    np.testing.assert_array_equal(first_goal_prefix(failure, 33), failure)
