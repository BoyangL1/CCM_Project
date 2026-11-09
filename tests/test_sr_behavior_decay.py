"""Independent two-memory matrix oracle and exact delta-zero regression."""
import numpy as np
import pytest
from numba import njit
from scipy.linalg import inv
from threadpoolctl import threadpool_limits

from ccm.data import GOAL, allowed_next, load_dataset
from ccm.sr_behavior import prepare_sr_behavior, simulate_prepared_sr_behavior
from ccm.sr_behavior_decay import (
    _decay_values,
    _human_maze_values_decay,
    _simulate_behavior_decay,
    prepare_sr_behavior_decay,
    simulate_prepared_sr_behavior_decay,
    simulate_prepared_sr_behavior_decay_padded,
)


@pytest.fixture(scope='module')
def dataset():
    return load_dataset()


def full_matrix_oracle(mazes, humans, alpha, gamma, transition, seed, delta, max_steps):
    """Full 100x100 simulated/human memories, with interleaved human replay."""
    rng = np.random.RandomState(seed)
    initial = inv(np.eye(100) - gamma * transition)
    old_matrix = initial.copy()
    identity = np.eye(100)
    reward = identity[GOAL]
    allowed = allowed_next(mazes)
    paths = np.empty((len(mazes), 10), dtype=object)
    before_maze, after_maze, before_trial = [], [], []
    for maze in range(len(mazes)):
        matrix = old_matrix.copy()
        before_maze.append(matrix[:, GOAL].copy())
        epsilon = .11
        for trial in range(10):
            before_trial.append(matrix[:, GOAL].copy())
            eligibility, old_eligibility = np.zeros(100), np.zeros(100)
            epsilon -= .01
            state = int(np.flatnonzero(mazes[maze].ravel() == trial + 1)[0])
            path = [state]
            for _ in range(max_steps):
                values = matrix @ reward
                legal = np.flatnonzero(allowed[maze, state] >= 0)
                if rng.random_sample() < 1 - epsilon:
                    next_values = values[allowed[maze, state, legal]]
                    candidates = legal[next_values == next_values.max()]
                    action = candidates[0] if len(candidates) == 1 else candidates[
                        int(rng.random_sample() * len(candidates))]
                else:
                    action = legal[int(rng.random_sample() * len(legal))]
                nxt = allowed[maze, state, action]
                eligibility[state] += 1
                error = identity[state] + gamma * matrix[nxt] - matrix[state]
                matrix = matrix + (alpha * eligibility[:, None]) * error[None, :]
                eligibility = (gamma * .5) * eligibility
                path.append(nxt)
                state = nxt
                if state == GOAL:
                    break
            paths[maze, trial] = np.asarray(path, dtype=np.int64)
            if delta:
                matrix = (1-delta)*matrix + delta*initial
            human = humans[maze, trial]
            for state, nxt in zip(human[:-1], human[1:]):
                old_eligibility[state] += 1
                error = identity[state] + gamma*old_matrix[nxt] - old_matrix[state]
                old_matrix = old_matrix + (alpha*old_eligibility[:, None])*error[None, :]
                old_eligibility = (gamma*.5)*old_eligibility
            if delta:
                old_matrix = (1-delta)*old_matrix + delta*initial
        after_maze.append(matrix[:, GOAL].copy())
    return (paths, np.asarray(before_maze), np.asarray(after_maze), old_matrix[:, GOAL],
            np.asarray(before_trial))


def pack(humans):
    paths = [np.asarray(path, dtype=np.int64).ravel() for path in humans.flat]
    return np.concatenate(paths), np.r_[0, np.cumsum([len(path) for path in paths])].astype(np.int64)


def test_delta_zero_exact_for_all_published_human_parameters(dataset):
    d = dataset
    allowed = allowed_next(d.mazes)
    with threadpool_limits(limits=1):
        for participant, (alpha, gamma) in enumerate(d.params['SR']):
            original = prepare_sr_behavior(d.mazes, d.trajectories[participant], alpha, gamma,
                                             d.train_T, allowed=allowed)
            extended = prepare_sr_behavior_decay(d.mazes, d.trajectories[participant], alpha, gamma,
                                                   d.train_T, 0., allowed=allowed)
            np.testing.assert_array_equal(extended.maze_values, original.maze_values)
            for seed in (0, 17, 101):
                expected = simulate_prepared_sr_behavior(original, seed)
                actual = simulate_prepared_sr_behavior_decay(extended, seed)
                for ix in np.ndindex(expected.shape):
                    np.testing.assert_array_equal(actual[ix], expected[ix])


@pytest.mark.parametrize('delta', [.25, 1.])
def test_positive_decay_matches_full_matrix_both_memories_and_paths(dataset, delta):
    d = dataset
    mazes, humans = d.mazes[:3], d.trajectories[0, :3]
    alpha, gamma, seed = .4, .8, 718
    with threadpool_limits(limits=1):
        prepared = prepare_sr_behavior_decay(mazes, humans, alpha, gamma, d.train_T, delta)
        expected, before_maze, after_maze, final_human, before_trial = full_matrix_oracle(
            mazes, humans, alpha, gamma, d.train_T, seed, delta, 45)
        paths, lengths, final_simulated = _simulate_behavior_decay(
            alpha, gamma, delta, seed, prepared.maze_values, prepared.initial_values,
            prepared.allowed, prepared.starts, 45)
        actual_maze, actual_final_human = _human_maze_values_decay(
            alpha, gamma, delta, prepared.initial_values, *pack(humans), len(mazes))
    np.testing.assert_array_equal(prepared.maze_values, before_maze)
    np.testing.assert_array_equal(actual_maze, before_maze)
    np.testing.assert_array_equal(final_simulated, after_maze)
    np.testing.assert_array_equal(actual_final_human, final_human)
    for ix in np.ndindex(lengths.shape):
        path = paths[ix][:lengths[ix]+1]
        np.testing.assert_array_equal(path, expected[ix])
        assert GOAL not in path[:-1]
        assert path[-1] == GOAL or lengths[ix] == 45
        for state, nxt in zip(path[:-1], path[1:]):
            assert nxt in prepared.allowed[ix[0], state]
    if delta == 1.:
        # Checks that last-trial decay is applied immediately, not deferred.
        for values in final_simulated:
            np.testing.assert_array_equal(values, prepared.initial_values)
        np.testing.assert_array_equal(actual_final_human, prepared.initial_values)
        for values in before_trial:
            np.testing.assert_array_equal(values, prepared.initial_values)
    else:
        assert not np.array_equal(prepared.maze_values[1], prepared.initial_values)


def test_decay_after_timeout_empty_human_trials_and_no_future_leakage(dataset):
    d = dataset
    humans = np.empty((3, 10), dtype=object)
    for ix in np.ndindex(humans.shape):
        humans[ix] = np.array([], dtype=np.int64)
    # One incomplete path away from goal followed by empty trials still has
    # ten decays. Reverse an observed legal move to ensure a nonzero TD error.
    humans[0, 0] = d.trajectories[0, 0, 0][:2][::-1].copy()
    with threadpool_limits(limits=1):
        baseline = prepare_sr_behavior(d.mazes[:3], humans, .6, .8, d.train_T, max_steps=1)
        decayed = prepare_sr_behavior_decay(d.mazes[:3], humans, .6, .8, d.train_T, .25,
                                             max_steps=1)
    initial = decayed.initial_values
    expected = initial + (.75**10)*(baseline.maze_values[1]-initial)
    np.testing.assert_allclose(decayed.maze_values[1], expected, atol=2e-15, rtol=0)
    expected = initial + (.75**20)*(baseline.maze_values[1]-initial)
    np.testing.assert_allclose(decayed.maze_values[2], expected, atol=2e-15, rtol=0)
    assert not np.array_equal(decayed.maze_values[1], baseline.maze_values[1])
    # Last human maze cannot alter any simulated maze initializer.
    humans[2, 0] = np.array([32, 33, 32, 33], dtype=np.int64)
    with threadpool_limits(limits=1):
        altered = prepare_sr_behavior_decay(d.mazes[:3], humans, .6, .8, d.train_T, .25,
                                             max_steps=1)
    np.testing.assert_array_equal(altered.maze_values, decayed.maze_values)
    first = simulate_prepared_sr_behavior(baseline, 72)
    changed = simulate_prepared_sr_behavior_decay(decayed, 72)
    np.testing.assert_array_equal(first[0, 0], changed[0, 0])
    assert len(changed[0, 0]) == 2
    assert changed[0, 0][-1] != GOAL  # This trial times out, so its decay matters.
    # Full matrix oracle at cap=1 verifies decay after timeout, not only success.
    expected_paths, _, expected_final, _, _ = full_matrix_oracle(
        d.mazes[:3], humans, .6, .8, d.train_T, 72, .25, 1)
    _, _, final_values = _simulate_behavior_decay(
        .6, .8, .25, 72, altered.maze_values, altered.initial_values,
        altered.allowed, altered.starts, 1)
    np.testing.assert_array_equal(final_values, expected_final)
    for ix in np.ndindex(changed.shape):
        np.testing.assert_array_equal(changed[ix], expected_paths[ix])


@njit
def random_draw_after_decay(delta):
    np.random.seed(93)
    values = np.arange(100, dtype=np.float64)
    initial = values*.2
    _decay_values(values, initial, delta)
    return np.random.random()


def test_decay_itself_consumes_no_random_numbers_and_zero_is_noop():
    expected = np.random.RandomState(93).random_sample()
    for delta in (0., .25, 1.):
        assert random_draw_after_decay(delta) == expected
    values = np.linspace(-1., 1., 100)
    untouched = values.copy()
    _decay_values(values, values*.2, 0.)
    np.testing.assert_array_equal(values, untouched)


def test_first_trial_unchanged_padded_api_and_source_inputs_not_mutated(dataset):
    d = dataset
    humans = d.trajectories[0, :3]
    copies = [path.copy() for path in humans.flat]
    mazes_copy, transition_copy = d.mazes[:3].copy(), d.train_T.copy()
    allowed = allowed_next(d.mazes[:3])
    allowed_copy = allowed.copy()
    with threadpool_limits(limits=1):
        original = prepare_sr_behavior(d.mazes[:3], humans, .95, .9, d.train_T, allowed=allowed)
        extended = prepare_sr_behavior_decay(d.mazes[:3], humans, .95, .9, d.train_T, .75,
                                               allowed=allowed)
    initial_copy, maze_values_copy = extended.initial_values.copy(), extended.maze_values.copy()
    expected = simulate_prepared_sr_behavior(original, 18)
    changed = simulate_prepared_sr_behavior_decay(extended, 18)
    padded, lengths = simulate_prepared_sr_behavior_decay_padded(extended, 18)
    np.testing.assert_array_equal(changed[0, 0], expected[0, 0])
    assert any(not np.array_equal(a, b) for a, b in zip(expected.flat, changed.flat))
    for ix in np.ndindex(changed.shape):
        np.testing.assert_array_equal(padded[ix][:lengths[ix]+1], changed[ix])
        assert np.all(padded[ix][lengths[ix]+1:] == -1)
    np.testing.assert_array_equal(extended.initial_values, initial_copy)
    np.testing.assert_array_equal(extended.maze_values, maze_values_copy)
    np.testing.assert_array_equal(d.mazes[:3], mazes_copy)
    np.testing.assert_array_equal(d.train_T, transition_copy)
    np.testing.assert_array_equal(allowed, allowed_copy)
    for actual, saved in zip(humans.flat, copies):
        np.testing.assert_array_equal(actual, saved)


@pytest.mark.parametrize('delta', [-.1, 1.1, np.nan, np.inf])
def test_invalid_delta_rejected(dataset, delta):
    d = dataset
    with pytest.raises(ValueError, match='delta'):
        prepare_sr_behavior_decay(d.mazes[:1], d.trajectories[0, :1], .4, .8, d.train_T, delta)
