"""Independent full-matrix oracle for the original human-conditioned SR protocol."""
import numpy as np
import pytest
from numba import njit
from scipy.linalg import inv

from ccm.data import GOAL, allowed_next, load_dataset
from ccm.sr_behavior import (
    _choose_action,
    _trace_update,
    behavior_action_probabilities,
    prepare_sr_behavior,
    simulate_prepared_sr_behavior,
    simulate_sr_behavior,
)


@pytest.fixture(scope='module')
def dataset():
    return load_dataset()


def full_matrix_oracle(mazes, human_paths, alpha, gamma, transition, seed, max_steps):
    """Direct source translation, with full matrices and interleaved human replay.

    The random stream follows our documented Python mapping: one uniform draw
    for explore/exploit, another only for exploration or a greedy tie. MATLAB's
    RNG/datasample stream is not claimed to match this stream.
    """
    rng = np.random.RandomState(seed)
    old_matrix = inv(np.eye(100) - gamma * transition)
    identity = np.eye(100)
    reward = identity[GOAL]
    allowed = allowed_next(mazes)
    paths = np.empty((len(mazes), 10), dtype=object)
    before_maze = []
    for maze in range(len(mazes)):
        matrix = old_matrix.copy()
        before_maze.append(matrix[:, GOAL].copy())
        epsilon = .11
        for trial in range(10):
            eligibility = np.zeros(100)
            old_eligibility = np.zeros(100)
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
            human = human_paths[maze, trial]
            for state, nxt in zip(human[:-1], human[1:]):
                old_eligibility[state] += 1
                error = identity[state] + gamma * old_matrix[nxt] - old_matrix[state]
                old_matrix = old_matrix + (alpha * old_eligibility[:, None]) * error[None, :]
                old_eligibility = (gamma * .5) * old_eligibility
    return paths, np.asarray(before_maze)


@pytest.mark.parametrize('alpha,gamma,seed', [(0., 0., 7), (.4, .8, 719), (.97, .95, 31)])
def test_projected_generator_matches_independent_full_matrix_oracle(dataset, alpha, gamma, seed):
    d = dataset
    mazes, humans = d.mazes[:3], d.trajectories[0, :3]
    prepared = prepare_sr_behavior(mazes, humans, alpha, gamma, d.train_T)
    actual = simulate_prepared_sr_behavior(prepared, seed)
    expected, before_maze = full_matrix_oracle(mazes, humans, alpha, gamma,
                                               d.train_T, seed, 45)
    np.testing.assert_array_equal(prepared.maze_values, before_maze)
    for ix in np.ndindex(actual.shape):
        np.testing.assert_array_equal(actual[ix], expected[ix])
        path = actual[ix]
        assert 1 <= len(path) - 1 <= 45
        assert GOAL not in path[:-1]
        assert path[-1] == GOAL or len(path) - 1 == 45
        for state, nxt in zip(path[:-1], path[1:]):
            assert nxt in prepared.allowed[ix[0], state]


def test_human_replay_uses_prior_mazes_only_and_includes_post_goal_states(dataset):
    d = dataset
    humans = np.empty((3, 10), dtype=object)
    for ix in np.ndindex(humans.shape):
        humans[ix] = np.array([], dtype=np.int64)
    baseline = prepare_sr_behavior(d.mazes[:3], humans, .6, .8, d.train_T)
    # Replay a valid transition to goal, departure from goal, and return.
    allowed = allowed_next(d.mazes[:3])
    neighbor = allowed[0, GOAL][allowed[0, GOAL] >= 0][0]
    humans[0, 0] = np.array([neighbor, GOAL, neighbor, GOAL])
    replayed = prepare_sr_behavior(d.mazes[:3], humans, .6, .8, d.train_T)
    np.testing.assert_array_equal(replayed.maze_values[0], baseline.maze_values[0])
    assert not np.array_equal(replayed.maze_values[1], baseline.maze_values[1])
    np.testing.assert_array_equal(replayed.maze_values[2], replayed.maze_values[1])
    humans[0, 0] = np.array([neighbor, GOAL])
    truncated = prepare_sr_behavior(d.mazes[:3], humans, .6, .8, d.train_T)
    assert not np.array_equal(replayed.maze_values[1], truncated.maze_values[1])
    first = simulate_prepared_sr_behavior(baseline, 11)
    changed = simulate_prepared_sr_behavior(replayed, 11)
    for trial in range(10):
        np.testing.assert_array_equal(first[0, trial], changed[0, trial])
    # Current/future human data never leaks into any earlier simulated maze.
    humans[2, 0] = np.array([neighbor, GOAL, neighbor])
    changed_last = prepare_sr_behavior(d.mazes[:3], humans, .6, .8, d.train_T)
    np.testing.assert_array_equal(changed_last.maze_values, truncated.maze_values)


def test_trace_order_and_current_state_reward():
    values = np.linspace(.1, 1.1, 100)
    eligibility = np.zeros(100)
    eligibility[22] = .25
    expected_values, expected_trace = values.copy(), eligibility.copy()
    alpha, gamma = .4, .8
    expected_trace[GOAL] += 1
    error = 1 + gamma * expected_values[34] - expected_values[GOAL]
    expected_values += (alpha * expected_trace) * error
    expected_trace *= gamma * .5
    _trace_update(values, eligibility, GOAL, 34, alpha, gamma)
    np.testing.assert_array_equal(values, expected_values)
    np.testing.assert_array_equal(eligibility, expected_trace)
    assert values[22] != np.linspace(.1, 1.1, 100)[22]


@njit
def sample_policy(values, neighbors, epsilon, seed, count):
    np.random.seed(seed)
    counts = np.zeros(4, dtype=np.int64)
    for _ in range(count):
        counts[_choose_action(values, neighbors, epsilon)] += 1
    return counts


def test_epsilon_greedy_probabilities_random_ties_and_exact_equality():
    values = np.zeros(100)
    neighbors = np.array([5, 6, -1, 7], dtype=np.int64)
    values[5], values[6], values[7] = 1., 1., .5
    expected = np.array([.1 / 3 + .9 / 2, .1 / 3 + .9 / 2, 0., .1 / 3])
    np.testing.assert_allclose(behavior_action_probabilities(values, neighbors, .1), expected)
    empirical = sample_policy(values, neighbors, .1, 81, 100_000) / 100_000
    np.testing.assert_allclose(empirical, expected, atol=.005, rtol=0)
    # An arbitrarily small strict advantage is not treated as a greedy tie.
    values[6] = np.nextafter(1., np.inf)
    expected = np.array([.1 / 3, .9 + .1 / 3, 0., .1 / 3])
    np.testing.assert_allclose(behavior_action_probabilities(values, neighbors, .1), expected)
    empirical = sample_policy(values, neighbors, .1, 81, 100_000) / 100_000
    np.testing.assert_allclose(empirical, expected, atol=.005, rtol=0)


def test_public_api_reproducible_and_prepared_inputs_not_mutated(dataset):
    d = dataset
    mazes, humans = d.mazes[:2], d.trajectories[0, :2]
    alpha, gamma = d.params['SR'][0]
    prepared = prepare_sr_behavior(mazes, humans, alpha, gamma, d.train_T, max_steps=8)
    untouched = prepared.maze_values.copy()
    first = simulate_prepared_sr_behavior(prepared, 123)
    direct = simulate_sr_behavior(mazes, humans, alpha, gamma, d.train_T, 123, max_steps=8)
    repeated = simulate_prepared_sr_behavior(prepared, 123)
    np.testing.assert_array_equal(prepared.maze_values, untouched)
    for ix in np.ndindex(first.shape):
        np.testing.assert_array_equal(first[ix], direct[ix])
        np.testing.assert_array_equal(first[ix], repeated[ix])
        assert len(first[ix]) <= 9


@pytest.mark.parametrize('alpha,gamma,max_steps', [(-.1, .8, 45), (.5, 1., 45),
                                                  (.5, .8, 0), (.5, .8, 1.5)])
def test_invalid_parameters_rejected(dataset, alpha, gamma, max_steps):
    d = dataset
    with pytest.raises(ValueError):
        prepare_sr_behavior(d.mazes[:1], d.trajectories[0, :1], alpha, gamma,
                             d.train_T, max_steps=max_steps)
