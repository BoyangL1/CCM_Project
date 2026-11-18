"""Independent numerical checks for the free-temperature likelihood SR."""
import numpy as np
import pytest
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from ccm.data import GOAL, allowed_next, load_dataset
from ccm.sr import (initial_representation, pack_trajectories, simulate_sr,
                    sr_likelihood, sr_objective)
from ccm.sr_beta import simulate_sr_beta, sr_beta_likelihood, sr_beta_objective


@pytest.fixture(scope='module')
def data():
    with threadpool_limits(limits=1):
        yield load_dataset()


@pytest.mark.parametrize('beta', [0., 1., 5., 20.])
def test_independent_full_matrix_likelihood(data, beta):
    mazes = data.mazes[:2]
    paths = data.trajectories[0, :2]
    allowed = allowed_next(mazes)
    alpha, gamma = .43, .82
    matrix = initial_representation(gamma, data.train_T)
    result = sr_beta_likelihood(paths, mazes, alpha, gamma, beta, data.train_T, allowed)
    for maze, trial in np.ndindex(paths.shape):
        expected = [0.]
        for state, nxt in zip(paths[maze, trial][:-1], paths[maze, trial][1:]):
            neighbors = allowed[maze, state]
            neighbors = neighbors[neighbors >= 0]
            logits = beta * matrix[neighbors, GOAL]
            expected.append(beta * matrix[nxt, GOAL] - logsumexp(logits))
            indicator = np.zeros(100)
            indicator[state] = 1.
            matrix[state] += alpha * (indicator + gamma * matrix[nxt] - matrix[state])
            if nxt == GOAL:
                break
        np.testing.assert_allclose(result.step_ll[maze, trial], expected, atol=1e-12, rtol=1e-12)
    objective, _ = sr_beta_objective([alpha, gamma, beta], pack_trajectories(paths), allowed, data.train_T)
    assert objective == pytest.approx(-result.total_ll, abs=1e-9)


@pytest.mark.parametrize('params', [[.23, .68, .2], [.62, .84, 5.], [.91, .94, 20.]])
def test_gradient_against_central_differences(data, params):
    packed = pack_trajectories(data.trajectories[0, :2])
    allowed = allowed_next(data.mazes[:2])
    params = np.asarray(params)
    _, analytic = sr_beta_objective(params, packed, allowed, data.train_T)
    numeric = np.empty(3)
    for j in range(3):
        step = np.zeros(3)
        step[j] = 1e-5 if j == 2 else 1e-6
        plus = sr_beta_objective(params + step, packed, allowed, data.train_T)[0]
        minus = sr_beta_objective(params - step, packed, allowed, data.train_T)[0]
        numeric[j] = (plus - minus) / (2 * step[j])
    np.testing.assert_allclose(analytic, numeric, atol=3e-5, rtol=2e-6)
    logstep = 1e-5
    plus, minus = params.copy(), params.copy()
    plus[2] *= np.exp(logstep)
    minus[2] *= np.exp(-logstep)
    log_numeric = (sr_beta_objective(plus, packed, allowed, data.train_T)[0]
                   - sr_beta_objective(minus, packed, allowed, data.train_T)[0]) / (2 * logstep)
    assert analytic[2] * params[2] == pytest.approx(log_numeric, abs=3e-5, rel=2e-6)


def test_beta_one_matches_original_score_gradient_and_seeded_paths(data):
    allowed = allowed_next(data.mazes)
    for participant in range(18):
        alpha, gamma = data.params['SR'][participant]
        paths = data.trajectories[participant]
        original = sr_likelihood(paths, data.mazes, alpha, gamma, data.train_T, allowed)
        extended = sr_beta_likelihood(paths, data.mazes, alpha, gamma, 1., data.train_T, allowed)
        np.testing.assert_array_equal(extended.trial_ll, original.trial_ll)
        packed = pack_trajectories(paths)
        old_nll, old_gradient = sr_objective([alpha, gamma], packed, allowed, data.train_T)
        nll, gradient = sr_beta_objective([alpha, gamma, 1.], packed, allowed, data.train_T)
        assert nll == old_nll
        np.testing.assert_array_equal(gradient[:2], old_gradient)
    for seed in [0, 19]:
        old = simulate_sr(data.mazes, .4, .8, data.train_T, seed, allowed=allowed)
        new = simulate_sr_beta(data.mazes, .4, .8, 1., data.train_T, seed, allowed=allowed)
        for index in np.ndindex(old.shape):
            np.testing.assert_array_equal(new[index], old[index])


def test_beta_zero_uniform_and_independent_of_learning_parameters(data):
    allowed = allowed_next(data.mazes[:2])
    paths = data.trajectories[0, :2]
    packed = pack_trajectories(paths)
    expected = sum(np.log(np.sum(allowed[maze, state] >= 0))
                   for state, maze in zip(packed[0], packed[2]))
    for alpha, gamma in [(.1, .4), (.9, .95)]:
        value, gradient = sr_beta_objective([alpha, gamma, 0.], packed, allowed, data.train_T)
        assert value == pytest.approx(expected, abs=1e-10)
        np.testing.assert_array_equal(gradient[:2], [0., 0.])
    first = simulate_sr_beta(data.mazes[:2], .1, .4, 0., data.train_T, 382, allowed=allowed)
    second = simulate_sr_beta(data.mazes[:2], .9, .95, 0., data.train_T, 382, allowed=allowed)
    for index in np.ndindex(first.shape):
        np.testing.assert_array_equal(first[index], second[index])


@pytest.mark.parametrize('beta', [5., 20.])
def test_generator_matches_full_matrix_and_is_repeatable(data, beta):
    mazes = data.mazes[:2]
    allowed = allowed_next(mazes)
    alpha, gamma, seed = .4, .8, 719
    first = simulate_sr_beta(mazes, alpha, gamma, beta, data.train_T, seed, allowed=allowed)
    second = simulate_sr_beta(mazes, alpha, gamma, beta, data.train_T, seed, allowed=allowed)
    rng = np.random.RandomState(seed)
    matrix = initial_representation(gamma, data.train_T)
    for maze, trial in np.ndindex(first.shape):
        state = int(np.flatnonzero(mazes[maze].ravel() == trial + 1)[0])
        expected = [state]
        for _ in range(45):
            neighbors = allowed[maze, state]
            neighbors = neighbors[neighbors >= 0]
            logits = beta * matrix[neighbors, GOAL]
            probabilities = np.exp(logits - logsumexp(logits))
            nxt = int(neighbors[np.searchsorted(np.cumsum(probabilities), rng.random_sample())])
            indicator = np.zeros(100)
            indicator[state] = 1.
            matrix[state] += alpha * (indicator + gamma * matrix[nxt] - matrix[state])
            expected.append(nxt)
            state = nxt
            if state == GOAL:
                break
        np.testing.assert_array_equal(first[maze, trial], expected)
        np.testing.assert_array_equal(first[maze, trial], second[maze, trial])
        assert GOAL not in first[maze, trial][:-1]
        for state, nxt in zip(first[maze, trial][:-1], first[maze, trial][1:]):
            assert nxt in allowed[maze, state]


@pytest.mark.parametrize('beta', [-1., np.nan, np.inf])
def test_invalid_beta_rejected_by_all_interfaces(data, beta):
    paths = data.trajectories[0, :1]
    allowed = allowed_next(data.mazes[:1])
    with pytest.raises(ValueError):
        sr_beta_likelihood(paths, data.mazes[:1], .4, .8, beta, data.train_T, allowed)
    with pytest.raises(ValueError):
        sr_beta_objective([.4, .8, beta], pack_trajectories(paths), allowed, data.train_T)
    with pytest.raises(ValueError):
        simulate_sr_beta(data.mazes[:1], .4, .8, beta, data.train_T, 0, allowed=allowed)
