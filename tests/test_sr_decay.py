"""Independent numerical validation of the single post-trial decay rule."""
import numpy as np
import pytest
from threadpoolctl import threadpool_limits
from ccm.data import allowed_next, load_dataset
from ccm.sr import initial_representation, initial_values, simulate_sr
from ccm.sr_decay import _simulate_decay, simulate_sr_decay


def starts_for(mazes):
    return np.array([[np.flatnonzero(maze.ravel() == trial)[0]
                      for trial in range(1, 11)] for maze in mazes], dtype=np.int64)


def full_matrix_oracle(mazes, transition, alpha, gamma, delta, seed, max_steps):
    """Plain NumPy matrix TD, independent of the projected compiled simulator."""
    initial = initial_representation(gamma, transition)
    matrix = initial.copy()
    allowed = allowed_next(mazes)
    starts = starts_for(mazes)
    rng = np.random.RandomState(seed)
    paths = np.empty(starts.shape, dtype=object)
    before_trial = []
    identity = np.eye(100)
    for m, t in np.ndindex(starts.shape):
        before_trial.append(matrix[:, 33].copy())
        state = int(starts[m, t])
        path = [state]
        for _ in range(max_steps):
            candidates = allowed[m, state]
            candidates = candidates[candidates >= 0]
            values = matrix[candidates, 33]
            probabilities = np.exp(values - values.max())
            probabilities /= probabilities.sum()
            choice = np.searchsorted(np.cumsum(probabilities), rng.random_sample())
            nxt = int(candidates[choice])
            matrix[state] += alpha * (identity[state] + gamma * matrix[nxt] - matrix[state])
            path.append(nxt)
            state = nxt
            if state == 33:
                break
        paths[m, t] = np.array(path, dtype=np.int64)
        matrix = (1-delta) * matrix + delta * initial
    return paths, matrix[:, 33], before_trial


def test_delta_zero_exactly_matches_original_for_all_human_fits():
    d = load_dataset()
    allowed = allowed_next(d.mazes)
    with threadpool_limits(limits=1):
        for alpha, gamma in d.params['SR']:
            for seed in (0, 17, 101):
                baseline = simulate_sr(d.mazes, alpha, gamma, d.train_T, seed, allowed=allowed)
                extended = simulate_sr_decay(d.mazes, alpha, gamma, d.train_T, seed, 0., allowed=allowed)
                for ix in np.ndindex(baseline.shape):
                    np.testing.assert_array_equal(extended[ix], baseline[ix])


@pytest.mark.parametrize('delta', [.25, 1.])
def test_positive_decay_matches_full_matrix_paths_and_final_values(delta):
    d = load_dataset()
    mazes = d.mazes[:3]
    allowed = allowed_next(mazes)
    starts = starts_for(mazes)
    with threadpool_limits(limits=1):
        reference, final_values, before_trial = full_matrix_oracle(mazes, d.train_T, .4, .8, delta, 718, 45)
        padded, lengths, actual_values = _simulate_decay(.4, .8, 718, delta,
                                                         initial_values(.8, d.train_T), allowed, starts, 45)
    for ix in np.ndindex(starts.shape):
        actual_path = padded[ix][:lengths[ix]+1]
        np.testing.assert_array_equal(actual_path, reference[ix])
        assert 33 not in actual_path[:-1]
        for state, nxt in zip(actual_path[:-1], actual_path[1:]):
            assert nxt in allowed[ix[0], state]
    np.testing.assert_allclose(actual_values, final_values, atol=2e-13, rtol=1e-12)
    # The after-last-trial state also checks that decay is not merely delayed
    # until the next trial. Complete decay must restore the initializer exactly.
    if delta == 1.:
        np.testing.assert_allclose(actual_values, initial_values(.8, d.train_T), atol=2e-14)
        for values in before_trial:
            np.testing.assert_allclose(values, initial_values(.8, d.train_T), atol=2e-14)
    else:
        # Maze two begins from accumulated experience, not a fresh initializer.
        assert not np.allclose(before_trial[10], initial_values(.8, d.train_T), atol=1e-8)


def test_decay_does_not_change_first_trial_and_does_change_later_learning():
    d = load_dataset()
    with threadpool_limits(limits=1):
        baseline = simulate_sr_decay(d.mazes, .95, .9, d.train_T, 0, 0.)
        decay = simulate_sr_decay(d.mazes, .95, .9, d.train_T, 0, .75)
    np.testing.assert_array_equal(baseline[0, 0], decay[0, 0])
    assert any(not np.array_equal(a, b) for a, b in zip(baseline.flat, decay.flat))


@pytest.mark.parametrize('delta', [-.1, 1.1, np.nan])
def test_invalid_decay_is_rejected(delta):
    d = load_dataset()
    with pytest.raises(ValueError, match='delta'):
        simulate_sr_decay(d.mazes[:1], .4, .8, d.train_T, 0, delta)
