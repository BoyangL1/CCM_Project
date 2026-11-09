"""Behavior checks for nonstandard details in original MB/MF likelihoods."""
import numpy as np
import pytest

from ccm.other_models import (
    _mb_distances, _neighbor, _observed_log_probability,
    mb_likelihood, mf_likelihood,
)


def allowed_for(mazes):
    out = np.full((len(mazes), 100, 4), -1, dtype=np.int64)
    for m, maze in enumerate(mazes):
        for state in range(100):
            for a in range(4):
                nxt = _neighbor(state, a)
                if nxt >= 0 and maze.flat[nxt] >= 0:
                    out[m, state, a] = nxt
    return out


def cells(*trials):
    data = np.empty((1, len(trials)), dtype=object)
    for i, trial in enumerate(trials):
        data[0, i] = np.asarray(trial, dtype=np.int64)
    return data


def test_mb_node_count_discount_and_goal_special_case():
    mazes = np.zeros((1, 10, 10))
    # From state 32: N/E(goal)/S/W have value gamma^3/1/gamma^3/gamma^3.
    gamma = 0.8
    result = mb_likelihood(cells([32, 33]), mazes, gamma, allowed_for(mazes))
    expected = 1 - np.log(np.exp(1) + 3 * np.exp(gamma ** 3))
    assert result.total_ll == pytest.approx(expected, abs=1e-14)
    assert result.step_ll[0, 0][0] == 0


def test_mb_bfs_disconnected_component():
    blocked = np.zeros(100, dtype=np.bool_)
    blocked[40:50] = True
    distances = _mb_distances(blocked)
    assert distances[33] == 0
    assert distances[0] == 6
    assert distances[90] == -1


def test_mf_uses_next_state_maximum_not_current_q():
    mazes = np.zeros((1, 10, 10))
    pre_q = np.full((100, 4), np.nan)
    pre_q[10, 0] = 0  # V(next south)=1, V(next east)=0.
    pre_q[0, 1] = 0   # This current east Q must NOT determine the policy.
    result = mf_likelihood(cells([0, 1]), mazes, 0.4, 0.8, pre_q, allowed_for(mazes))
    assert result.total_ll == pytest.approx(-np.log(1 + np.exp(1)))


def test_goal_truncation_and_empty_trial():
    mazes = np.zeros((1, 10, 10))
    allow = allowed_for(mazes)
    pre_q = np.full((100, 4), np.nan)
    for run in (
        lambda t: mb_likelihood(t, mazes, 0.8, allow),
        lambda t: mf_likelihood(t, mazes, 0.4, 0.8, pre_q, allow),
    ):
        result = run(cells([32, 33, 43, 53], []))
        assert len(result.step_ll[0, 0]) == 2
        assert np.array_equal(result.step_ll[0, 1], [0.0])
        assert result.trial_ll[0, 1] == 0


def test_mf_learning_persists_across_maze_boundary():
    mazes = np.zeros((2, 10, 10))
    trajectories = np.empty((2, 1), dtype=object)
    trajectories[0, 0] = np.array([32, 33])
    trajectories[1, 0] = np.array([22, 32])
    pre_q = np.full((100, 4), np.nan)
    result = mf_likelihood(trajectories, mazes, 0.4, 0.8, pre_q, allowed_for(mazes))
    # Reaching the goal in maze 1 sets Q(32,E)=0.4. Maze 2's next-state
    # policy must retain that learned value rather than reinitializing Q.
    expected = 0.4 - np.log(3 + np.exp(0.4))
    assert result.trial_ll[1, 0] == pytest.approx(expected)
    assert result.trial_ll[1, 0] > -np.log(4)


def test_illegal_transition_rejected():
    with pytest.raises(ValueError, match="not allowed"):
        _observed_log_probability(np.zeros(4), np.array([-1, 1, 10, -1]), 99)
