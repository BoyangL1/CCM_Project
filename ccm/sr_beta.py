"""Likelihood-consistent SR with a free softmax inverse temperature.

Only the policy changes: p(a|s) is proportional to exp(beta * V(s'_a)).
The pretrained initializer, TD(0) update, first-goal stopping and cross-maze
memory carry-over are identical to :mod:`ccm.sr`. Beta never scales learning.
Public objective parameters and gradients use physical (alpha, gamma, beta).
"""
import numpy as np
from numba import njit

from .data import GOAL, allowed_next
from .sr import SRLikelihood, initial_values, pack_trajectories


def _validate(alpha, gamma, beta):
    if not np.all(np.isfinite([alpha, gamma, beta])):
        raise ValueError('alpha, gamma and beta must be finite')
    if not 0 <= alpha <= 1 or not 0 <= gamma < 1 or beta < 0:
        raise ValueError('Require alpha in [0,1], gamma in [0,1), beta >= 0')


@njit(cache=True)
def _score(alpha, gamma, beta, v0, allowed, states, next_states,
           maze_ids, trial_ids, n_trials):
    values = v0.copy()
    steps = np.empty(len(states))
    trials = np.zeros(n_trials)
    for i in range(len(states)):
        state, nxt, maze = states[i], next_states[i], maze_ids[i]
        top = -np.inf
        found = False
        for action in range(4):
            neighbor = allowed[maze, state, action]
            if neighbor >= 0:
                top = max(top, values[neighbor])
                found = found or neighbor == nxt
        if not found:
            raise ValueError('Observed transition is not allowed by maze')
        denominator = 0.
        for action in range(4):
            neighbor = allowed[maze, state, action]
            if neighbor >= 0:
                denominator += np.exp(beta * (values[neighbor] - top))
        lp = beta * (values[nxt] - top) - np.log(denominator)
        steps[i] = lp
        trials[trial_ids[i]] += lp
        values[state] += alpha * ((state == GOAL) + gamma * values[nxt] - values[state])
    return trials, steps


def sr_beta_likelihood(trajectories, mazes, alpha, gamma, beta, transition, allowed=None):
    """Score observed actions; beta=1 reproduces the original SR likelihood."""
    _validate(alpha, gamma, beta)
    if allowed is None:
        allowed = allowed_next(mazes)
    packed = pack_trajectories(trajectories)
    trial_ll, flat_steps = _score(alpha, gamma, beta, initial_values(gamma, transition),
                                  allowed, *packed, trajectories.size)
    step_ll = np.empty(trajectories.shape, dtype=object)
    for trial in range(trajectories.size):
        step_ll.flat[trial] = np.r_[0., flat_steps[packed[3] == trial]]
    return SRLikelihood(trial_ll.reshape(trajectories.shape), step_ll, float(trial_ll.sum()))


@njit(cache=True)
def _nll_gradient(alpha, gamma, beta, v0, dv0, allowed, states, next_states, maze_ids):
    values = v0.copy()
    da = np.zeros(100)
    dg = dv0.copy()
    loss, ga, gg, gb = 0., 0., 0., 0.
    for i in range(len(states)):
        state, nxt, maze = states[i], next_states[i], maze_ids[i]
        top = -np.inf
        found = False
        for action in range(4):
            neighbor = allowed[maze, state, action]
            if neighbor >= 0:
                top = max(top, values[neighbor])
                found = found or neighbor == nxt
        if not found:
            raise ValueError('Observed transition is not allowed by maze')
        denominator, ea, eg, ev = 0., 0., 0., 0.
        for action in range(4):
            neighbor = allowed[maze, state, action]
            if neighbor >= 0:
                centered = values[neighbor] - top
                weight = np.exp(beta * centered)
                denominator += weight
                ea += weight * da[neighbor]
                eg += weight * dg[neighbor]
                ev += weight * centered
        loss -= beta * (values[nxt] - top) - np.log(denominator)
        ga -= beta * (da[nxt] - ea / denominator)
        gg -= beta * (dg[nxt] - eg / denominator)
        gb -= values[nxt] - top - ev / denominator
        error = (state == GOAL) + gamma * values[nxt] - values[state]
        new_da = da[state] + error + alpha * (gamma * da[nxt] - da[state])
        new_dg = dg[state] + alpha * (values[nxt] + gamma * dg[nxt] - dg[state])
        values[state] += alpha * error
        da[state], dg[state] = new_da, new_dg
    return loss, np.array([ga, gg, gb])


def sr_beta_objective(params, packed, allowed, transition):
    """Return NLL and its analytic gradient in (alpha, gamma, beta).

    An optimizer using log(beta) must multiply the third gradient entry by beta.
    All observed actions update memory, including actions not scored by an
    external chronological train/test split; no trial or maze reset is added.
    """
    alpha, gamma, beta = params
    _validate(alpha, gamma, beta)
    values, derivative = initial_values(gamma, transition, gradient=True)
    return _nll_gradient(alpha, gamma, beta, values, derivative, allowed, *packed[:3])


@njit(cache=True)
def _simulate(alpha, gamma, beta, seed, v0, allowed, starts, max_steps):
    np.random.seed(seed)
    values = v0.copy()
    paths = np.full((starts.shape[0], starts.shape[1], max_steps + 1), -1, dtype=np.int64)
    lengths = np.zeros(starts.shape, dtype=np.int64)
    for maze in range(starts.shape[0]):
        for trial in range(starts.shape[1]):
            state = starts[maze, trial]
            paths[maze, trial, 0] = state
            for step in range(max_steps):
                weights = np.zeros(4)
                top = -np.inf
                for action in range(4):
                    neighbor = allowed[maze, state, action]
                    if neighbor >= 0:
                        top = max(top, values[neighbor])
                for action in range(4):
                    neighbor = allowed[maze, state, action]
                    if neighbor >= 0:
                        weights[action] = np.exp(beta * (values[neighbor] - top))
                draw = np.random.random() * weights.sum()
                cumulative = 0.
                chosen = -1
                for action in range(4):
                    cumulative += weights[action]
                    if weights[action] > 0 and draw < cumulative:
                        chosen = action
                        break
                if chosen < 0:
                    raise ValueError('State has no legal action')
                nxt = allowed[maze, state, chosen]
                values[state] += alpha * ((state == GOAL) + gamma * values[nxt] - values[state])
                paths[maze, trial, step + 1] = nxt
                lengths[maze, trial] = step + 1
                state = nxt
                if state == GOAL:
                    break
    return paths, lengths


def simulate_sr_beta(mazes, alpha, gamma, beta, transition, seed, max_steps=45, allowed=None):
    """Simulate softmax/TD(0) SR; beta=1 preserves the original seeded paths.

    This is not the epsilon-greedy, human-replay-conditioned behavior simulator.
    """
    _validate(alpha, gamma, beta)
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError('max_steps must be a positive integer')
    if allowed is None:
        allowed = allowed_next(mazes)
    starts = np.empty((len(mazes), 10), dtype=np.int64)
    for maze, layout in enumerate(mazes):
        for trial in range(10):
            position = np.flatnonzero(layout.ravel() == trial + 1)
            if len(position) != 1:
                raise ValueError('Each maze must contain one marker per trial start')
            starts[maze, trial] = position[0]
    padded, lengths = _simulate(alpha, gamma, beta, int(seed), initial_values(gamma, transition),
                                allowed, starts, int(max_steps))
    trajectories = np.empty(starts.shape, dtype=object)
    for index in np.ndindex(starts.shape):
        trajectories[index] = padded[index][:lengths[index] + 1].copy()
    return trajectories
