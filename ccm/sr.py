"""Exact likelihood SR, using its reward-relevant column for fast evaluation.

Sources: SR_lik.m, TD_update.m, SoftmaxLike.m. With fixed reward w=e_34,
V=M@w is closed under every TD update, so no other column affects likelihood.
State IDs are zero-based internally. The original full matrix is available for
independent equivalence tests. No eligibility traces occur in SR_lik.m.
"""
from dataclasses import dataclass
import numpy as np
from numba import njit
from scipy.linalg import solve

GOAL = 33


@dataclass
class SRLikelihood:
    trial_ll: np.ndarray
    step_ll: np.ndarray
    total_ll: float


def initial_representation(gamma, transition):
    if not 0 <= gamma < 1:
        raise ValueError("gamma must lie in [0,1); gamma=1 makes the original inverse singular")
    return solve(np.eye(100) - gamma * transition, np.eye(100))


def initial_values(gamma, transition, gradient=False):
    if not 0 <= gamma < 1:
        raise ValueError("gamma must lie in [0,1)")
    reward = np.zeros(100)
    reward[GOAL] = 1
    lhs = np.eye(100) - gamma * transition
    v = solve(lhs, reward)
    if gradient:
        return v, solve(lhs, transition @ v)
    return v


def pack_trajectories(trajectories):
    """Pack chronological trials, truncating at the first goal as in SR_lik.m."""
    trajectories = np.asarray(trajectories, dtype=object)
    if trajectories.ndim != 2:
        raise ValueError("Expected one participant's (maze, trial) object array")
    states, next_states, maze_ids, trial_ids = [], [], [], []
    for m in range(trajectories.shape[0]):
        for t in range(trajectories.shape[1]):
            path = np.asarray(trajectories[m, t], dtype=np.int64).ravel()
            for s, nxt in zip(path[:-1], path[1:]):
                states.append(s); next_states.append(nxt)
                maze_ids.append(m); trial_ids.append(m * trajectories.shape[1] + t)
                if nxt == GOAL:
                    break
    return tuple(np.asarray(x, dtype=np.int64) for x in (states, next_states, maze_ids, trial_ids))


@njit(cache=True)
def _score(alpha, gamma, v0, allowed, states, next_states, maze_ids, trial_ids, n_trials):
    v = v0.copy()
    steps = np.empty(len(states))
    trials = np.zeros(n_trials)
    for i in range(len(states)):
        ti = trial_ids[i]
        s, nxt, m = states[i], next_states[i], maze_ids[i]
        top = -np.inf
        found = False
        for a in range(4):
            n = allowed[m, s, a]
            if n >= 0:
                top = max(top, v[n])
                found = found or n == nxt
        if not found:
            raise ValueError("Observed transition is not allowed by maze")
        denom = 0.
        for a in range(4):
            n = allowed[m, s, a]
            if n >= 0:
                denom += np.exp(v[n] - top)
        lp = v[nxt] - top - np.log(denom)
        steps[i] = lp
        trials[ti] += lp
        v[s] += alpha * ((s == GOAL) + gamma * v[nxt] - v[s])
    return trials, steps


def sr_likelihood(trajectories, mazes, alpha, gamma, transition, allowed=None):
    from .data import allowed_next
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0,1]")
    if allowed is None:
        allowed = allowed_next(mazes)
    packed = pack_trajectories(trajectories)
    trial_ll, flat_steps = _score(alpha, gamma, initial_values(gamma, transition), allowed,
                                  *packed, trajectories.size)
    step_ll = np.empty(trajectories.shape, dtype=object)
    for ti in range(trajectories.size):
        step_ll.flat[ti] = np.r_[0., flat_steps[packed[3] == ti]]
    return SRLikelihood(trial_ll.reshape(trajectories.shape), step_ll, float(trial_ll.sum()))


@njit(cache=True)
def _nll_gradient(alpha, gamma, v0, dv0, allowed, states, next_states, maze_ids):
    v = v0.copy()
    da = np.zeros(100)
    dg = dv0.copy()
    loss, ga, gg = 0., 0., 0.
    for i in range(len(states)):
        s, nxt, m = states[i], next_states[i], maze_ids[i]
        top = -np.inf
        for a in range(4):
            n = allowed[m, s, a]
            if n >= 0:
                top = max(top, v[n])
        denom, ea, eg = 0., 0., 0.
        for a in range(4):
            n = allowed[m, s, a]
            if n >= 0:
                weight = np.exp(v[n] - top)
                denom += weight
                ea += weight * da[n]
                eg += weight * dg[n]
        loss -= v[nxt] - top - np.log(denom)
        ga -= da[nxt] - ea / denom
        gg -= dg[nxt] - eg / denom
        err = (s == GOAL) + gamma * v[nxt] - v[s]
        new_da = da[s] + err + alpha * (gamma * da[nxt] - da[s])
        new_dg = dg[s] + alpha * (v[nxt] + gamma * dg[nxt] - dg[s])
        v[s] += alpha * err
        da[s], dg[s] = new_da, new_dg
    return loss, np.array([ga, gg])


def sr_objective(params, packed, allowed, transition):
    alpha, gamma = params
    v, dv = initial_values(gamma, transition, gradient=True)
    return _nll_gradient(alpha, gamma, v, dv, allowed, *packed[:3])


@njit(cache=True)
def _simulate(alpha, gamma, seed, v0, allowed, starts, max_steps):
    # Numba's local RandomState is reproducible given seed, independent of Python.
    np.random.seed(seed)
    v = v0.copy()
    paths = np.full((starts.shape[0], starts.shape[1], max_steps + 1), -1, dtype=np.int64)
    lengths = np.zeros(starts.shape, dtype=np.int64)
    for m in range(starts.shape[0]):
        for t in range(starts.shape[1]):
            s = starts[m, t]
            paths[m, t, 0] = s
            for k in range(max_steps):
                weights = np.zeros(4)
                top = -np.inf
                for a in range(4):
                    n = allowed[m, s, a]
                    if n >= 0:
                        top = max(top, v[n])
                for a in range(4):
                    n = allowed[m, s, a]
                    if n >= 0:
                        weights[a] = np.exp(v[n] - top)
                u = np.random.random() * weights.sum()
                cumulative = 0.
                chosen = -1
                for a in range(4):
                    cumulative += weights[a]
                    if weights[a] > 0 and u < cumulative:
                        chosen = a
                        break
                if chosen < 0:
                    raise ValueError("State has no legal action")
                nxt = allowed[m, s, chosen]
                v[s] += alpha * ((s == GOAL) + gamma * v[nxt] - v[s])
                paths[m, t, k + 1] = nxt
                lengths[m, t] = k + 1
                s = nxt
                if s == GOAL:
                    break
    return paths, lengths


def simulate_sr(mazes, alpha, gamma, transition, seed, max_steps=45, allowed=None):
    """Generate from the *likelihood* SR: softmax beta=1, TD(0), online carry-over.

    This intentionally does not claim to reproduce SR_TD.m's epsilon-greedy,
    trace-lambda=.5, human-replay-conditioned behavioral simulator.
    """
    from .data import allowed_next
    if not 0 <= alpha <= 1 or max_steps < 1:
        raise ValueError("Invalid simulation parameters")
    if allowed is None:
        allowed = allowed_next(mazes)
    starts = np.empty((len(mazes), 10), dtype=np.int64)
    for m, maze in enumerate(mazes):
        for t in range(10):
            pos = np.flatnonzero(maze.ravel() == t + 1)
            if len(pos) != 1:
                raise ValueError("Each maze must contain one marker per trial start")
            starts[m, t] = pos[0]
    padded, lengths = _simulate(alpha, gamma, int(seed), initial_values(gamma, transition),
                                allowed, starts, int(max_steps))
    trajectories = np.empty(starts.shape, dtype=object)
    for ix in np.ndindex(starts.shape):
        trajectories[ix] = padded[ix][:lengths[ix] + 1].copy()
    return trajectories
