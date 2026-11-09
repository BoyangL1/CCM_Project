"""Literal likelihood behavior of the v1 model-based and model-free agents.

The replication targets are ``MB_lik.m``/``SoftmaxMB.m`` and
``Q_lik.m``/``SoftmaxLikeQ.m``. These are likelihood policies, not the
different epsilon-greedy simulation policies shipped with the archive.
States and actions here are zero-based; action order is N, E, S, W.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit


@dataclass
class ModelLikelihood:
    """Per-step cells include MATLAB's initial ``log(1) == 0`` entry."""

    trial_ll: np.ndarray
    step_ll: np.ndarray

    @property
    def total_ll(self):
        return float(self.trial_ll.sum())


def _pack(trajectories):
    trajectories = np.asarray(trajectories, dtype=object)
    if trajectories.ndim != 2:
        raise ValueError("Expected one participant's (maze, trial) cell array")
    lengths = np.array([np.asarray(x).size for x in trajectories.flat], dtype=np.int64)
    width = max(int(lengths.max(initial=0)), 1)
    states = np.full((trajectories.size, width), -1, dtype=np.int64)
    for i, traj in enumerate(trajectories.flat):
        seq = np.asarray(traj, dtype=np.int64).ravel()
        if np.any((seq < 0) | (seq >= 100)):
            raise ValueError("States must be zero-based integers in [0, 99]")
        states[i, :len(seq)] = seq
    return states, lengths, trajectories.shape


def _unpack(scores, counts, shape):
    cells = np.empty(shape, dtype=object)
    sums = np.zeros(shape, dtype=float)
    for i in range(cells.size):
        cells.flat[i] = scores[i, :counts[i] + 1].copy()
        sums.flat[i] = cells.flat[i].sum()
    return ModelLikelihood(sums, cells)


def _allowed(mazes, allowed):
    if allowed is None:
        from .data import allowed_next
        allowed = allowed_next(mazes)
    return np.ascontiguousarray(allowed, dtype=np.int64)


@njit(cache=True)
def _neighbor(state, action):
    y, x = state // 10, state % 10
    if action == 0:
        return state - 10 if y > 0 else -1
    if action == 1:
        return state + 1 if x < 9 else -1
    if action == 2:
        return state + 10 if y < 9 else -1
    return state - 1 if x > 0 else -1


@njit(cache=True)
def _mb_distances(blocked):
    """Shortest edge distances; -1 means unreachable.

    Four-neighbor BFS has identical distances to the MATLAB Euclidean A*.
    A* returns path *nodes*, converted at the policy below. The original
    function's unreachable result is 1, a bug retained by this likelihood.
    """
    distance = np.full(100, -1, dtype=np.int64)
    queue = np.empty(100, dtype=np.int64)
    queue[0] = 33
    distance[33] = 0
    head, tail = 0, 1
    while head < tail:
        state = queue[head]
        head += 1
        for a in range(4):
            nxt = _neighbor(state, a)
            if nxt >= 0 and not blocked[nxt] and distance[nxt] < 0:
                distance[nxt] = distance[state] + 1
                queue[tail] = nxt
                tail += 1
    return distance


@njit(cache=True)
def _observed_log_probability(values, choices, observed):
    maximum = -np.inf
    selected = -1
    for a in range(4):
        if choices[a] >= 0:
            maximum = max(maximum, values[a])
            if choices[a] == observed:
                selected = a
    if selected < 0:
        raise ValueError("Observed transition is not allowed by the maze")
    normalizer = 0.0
    for a in range(4):
        if choices[a] >= 0:
            normalizer += np.exp(values[a] - maximum)
    return values[selected] - maximum - np.log(normalizer), selected


@njit(cache=True)
def _mb_kernel(states, lengths, walls, allowed, n_trials, gamma):
    scores = np.zeros(states.shape, dtype=np.float64)
    counts = np.zeros(len(lengths), dtype=np.int64)
    # Beliefs carry across BOTH trials and maze changes.
    blocked = np.zeros(100, dtype=np.bool_)
    values = np.zeros(4)
    for i in range(len(lengths)):
        maze = i // n_trials
        for k in range(lengths[i] - 1):
            current, observed = states[i, k], states[i, k + 1]
            # update_bliefs uses Euclidean visibility radius 1 and alpha=1.
            blocked[current] = walls[maze, current]
            for a in range(4):
                neighbor = _neighbor(current, a)
                if neighbor >= 0:
                    blocked[neighbor] = walls[maze, neighbor]
            # rand < binary beliefs in SoftmaxMB has no stochastic effect.
            # Every possible successor was just observed and is free, so its
            # local blief_map(y,x)=0 operation does not change this map.
            distances = _mb_distances(blocked)
            for a in range(4):
                nxt = allowed[maze, current, a]
                if nxt == 33:
                    values[a] = 1.0
                elif nxt >= 0:
                    nodes = distances[nxt] + 1 if distances[nxt] >= 0 else 1
                    values[a] = gamma ** nodes
            lp, _ = _observed_log_probability(values, allowed[maze, current], observed)
            scores[i, k + 1] = lp
            counts[i] += 1
            if observed == 33:
                break
    return scores, counts


@njit(cache=True)
def _mf_kernel(states, lengths, allowed, n_trials, pre_q, alpha, gamma):
    scores = np.zeros(states.shape, dtype=np.float64)
    counts = np.zeros(len(lengths), dtype=np.int64)
    q = np.zeros((100, 4), dtype=np.float64)
    for state in range(100):
        for a in range(4):
            if not np.isnan(pre_q[state, a]):
                q[state, a] = gamma ** pre_q[state, a]
    values = np.zeros(4)
    for i in range(len(lengths)):
        maze = i // n_trials
        for k in range(lengths[i] - 1):
            current, observed = states[i, k], states[i, k + 1]
            # Original policy uses max Q at the NEXT state (over ALL four
            # actions), not Q(current, allowed action).
            for a in range(4):
                nxt = allowed[maze, current, a]
                if nxt >= 0:
                    values[a] = np.max(q[nxt])
            lp, action = _observed_log_probability(values, allowed[maze, current], observed)
            scores[i, k + 1] = lp
            counts[i] += 1
            reward = 1.0 if observed == 33 else 0.0
            q[current, action] += alpha * (reward + gamma * np.max(q[observed]) - q[current, action])
            if observed == 33:
                break
    return scores, counts


def mb_likelihood(trajectories, mazes, gamma, allowed=None):
    """Replay one participant at fixed gamma, retaining cross-maze beliefs."""
    if not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be finite and in [0, 1]")
    states, lengths, shape = _pack(trajectories)
    mazes = np.asarray(mazes)
    if mazes.shape != (shape[0], 10, 10):
        raise ValueError("Maze array does not match trajectory maze count")
    scores, counts = _mb_kernel(states, lengths, (mazes == -1).reshape(-1, 100),
                                _allowed(mazes, allowed), shape[1], gamma)
    return _unpack(scores, counts, shape)


def mf_likelihood(trajectories, mazes, alpha, gamma, pre_q, allowed=None):
    """Replay one participant with original Q initialization and TD update."""
    if not (np.isfinite(alpha) and np.isfinite(gamma) and 0 <= alpha <= 1 and 0 <= gamma <= 1):
        raise ValueError("alpha and gamma must be finite and in [0, 1]")
    pre_q = np.asarray(pre_q, dtype=float)
    if pre_q.shape != (100, 4):
        raise ValueError("PreQ must have shape (100, 4)")
    states, lengths, shape = _pack(trajectories)
    scores, counts = _mf_kernel(states, lengths, _allowed(mazes, allowed), shape[1],
                                pre_q, alpha, gamma)
    return _unpack(scores, counts, shape)
