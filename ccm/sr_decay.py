"""Single post-trial memory decay extension of the validated likelihood SR.

Policy, TD(0) update, pretrained representation, trial starts and carry-over
match ccm.sr.simulate_sr. Only after each completed or capped trial, apply
M <- (1-delta) M + delta M0. With fixed reward at state 33, the goal column
v=M[:,33] is closed under both TD learning and this decay, so its simulation
is exactly equivalent to retaining all 10,000 matrix entries.

This is an exploratory extension of the softmax likelihood model; it does not
implement the distinct epsilon-greedy / trace / human-replay SR_TD.m simulator.
"""
from __future__ import annotations
import numpy as np
from numba import njit
from .data import allowed_next
from .sr import GOAL, initial_values


@njit(cache=True)
def _simulate_decay(alpha, gamma, seed, delta, v0, allowed, starts, max_steps):
    """Return padded paths, edge counts, and the post-final-trial value vector.

    The third return value supports a full-matrix numerical oracle. No reset
    occurs at maze changes. A delta==0 branch avoids even a floating-point
    no-op, preserving the baseline simulation's seeded paths exactly.
    """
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
            # This is the sole extension, including after a failed/capped trial.
            if delta != 0.:
                v = (1. - delta) * v + delta * v0
    return paths, lengths, v


def simulate_sr_decay(mazes, alpha, gamma, transition, seed, delta, max_steps=45, allowed=None):
    """Generate one participant/seed/decay session, retaining learned carry-over.

    Each call starts at M0. Within that call all ten trials and all supplied
    mazes are chronological; only position resets at the labeled trial start.
    The softmax inverse temperature remains exactly one for every delta.
    """
    if not 0 <= alpha <= 1 or not 0 <= delta <= 1:
        raise ValueError("alpha and delta must lie in [0,1]")
    if not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    mazes = np.asarray(mazes)
    if mazes.ndim != 3 or mazes.shape[1:] != (10, 10) or len(mazes) == 0:
        raise ValueError("mazes must have nonempty shape (maze,10,10)")
    if allowed is None:
        allowed = allowed_next(mazes)
    allowed = np.asarray(allowed, dtype=np.int64)
    if allowed.shape != (len(mazes), 100, 4):
        raise ValueError("allowed must have shape (maze,100,4)")
    starts = np.empty((len(mazes), 10), dtype=np.int64)
    for m, maze in enumerate(mazes):
        for t in range(10):
            pos = np.flatnonzero(maze.ravel() == t + 1)
            if len(pos) != 1:
                raise ValueError("Each maze must contain one marker per trial start")
            starts[m, t] = pos[0]
    padded, lengths, _ = _simulate_decay(float(alpha), float(gamma), int(seed), float(delta),
                                         initial_values(gamma, transition), allowed, starts, int(max_steps))
    trajectories = np.empty(starts.shape, dtype=object)
    for ix in np.ndindex(starts.shape):
        trajectories[ix] = padded[ix][:lengths[ix] + 1].copy()
    return trajectories
