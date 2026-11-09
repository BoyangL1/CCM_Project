"""Post-trial decay extension of the original human-conditioned SR protocol.

This is a new modelling assumption, not part of the released ``SR_TD.m``.
After every simulated trial, M <- (1-delta) M + delta M0. After replaying every
complete human trial, old_M receives the same operation, including empty human
trials. Both memories decay toward the *original training representation*, not
toward zero. Simulated and human memories otherwise retain the original
epsilon-greedy policy, accumulating traces, update order and maze reset rules.

The delta=0 branch skips decay arithmetic and preserves the original generator's
random-number consumption exactly. Goal-column projection remains closed under
both TD(lambda) and the linear decay operation.
"""
from dataclasses import dataclass

import numpy as np
from numba import njit

from .data import GOAL
from .sr_behavior import _choose_action, _trace_update, prepare_sr_behavior


DECAY_PROTOCOL = 'sr_behavior_two_memory_decay_v1'


@dataclass(frozen=True)
class PreparedSRBehaviorDecay:
    """Fixed participant inputs; reusable across seeds without mutation."""

    alpha: float
    gamma: float
    delta: float
    allowed: np.ndarray
    starts: np.ndarray
    maze_values: np.ndarray
    initial_values: np.ndarray
    max_steps: int


@njit(cache=True)
def _decay_values(values, initial, delta):
    # Skipping this expression at zero also avoids changing exact greedy ties.
    if delta != 0.:
        for state in range(100):
            values[state] = (1. - delta) * values[state] + delta * initial[state]


@njit(cache=True)
def _human_maze_values_decay(alpha, gamma, delta, initial, states, offsets, n_mazes):
    values = initial.copy()
    maze_values = np.empty((n_mazes, 100))
    for maze in range(n_mazes):
        maze_values[maze] = values
        for trial in range(10):
            eligibility = np.zeros(100)
            ix = maze * 10 + trial
            for i in range(offsets[ix], offsets[ix + 1] - 1):
                _trace_update(values, eligibility, states[i], states[i + 1], alpha, gamma)
            # The trial boundary exists even for an empty/failed human trial.
            _decay_values(values, initial, delta)
    return maze_values, values


@njit(cache=True)
def _simulate_behavior_decay(alpha, gamma, delta, seed, maze_values, initial,
                              allowed, starts, max_steps):
    np.random.seed(seed)
    paths = np.full((*starts.shape, max_steps + 1), -1, dtype=np.int64)
    lengths = np.zeros(starts.shape, dtype=np.int64)
    final_values = np.empty_like(maze_values)
    for maze in range(starts.shape[0]):
        values = maze_values[maze].copy()
        epsilon = .11
        for trial in range(10):
            epsilon -= .01
            eligibility = np.zeros(100)
            state = starts[maze, trial]
            paths[maze, trial, 0] = state
            for step in range(max_steps):
                action = _choose_action(values, allowed[maze, state], epsilon)
                nxt = allowed[maze, state, action]
                _trace_update(values, eligibility, state, nxt, alpha, gamma)
                paths[maze, trial, step + 1] = nxt
                lengths[maze, trial] = step + 1
                state = nxt
                if state == GOAL:
                    break
            # Includes successful, timeout and final trials, after all updates.
            _decay_values(values, initial, delta)
        final_values[maze] = values
    return paths, lengths, final_values


def prepare_sr_behavior_decay(mazes, human_trajectories, alpha, gamma, transition,
                               delta, max_steps=45, allowed=None):
    """Prepare decayed human-history snapshots without sampling any actions.

    Inputs and the full-inverse initializer are validated by the original
    behaviour preparer. Human replay uses every transition, including movements
    after goal arrival. Snapshots for maze m depend only on earlier human mazes.
    """
    if not np.isscalar(delta) or not np.isfinite(delta) or not 0 <= delta <= 1:
        raise ValueError("delta must lie in [0,1]")
    baseline = prepare_sr_behavior(mazes, human_trajectories, alpha, gamma, transition,
                                    max_steps=max_steps, allowed=allowed)
    initial = baseline.maze_values[0].copy()
    if delta == 0.:
        maze_values = baseline.maze_values
    else:
        paths = [np.asarray(raw, dtype=np.int64).ravel()
                 for raw in np.asarray(human_trajectories, dtype=object).flat]
        offsets = np.r_[0, np.cumsum([len(path) for path in paths])].astype(np.int64)
        maze_values, _ = _human_maze_values_decay(baseline.alpha, baseline.gamma, float(delta),
                                                  initial, np.concatenate(paths), offsets,
                                                  len(baseline.starts))
    return PreparedSRBehaviorDecay(baseline.alpha, baseline.gamma, float(delta),
                                    baseline.allowed, baseline.starts, maze_values,
                                    initial, baseline.max_steps)


def simulate_prepared_sr_behavior_decay_padded(prepared, seed):
    """Return padded paths and transition counts for one independent replicate.

    Paths have shape (maze,10,max_steps+1), use zero-based states and -1 padding.
    Each valid path contains ``lengths[maze,trial]+1`` nodes. This avoids object
    array conversion in large sweeps. Prepared arrays are never mutated.
    """
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0,2**32)")
    paths, lengths, _ = _simulate_behavior_decay(
        prepared.alpha, prepared.gamma, prepared.delta, int(seed), prepared.maze_values,
        prepared.initial_values, prepared.allowed, prepared.starts, prepared.max_steps)
    return paths, lengths


def simulate_prepared_sr_behavior_decay(prepared, seed):
    """Return one (maze,10) object array of zero-based simulated state paths."""
    padded, lengths = simulate_prepared_sr_behavior_decay_padded(prepared, seed)
    trajectories = np.empty(prepared.starts.shape, dtype=object)
    for ix in np.ndindex(trajectories.shape):
        trajectories[ix] = padded[ix][:lengths[ix] + 1].copy()
    return trajectories


def simulate_sr_behavior_decay(mazes, human_trajectories, alpha, gamma, transition,
                                seed, delta, max_steps=45, allowed=None):
    """Convenience wrapper; reuse prepared inputs when running many seeds."""
    prepared = prepare_sr_behavior_decay(mazes, human_trajectories, alpha, gamma, transition,
                                          delta, max_steps=max_steps, allowed=allowed)
    return simulate_prepared_sr_behavior_decay(prepared, seed)
