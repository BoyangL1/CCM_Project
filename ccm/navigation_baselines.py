"""Train-only, likelihood-consistent SR/MB/MF baselines for trajectory comparison.

MB and MF extend the verified source likelihoods with fitted inverse temperature
beta, like Phase06's pure SR anchor. They are not the archive's epsilon-greedy
behavior simulators. MB retains local wall observation, cross-maze beliefs and
the source unreachable-distance convention; MF retains next-state-max Q choices.
"""

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

from .data import GOAL, allowed_next
from .other_models import _neighbor, _mb_distances
from .sr import initial_values, pack_trajectories


MODEL_IDS = {"SR": 0, "MB": 1, "MF": 2}


def capped_trials(trajectories, cap=45):
    result = np.empty(trajectories.shape, dtype=object)
    for ix in np.ndindex(result.shape):
        path = np.asarray(trajectories[ix], dtype=np.int64)
        hits = np.flatnonzero(path == GOAL)
        end = min(cap + 1, int(hits[0]) + 1 if len(hits) else len(path))
        result[ix] = path[:end]
    return result


@njit(cache=True)
def _observe(blocked, state, walls):
    blocked[state] = walls[state]
    for a in range(4):
        neighbor = _neighbor(state, a)
        if neighbor >= 0:
            blocked[neighbor] = walls[neighbor]


@njit(cache=True)
def _mb_design(states, next_states, maze_ids, allowed, walls):
    exponents = np.zeros((len(states), 4))
    mask = np.zeros((len(states), 4), dtype=np.bool_)
    actions = np.zeros(len(states), dtype=np.int64)
    blocked = np.zeros(100, dtype=np.bool_)
    for i in range(len(states)):
        s, n, m = states[i], next_states[i], maze_ids[i]
        _observe(blocked, s, walls[m])
        distance = _mb_distances(blocked)
        for a in range(4):
            nxt = allowed[m, s, a]
            if nxt >= 0:
                mask[i, a] = True
                exponents[i, a] = (
                    0 if nxt == GOAL else distance[nxt] + 1 if distance[nxt] >= 0 else 1
                )
                if nxt == n:
                    actions[i] = a
    return exponents, mask, actions, blocked


@njit(cache=True)
def mb_objective(coordinates, exponents, mask, actions):
    gamma, log_beta = coordinates
    beta = np.exp(log_beta)
    loss, gg, gb = 0.0, 0.0, 0.0
    for i in range(len(actions)):
        values = gamma ** exponents[i]
        derivatives = exponents[i] * gamma ** (exponents[i] - 1)
        top = -np.inf
        for a in range(4):
            if mask[i, a]:
                top = max(top, values[a])
        total, eg, ev = 0.0, 0.0, 0.0
        for a in range(4):
            if mask[i, a]:
                weight = np.exp(beta * (values[a] - top))
                total += weight
                eg += weight * derivatives[a]
                ev += weight * (values[a] - top)
        chosen = actions[i]
        loss -= beta * (values[chosen] - top) - np.log(total)
        gg -= beta * (derivatives[chosen] - eg / total)
        gb -= beta * (values[chosen] - top - ev / total)
    return loss, np.array([gg, gb])


@njit(cache=True)
def _initial_q(gamma, pre_q):
    q = np.zeros((100, 4))
    for s in range(100):
        for a in range(4):
            if not np.isnan(pre_q[s, a]):
                q[s, a] = gamma ** pre_q[s, a]
    return q


@njit(cache=True)
def mf_objective(coordinates, states, next_states, maze_ids, allowed, pre_q):
    alpha, gamma, log_beta = coordinates
    beta = np.exp(log_beta)
    q = _initial_q(gamma, pre_q)
    da, dg = np.zeros((100, 4)), np.zeros((100, 4))
    for s in range(100):
        for a in range(4):
            if not np.isnan(pre_q[s, a]):
                dg[s, a] = pre_q[s, a] * gamma ** (pre_q[s, a] - 1)
    loss, ga, gg, gb = 0.0, 0.0, 0.0, 0.0
    for i in range(len(states)):
        s, n, m = states[i], next_states[i], maze_ids[i]
        values, va, vg = np.zeros(4), np.zeros(4), np.zeros(4)
        top, chosen = -np.inf, -1
        for a in range(4):
            nxt = allowed[m, s, a]
            if nxt >= 0:
                best = np.argmax(q[nxt])
                values[a], va[a], vg[a] = q[nxt, best], da[nxt, best], dg[nxt, best]
                top = max(top, values[a])
                if nxt == n:
                    chosen = a
        if chosen < 0:
            raise ValueError("Illegal observed transition")
        total, ea, eg, ev = 0.0, 0.0, 0.0, 0.0
        for a in range(4):
            if allowed[m, s, a] >= 0:
                weight = np.exp(beta * (values[a] - top))
                total += weight
                ea += weight * va[a]
                eg += weight * vg[a]
                ev += weight * (values[a] - top)
        loss -= beta * (values[chosen] - top) - np.log(total)
        ga -= beta * (va[chosen] - ea / total)
        gg -= beta * (vg[chosen] - eg / total)
        gb -= beta * (values[chosen] - top - ev / total)
        best = np.argmax(q[n])
        error = (n == GOAL) + gamma * q[n, best] - q[s, chosen]
        new_da = da[s, chosen] + error + alpha * (gamma * da[n, best] - da[s, chosen])
        new_dg = dg[s, chosen] + alpha * (
            q[n, best] + gamma * dg[n, best] - dg[s, chosen]
        )
        q[s, chosen] += alpha * error
        da[s, chosen], dg[s, chosen] = new_da, new_dg
    return loss, np.array([ga, gg, gb])


def fit_baselines(dataset):
    """Fit MB(gamma,beta) and MF(alpha,gamma,beta) on mazes1–15 only.

    Pure SR uses the existing Phase06 estimates, supplied separately to simulation.
    Coefficients are physical scales in the returned table; beta is optimized in log space.
    """
    allowed = allowed_next(dataset.mazes[:15])
    walls = (dataset.mazes[:15] == -1).reshape(15, 100)
    rows = []
    for p in range(dataset.trajectories.shape[0]):
        packed = pack_trajectories(capped_trials(dataset.trajectories[p, :15]))
        design = _mb_design(*packed[:3], allowed, walls)
        for name in ("MB", "MF"):
            if name == "MB":
                starts = [(0.5, 1.0), (0.8, 5.0), (0.95, 20.0), (0.7, 20.0)]
                objective, args = mb_objective, design[:3]
                bounds = [(1e-5, 1 - 1e-5), (np.log(0.01), np.log(100.0))]
            else:
                starts = [
                    (0.25, 0.65, 1.0),
                    (0.65, 0.85, 5.0),
                    (0.95, 0.75, 5.0),
                    (0.5, 0.95, 20.0),
                    (0.9, 0.6, 20.0),
                ]
                objective, args = mf_objective, (*packed[:3], allowed, dataset.pre_q)
                bounds = [(0.0, 1.0), (1e-5, 1 - 1e-5), (np.log(0.01), np.log(100.0))]
            fits = []
            for start in starts:
                initial = np.asarray(start, dtype=float)
                initial[-1] = np.log(initial[-1])
                fits.append(
                    minimize(
                        objective,
                        initial,
                        args=args,
                        jac=True,
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={
                            "maxiter": 700,
                            "ftol": 1e-11,
                            "gtol": 1e-6,
                            "maxls": 50,
                        },
                    )
                )
            finite = [
                fit for fit in fits if np.isfinite(fit.fun) and np.isfinite(fit.x).all()
            ]
            if not finite:
                raise RuntimeError(f"All {name} fits failed for participant {p+1}")
            best = min(finite, key=lambda fit: fit.fun)
            parameters = (
                [1.0, best.x[0], np.exp(best.x[1])]
                if name == "MB"
                else [best.x[0], best.x[1], np.exp(best.x[2])]
            )
            rows.append(
                dict(
                    model=name.lower(),
                    participant=p + 1,
                    alpha=parameters[0],
                    gamma=parameters[1],
                    beta=parameters[2],
                    converged=bool(best.success),
                    train_nll=float(best.fun),
                    n_starts=len(starts),
                    n_converged=sum(bool(f.success) for f in finite),
                    iterations=int(best.nit),
                    boundary_gamma=bool(
                        best.x[-2] <= 1.01e-5 or best.x[-2] >= 1 - 1.01e-5
                    ),
                    boundary_beta=bool(
                        best.x[-1] <= np.log(0.01) + 1e-5
                        or best.x[-1] >= np.log(100.0) - 1e-5
                    ),
                )
            )
            print(
                f"{name} P{p+1:02}: training NLL={best.fun:.2f}, converged={best.success}",
                flush=True,
            )
    return pd.DataFrame(rows)


@njit(cache=True)
def _warmup(
    kind, alpha, gamma, initial, pre_q, states, next_states, maze_ids, allowed, walls
):
    values, blocked, q = (
        initial.copy(),
        np.zeros(100, dtype=np.bool_),
        _initial_q(gamma, pre_q),
    )
    for i in range(len(states)):
        s, n, m = states[i], next_states[i], maze_ids[i]
        if kind == 0:
            values[s] += alpha * (gamma * values[n] - values[s])
        elif kind == 1:
            _observe(blocked, s, walls[m])
        else:
            chosen = -1
            for a in range(4):
                if allowed[m, s, a] == n:
                    chosen = a
            if chosen < 0:
                raise ValueError("Illegal replay transition")
            q[s, chosen] += alpha * ((n == GOAL) + gamma * np.max(q[n]) - q[s, chosen])
    return values, blocked, q


def prepare_memories(dataset, model_name, parameters):
    kind = MODEL_IDS[model_name.upper()]
    allowed = allowed_next(dataset.mazes)
    walls = (dataset.mazes == -1).reshape(-1, 100)
    memories = []
    for p, (alpha, gamma, _) in enumerate(parameters):
        packed = pack_trajectories(capped_trials(dataset.trajectories[p, :15]))
        initial = initial_values(gamma, dataset.train_T) if kind == 0 else np.zeros(100)
        memories.append(
            _warmup(
                kind, alpha, gamma, initial, dataset.pre_q, *packed[:3], allowed, walls
            )
        )
    return tuple(np.stack([memory[k] for memory in memories]) for k in range(3))


@njit(cache=True)
def _action_values(kind, state, values, blocked, q, gamma, neighbors, walls):
    result = np.zeros(4)
    if kind == 1:
        _observe(blocked, state, walls)
        distance = _mb_distances(blocked)
    for a in range(4):
        nxt = neighbors[state, a]
        if nxt < 0:
            continue
        if kind == 0:
            result[a] = values[nxt]
        elif kind == 2:
            result[a] = np.max(q[nxt])
        elif nxt == GOAL:
            result[a] = 1.0
        else:
            result[a] = gamma ** (distance[nxt] + 1 if distance[nxt] >= 0 else 1)
    return result


@njit(cache=True)
def _rollout(
    kind,
    parameters,
    allowed,
    walls,
    starts,
    memory_values,
    memory_blocked,
    memory_q,
    seeds,
):
    paths = np.full((len(parameters), len(seeds), 10, 10, 46), -1, dtype=np.int16)
    for p in range(len(parameters)):
        alpha, gamma, beta = parameters[p]
        for j in range(len(seeds)):
            np.random.seed(int(seeds[j]) + p * 100003)
            values, blocked, q = (
                memory_values[p].copy(),
                memory_blocked[p].copy(),
                memory_q[p].copy(),
            )
            for m in range(15, 25):
                for t in range(10):
                    state = starts[p, m, t]
                    paths[p, j, m - 15, t, 0] = state
                    for step in range(45):
                        if state == GOAL:
                            break
                        scores = _action_values(
                            kind, state, values, blocked, q, gamma, allowed[m], walls[m]
                        )
                        top = -np.inf
                        for a in range(4):
                            if allowed[m, state, a] >= 0:
                                top = max(top, scores[a])
                        weights = np.zeros(4)
                        for a in range(4):
                            if allowed[m, state, a] >= 0:
                                weights[a] = np.exp(beta * (scores[a] - top))
                        draw, cumulative, chosen = (
                            np.random.random() * weights.sum(),
                            0.0,
                            int(np.argmax(weights)),
                        )
                        for a in range(4):
                            cumulative += weights[a]
                            if draw < cumulative:
                                chosen = a
                                break
                        nxt = allowed[m, state, chosen]
                        if nxt < 0:
                            raise ValueError("Invalid baseline move")
                        if kind == 0:
                            values[state] += alpha * (
                                gamma * values[nxt] - values[state]
                            )
                        elif kind == 2:
                            q[state, chosen] += alpha * (
                                (nxt == GOAL)
                                + gamma * np.max(q[nxt])
                                - q[state, chosen]
                            )
                        state = nxt
                        paths[p, j, m - 15, t, step + 1] = state
    return paths


def simulate_baseline(dataset, model_name, parameters, seeds):
    """Return (participant,seed,maze16–25,trial,node) autonomous padded paths."""
    name = model_name.upper()
    if name not in MODEL_IDS:
        raise ValueError("model_name must be SR, MB or MF")
    parameters = np.asarray(parameters, dtype=float).copy()
    if parameters.shape != (dataset.trajectories.shape[0], 3):
        raise ValueError("Expected participant x (alpha,gamma,beta)")
    if name == "MB":
        parameters[:, 0] = 0.0
    if not np.isfinite(parameters).all() or np.any(parameters[:, 2] < 0):
        raise ValueError("Invalid parameters")
    if np.any(
        (parameters[:, 0] < 0)
        | (parameters[:, 0] > 1)
        | (parameters[:, 1] <= 0)
        | (parameters[:, 1] >= 1)
    ):
        raise ValueError("Invalid learning parameters")
    seeds = np.asarray(seeds, dtype=np.int64)
    if (
        seeds.ndim != 1
        or np.any(seeds < 0)
        or np.any(seeds + len(parameters) * 100003 >= 2**32)
    ):
        raise ValueError("Invalid seeds")
    starts = np.array([int(path[0]) for path in dataset.trajectories.flat]).reshape(
        dataset.trajectories.shape
    )
    allowed = allowed_next(dataset.mazes)
    memory = prepare_memories(dataset, name, parameters)
    return _rollout(
        MODEL_IDS[name],
        parameters,
        allowed,
        (dataset.mazes == -1).reshape(-1, 100),
        starts,
        *memory,
        seeds,
    )
