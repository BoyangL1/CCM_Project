"""Autonomous rollouts and distributional evaluation on matched starts."""
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import wasserstein_distance

from ccm.data import GOAL
from ccm.sr import initial_values
from .features import action_features, capped_path
from .policy import temperatures


def initial_memories(dataset, parameters, train_mazes=15, cap=45):
    result = []
    for p, (alpha, gamma, _) in enumerate(parameters):
        values = initial_values(gamma, dataset.train_T)
        for path in dataset.trajectories[p, :train_mazes].flat:
            path = capped_path(path, cap)
            for s, nxt in zip(path[:-1], path[1:]):
                values[s] += alpha * (gamma * values[nxt] - values[s])
        result.append(values)
    return np.array(result)


@njit(cache=True)
def _softmax(logits, neighbors, temperature):
    top = -np.inf
    for a in range(4):
        if neighbors[a] >= 0:
            top = max(top, logits[a] / temperature)
    probs = np.zeros(4)
    for a in range(4):
        if neighbors[a] >= 0:
            probs[a] = np.exp(logits[a] / temperature - top)
    return probs / probs.sum()


@njit(cache=True)
def policy_step(x, neighbors, coefficients, temperature):
    return _softmax(x @ coefficients, neighbors, temperature)


@njit(cache=True)
def _rollout(parameters, initial, allowed, distance, starts, coefficients, temperature,
             seeds, first_maze, last_maze, cap):
    paths = np.full((18, len(seeds), last_maze-first_maze, 10, cap+1), -1, dtype=np.int16)
    for p in range(18):
        alpha, gamma, beta = parameters[p]
        for j in range(len(seeds)):
            np.random.seed(int(seeds[j]) + p * 100003)
            values = initial[p].copy()
            for m in range(first_maze, last_maze):
                history, edges = np.zeros(100), np.zeros((100, 4))
                for t in range(10):
                    state = starts[p, m, t]
                    paths[p, j, m-first_maze, t, 0] = state
                    visits, previous = np.zeros(100), 4
                    visits[state] = 1
                    actions = np.zeros(cap, dtype=np.int64)
                    length = 0
                    for k in range(cap):
                        if state == GOAL:
                            break
                        x = action_features(state, previous, t, k, values, beta,
                                            allowed[m], distance[m], visits, history, edges)
                        probs = policy_step(x, allowed[m, state], coefficients, temperature[t])
                        draw, cumulative, a = np.random.random()*probs.sum(), 0., int(np.argmax(probs))
                        for choice in range(4):
                            cumulative += probs[choice]
                            if draw < cumulative:
                                a = choice
                                break
                        nxt = allowed[m, state, a]
                        if nxt < 0:
                            raise ValueError('Invalid simulated transition')
                        values[state] += alpha * (gamma * values[nxt] - values[state])
                        paths[p, j, m-first_maze, t, k+1] = nxt
                        actions[k] = a
                        visits[nxt] += 1
                        previous, state, length = a, nxt, k+1
                    history += visits
                    if state == GOAL:
                        for k in range(length):
                            edges[paths[p, j, m-first_maze, t, k], actions[k]] += 1
    return paths


def simulate(dataset, examples, parameters, initial, model, seeds,
             first_maze=15, last_maze=25, cap=45):
    starts = np.array([int(path[0]) for path in dataset.trajectories.flat]).reshape(18, 25, 10)
    return _rollout(parameters, initial, examples['allowed'], examples['distance'], starts,
                    np.asarray(model['coefficients']), temperatures(model['temperature'], np.arange(10)),
                    np.asarray(seeds), first_maze, last_maze, cap)


def human_paths(dataset, first_maze, last_maze, cap=45):
    result = np.full((18, 1, last_maze-first_maze, 10, cap+1), -1, dtype=np.int16)
    for p in range(18):
        for m in range(first_maze, last_maze):
            for t in range(10):
                path = capped_path(dataset.trajectories[p, m, t], cap)
                result[p, 0, m-first_maze, t, :len(path)] = path
    return result


def path_statistics(paths, distance, first_maze):
    lengths = (paths >= 0).sum(axis=-1) - 1
    success = (paths == GOAL).any(axis=-1)
    optimal = distance[np.arange(first_maze, first_maze+paths.shape[2])[None, None, :, None], paths[..., 0]]
    epl = lengths - optimal
    return lengths, success, epl


def behavior_metrics(paths, human, distance, first_maze):
    _, success, epl = path_statistics(paths, distance, first_maze)
    _, hs, he = path_statistics(human, distance, first_maze)
    # Compare each maze/trial distribution over people and replicates, then average.
    cells = []
    for m in range(paths.shape[2]):
        for t in range(10):
            cells.append(wasserstein_distance(epl[:, :, m, t].ravel(), he[:, :, m, t].ravel()))
    occupancy_tv = []
    for m in range(paths.shape[2]):
        sim, obs = paths[:, :, m].ravel(), human[:, :, m].ravel()
        sc = np.bincount(sim[sim >= 0], minlength=100).astype(float)
        hc = np.bincount(obs[obs >= 0], minlength=100).astype(float)
        occupancy_tv.append(.5 * np.abs(sc/sc.sum() - hc/hc.sum()).sum())
    success_mae = np.mean(np.abs(success.mean(axis=(0, 1)) - hs.mean(axis=(0, 1))))
    w1, tv = float(np.mean(cells)), float(np.mean(occupancy_tv))
    epl_curve_rmse = float(np.sqrt(np.mean((epl.mean(axis=(0,1,2))-he.mean(axis=(0,1,2)))**2)))
    success_curve_mae = float(np.mean(np.abs(success.mean(axis=(0,1,2))-hs.mean(axis=(0,1,2)))))
    return dict(mean_epl=float(epl.mean()), human_epl=float(he.mean()),
                success=float(success.mean()), human_success=float(hs.mean()),
                epl_wasserstein=w1, success_mae=float(success_mae), occupancy_tv=tv,
                behavior_score=w1 + 10*success_mae + 5*tv,
                epl_curve_rmse=epl_curve_rmse, success_curve_mae=success_curve_mae,
                evolution_score=w1 + 10*success_mae + 5*tv + epl_curve_rmse + 10*success_curve_mae)


def curve_table(paths, distance, first_maze, name):
    _, success, epl = path_statistics(paths, distance, first_maze)
    rows = []
    for t in range(10):
        row = dict(model=name, trial=t+1)
        for key, array in [('epl', epl), ('success', success)]:
            cohorts = array[..., t].mean(axis=(0, 2))
            mean = cohorts.mean()
            half = 1.984 * cohorts.std(ddof=1) / np.sqrt(len(cohorts)) if len(cohorts) > 1 else np.nan
            row.update({key: mean, key+'_mc_low': mean-half, key+'_mc_high': mean+half})
        reverse, revisits, steps = path_habits(paths[..., t, :])
        row.update(reverse_rate=float(reverse.sum()/max(steps.sum(), 1)),
                   revisit_rate=float(revisits.sum()/max(steps.sum(), 1)))
        rows.append(row)
    return pd.DataFrame(rows)


@njit(cache=True)
def path_habits(paths):
    """Counts of immediate A-B-A reversals and moves into any visited cell."""
    flat = np.ascontiguousarray(paths).reshape((-1, paths.shape[-1]))
    reverse, revisits, steps = np.zeros(len(flat)), np.zeros(len(flat)), np.zeros(len(flat))
    for i in range(len(flat)):
        seen = np.zeros(100, dtype=np.bool_)
        seen[flat[i, 0]] = True
        for k in range(1, flat.shape[1]):
            state = flat[i, k]
            if state < 0:
                break
            steps[i] += 1
            revisits[i] += seen[state]
            reverse[i] += k > 1 and state == flat[i, k-2]
            seen[state] = True
    return reverse, revisits, steps


@njit(cache=True)
def trajectory_similarity(paths, human):
    """Paired participant/maze/trial, averaged across every seed; no cherry-picking."""
    exact, jaccard = 0., 0.
    count = paths.shape[0]*paths.shape[1]*paths.shape[2]*paths.shape[3]
    for p in range(paths.shape[0]):
        for seed in range(paths.shape[1]):
            for m in range(paths.shape[2]):
                for t in range(paths.shape[3]):
                    a, b = paths[p, seed, m, t], human[p, 0, m, t]
                    exact += np.all(a == b)
                    sa, sb = np.zeros(100, dtype=np.bool_), np.zeros(100, dtype=np.bool_)
                    for state in a:
                        if state >= 0: sa[state] = True
                    for state in b:
                        if state >= 0: sb[state] = True
                    jaccard += np.sum(sa & sb)/np.sum(sa | sb)
    return exact/count, jaccard/count
