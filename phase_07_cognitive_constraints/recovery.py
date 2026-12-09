"""Conditional recovery of SR and Hybrid constraints with fixed SR anchors.

Every candidate replays the same complete generated maze16--25 history. Its
strength is selected on maze16--20 only; maze21--25 evaluates that frozen choice.
Validation ties remain sets. Evaluation winner sets propagate *all* possible
validation-tie resolutions instead of using evaluation data to break those ties.
The same seven generating settings and candidate grids apply to both policies;
mechanism recovery is performed within each architecture, never across them.
"""

from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import norm, t as student_t

from ccm.data import GOAL
from phase_07_cognitive_constraints.common import (
    MODULES,
    RECOVERY_SEEDS,
    audit_paths,
    path_digest,
    save_json,
    simulate,
)
from phase_07_cognitive_constraints.limited_planning import update_bank
from phase_07_cognitive_constraints.local_features import (
    action_features as local_action_features,
)
from phase_06_behavior.src.features import action_features
from phase_06_behavior.src.simulation import policy_step


FAMILIES = ("memory_decay", "limited_planning", "lapses")
NULL_LEVELS = {"memory_decay": 0.0, "limited_planning": -1.0, "lapses": 0.0}
EXACT_TOL = 1e-8
NEAR_NLL = 2.0  # Descriptive total-NLL band, not a confidence/identifiability test.
DEFAULT_CONDITIONS = (
    ("baseline", 0.0),
    ("memory_decay", 0.05),
    ("memory_decay", 0.5),
    ("limited_planning", 6),
    ("limited_planning", 1),
    ("lapses", 0.35),
    ("lapses", 0.65),
)


@njit(cache=True)
def _log_choice(values, neighbors, nxt, beta):
    top, count, found = -np.inf, 0, False
    for action in range(4):
        state = neighbors[action]
        if state >= 0:
            top = max(top, values[state])
            count += 1
            found = found or state == nxt
    if not found:
        raise ValueError("Illegal transition in recovery history")
    denominator = 0.0
    for action in range(4):
        state = neighbors[action]
        if state >= 0:
            denominator += np.exp(beta * (values[state] - top))
    return beta * (values[nxt] - top) - np.log(denominator), count


@njit(cache=True)
def _score_one(
    paths,
    parameters,
    prior,
    warm_values,
    warm_bank,
    allowed,
    deltas,
    horizons,
    epsilons,
):
    """Return two-block total NLLs, retaining the three exact null aliases.

    The outer trial loop is intentional: empty and final trials still receive decay.
    The shared finite bank and infinity replay depend on the observed history, not
    on which horizon or epsilon is read by a candidate policy.
    """
    alpha, gamma, beta = parameters
    values, bank = warm_values.copy(), warm_bank.copy()
    decay_values = np.empty((len(deltas), len(prior)))
    for d in range(len(deltas)):
        decay_values[d] = warm_values
    nd, nk, ne = len(deltas), len(horizons), len(epsilons)
    losses = np.zeros((2, nd + nk + ne))
    counts = np.zeros(2, dtype=np.int64)
    for m in range(paths.shape[0]):
        split = 0 if m < 5 else 1
        for trial in range(paths.shape[1]):
            for step in range(paths.shape[2] - 1):
                state, nxt = paths[m, trial, step], paths[m, trial, step + 1]
                if nxt < 0:
                    break
                if state < 0 or state == GOAL:
                    raise ValueError("Invalid padding or post-goal recovery transition")
                neighbors = allowed[m + 15, state]
                lp, count = _log_choice(values, neighbors, nxt, beta)
                for d in range(nd):
                    value, _ = _log_choice(decay_values[d], neighbors, nxt, beta)
                    losses[split, d] -= value
                for k in range(nk):
                    value = lp
                    if horizons[k] >= 0:
                        value, _ = _log_choice(bank[horizons[k]], neighbors, nxt, beta)
                    losses[split, nd + k] -= value
                for e in range(ne):
                    value = lp
                    if epsilons[e] > 0:
                        value = np.log(
                            (1.0 - epsilons[e]) * np.exp(lp) + epsilons[e] / count
                        )
                    losses[split, nd + nk + e] -= value
                counts[split] += 1
                # Score first, then update every candidate from this same move.
                for d in range(nd):
                    decay_values[d, state] += alpha * (
                        gamma * decay_values[d, nxt] - decay_values[d, state]
                    )
                values[state] += alpha * (gamma * values[nxt] - values[state])
                update_bank(bank, state, nxt, alpha, gamma)
            for d in range(nd):
                if deltas[d] != 0.0:
                    for state in range(len(prior)):
                        decay_values[d, state] = (1.0 - deltas[d]) * decay_values[
                            d, state
                        ] + deltas[d] * prior[state]
    return losses, counts


@njit(cache=True)
def _hybrid_candidate_logp(
    features, values, state, neighbors, beta, trial, chosen, coefficients, temperature
):
    """Replace only the SR feature and its trial interaction in shared features.

    Map, heading, visits and successful-route features remain those of the observed
    history. Reusing the released policy_step preserves its legal-action softmax.
    """
    for action in range(4):
        nxt = neighbors[action]
        if nxt >= 0:
            sr = beta * (values[nxt] - values[state])
            features[action, 0] = sr
            features[action, 12] = trial / 9.0 * sr
    probabilities = policy_step(features, neighbors, coefficients, temperature)
    if probabilities[chosen] > 0.0:
        return np.log(probabilities[chosen])
    # Preserve finite log likelihoods if a very unlikely competing policy
    # underflows in probability space. This is the same softmax in log space.
    logits = features @ coefficients / temperature
    top, total = -np.inf, 0.0
    for action in range(4):
        if neighbors[action] >= 0:
            top = max(top, logits[action])
    for action in range(4):
        if neighbors[action] >= 0:
            total += np.exp(logits[action] - top)
    return logits[chosen] - top - np.log(total)


@njit(cache=True)
def _score_one_hybrid(
    paths,
    parameters,
    prior,
    warm_values,
    warm_bank,
    allowed,
    distance,
    coefficients,
    temperature,
    local_only,
    deltas,
    horizons,
    epsilons,
):
    """Hybrid replay with candidate-private SR and common observed path habits."""
    alpha, gamma, beta = parameters
    values, bank = warm_values.copy(), warm_bank.copy()
    decay_values = np.empty((len(deltas), len(prior)))
    for d in range(len(deltas)):
        decay_values[d] = warm_values
    nd, nk, ne = len(deltas), len(horizons), len(epsilons)
    losses = np.zeros((2, nd + nk + ne))
    counts = np.zeros(2, dtype=np.int64)
    for m in range(paths.shape[0]):
        split = 0 if m < 5 else 1
        history, edges = np.zeros(100), np.zeros((100, 4))
        for trial in range(paths.shape[1]):
            state = paths[m, trial, 0]
            if state < 0:
                raise ValueError("Recovery trial must include its initial state")
            visits, previous = np.zeros(100), 4
            visits[state] = 1.0
            actions = np.empty(paths.shape[2] - 1, dtype=np.int64)
            length = 0
            for step in range(paths.shape[2] - 1):
                state, nxt = paths[m, trial, step], paths[m, trial, step + 1]
                if nxt < 0:
                    break
                if state < 0 or state == GOAL:
                    raise ValueError("Invalid padding or post-goal recovery transition")
                neighbors = allowed[m + 15, state]
                chosen, count = -1, 0
                for action in range(4):
                    if neighbors[action] >= 0:
                        count += 1
                        if neighbors[action] == nxt:
                            chosen = action
                if chosen < 0:
                    raise ValueError("Illegal transition in hybrid recovery history")
                if local_only:
                    features = local_action_features(
                        state,
                        previous,
                        trial,
                        step,
                        values,
                        beta,
                        neighbors,
                        visits,
                        history,
                        edges,
                    )
                else:
                    features = action_features(
                        state,
                        previous,
                        trial,
                        step,
                        values,
                        beta,
                        allowed[m + 15],
                        distance[m + 15],
                        visits,
                        history,
                        edges,
                    )
                lp = _hybrid_candidate_logp(
                    features,
                    values,
                    state,
                    neighbors,
                    beta,
                    trial,
                    chosen,
                    coefficients,
                    temperature[trial],
                )
                for d in range(nd):
                    value = _hybrid_candidate_logp(
                        features,
                        decay_values[d],
                        state,
                        neighbors,
                        beta,
                        trial,
                        chosen,
                        coefficients,
                        temperature[trial],
                    )
                    losses[split, d] -= value
                for k in range(nk):
                    value = lp
                    if horizons[k] >= 0:
                        value = _hybrid_candidate_logp(
                            features,
                            bank[horizons[k]],
                            state,
                            neighbors,
                            beta,
                            trial,
                            chosen,
                            coefficients,
                            temperature[trial],
                        )
                    losses[split, nd + k] -= value
                for e in range(ne):
                    value = lp
                    if epsilons[e] > 0:
                        # Lapses mix the final hybrid distribution, including
                        # map and path-habit influences, with legal uniform.
                        value = np.log(
                            (1.0 - epsilons[e]) * np.exp(lp) + epsilons[e] / count
                        )
                    losses[split, nd + nk + e] -= value
                counts[split] += 1
                for d in range(nd):
                    decay_values[d, state] += alpha * (
                        gamma * decay_values[d, nxt] - decay_values[d, state]
                    )
                values[state] += alpha * (gamma * values[nxt] - values[state])
                update_bank(bank, state, nxt, alpha, gamma)
                visits[nxt] += 1.0
                actions[step] = chosen
                previous, length = chosen, step + 1
            # Replay the supplied path's success, never a candidate's imagined
            # success. The same observed route memory conditions every model.
            history += visits
            if paths[m, trial, length] == GOAL:
                for step in range(length):
                    edges[paths[m, trial, step], actions[step]] += 1.0
            for d in range(nd):
                if deltas[d] != 0.0:
                    for state in range(len(prior)):
                        decay_values[d, state] = (1.0 - deltas[d]) * decay_values[
                            d, state
                        ] + deltas[d] * prior[state]
    return losses, counts


def _model_name(context):
    model = context.get("model", "hybrid")
    if model not in ("pure_sr", "hybrid"):
        raise ValueError("Recovery context model must be pure_sr or hybrid")
    if model == "hybrid":
        coefficients = np.asarray(context["coefficients"])
        temperature = np.asarray(context["temperature"])
        if coefficients.shape != (16,) or not np.isfinite(coefficients).all():
            raise ValueError("Hybrid recovery requires 16 finite frozen coefficients")
        if (
            temperature.shape != (10,)
            or not np.isfinite(temperature).all()
            or np.any(temperature <= 0)
        ):
            raise ValueError("Hybrid recovery requires 10 positive frozen temperatures")
    return model


def _score_context_one(context, paths, parameters, prior, warm_values, warm_bank, grid):
    if _model_name(context) == "hybrid":
        return _score_one_hybrid(
            paths,
            parameters,
            prior,
            warm_values,
            warm_bank,
            context["allowed"],
            context["distance"],
            np.asarray(context["coefficients"], dtype=float),
            np.asarray(context["temperature"], dtype=float),
            bool(context.get("local_only", False)),
            *(grid["levels"][n] for n in FAMILIES),
        )
    return _score_one(
        paths,
        parameters,
        prior,
        warm_values,
        warm_bank,
        context["allowed"],
        *(grid["levels"][n] for n in FAMILIES),
    )


def candidate_grid():
    """Canonical candidates plus family indices; all three nulls share index 0."""
    levels = {
        name: np.asarray(
            MODULES[name].RECOVERY_LEVELS,
            dtype=np.int64 if name == "limited_planning" else float,
        )
        for name in FAMILIES
    }
    for name in FAMILIES:
        if np.count_nonzero(levels[name] == NULL_LEVELS[name]) != 1:
            raise ValueError(f"{name} recovery grid must contain its null exactly once")
    candidates = [("baseline", 0.0)]
    raw_indices = [int(np.flatnonzero(levels["memory_decay"] == 0)[0])]
    family_indices, offset = {}, 0
    for name in FAMILIES:
        indices = []
        for j, level in enumerate(levels[name]):
            if level == NULL_LEVELS[name]:
                indices.append(0)
            else:
                indices.append(len(candidates))
                candidates.append((name, float(level)))
                raw_indices.append(offset + j)
        family_indices[name] = np.asarray(indices, dtype=int)
        offset += len(levels[name])
    return dict(
        levels=levels,
        candidates=candidates,
        raw_indices=np.asarray(raw_indices),
        family_indices=family_indices,
    )


def score_paths(context, paths, grid=None):
    """Score saved/generated traces without refitting alpha, gamma or beta.

    Returns (NLL[participant,seed,split,candidate], action_counts, candidate_grid).
    Only totals are retained; no candidate action-probability arrays are built.
    """
    grid = candidate_grid() if grid is None else grid
    if paths.ndim != 5 or paths.shape[0] != len(context["parameters"]):
        raise ValueError("Expected participant/seed/maze/trial/padded-state paths")
    if paths.shape[2] != 10:
        raise ValueError("Recovery must retain all generated mazes16--25")
    horizons = grid["levels"]["limited_planning"]
    if horizons.max() >= context["warm_bank"].shape[1]:
        raise ValueError("Recovery horizon grid exceeds the prepared finite bank")
    losses = np.empty((*paths.shape[:2], 2, len(grid["candidates"])))
    counts = np.empty((*paths.shape[:2], 2), dtype=np.int64)
    for p, parameters in enumerate(context["parameters"]):
        for j in range(paths.shape[1]):
            raw, count = _score_context_one(
                context,
                paths[p, j],
                parameters,
                context["prior"][p],
                context["warm_values"][p],
                context["warm_bank"][p],
                grid,
            )
            losses[p, j] = raw[:, grid["raw_indices"]]
            counts[p, j] = count
    if not np.isfinite(losses).all():
        raise AssertionError("Nonfinite recovery likelihood")
    return losses, counts, grid


def _reference_score(
    paths,
    parameters,
    prior,
    warm_values,
    warm_bank,
    allowed,
    levels,
    model="pure_sr",
    coefficients=None,
    temperature=None,
    distance=None,
    local_only=False,
):
    """Small independent NumPy replay oracle, including zero-transition trials."""
    alpha, gamma, beta = parameters
    memory = np.repeat(warm_values[None], len(levels["memory_decay"]), axis=0)
    values, bank = warm_values.copy(), warm_bank.copy()
    losses = np.zeros((2, sum(len(levels[n]) for n in FAMILIES)))
    counts = np.zeros(2, dtype=int)
    nd, nk = len(levels["memory_decay"]), len(levels["limited_planning"])

    def logp(v, legal, nxt, state, previous, trial, step, visits, history, edges, maze):
        if model == "hybrid":
            # Explicit feature construction is independent of action_features
            # and policy_step used by the compiled implementation above.
            rows, target = [], -1
            sy, sx = divmod(int(state), 10)
            manhattan = abs(sy - GOAL // 10) + abs(sx - GOAL % 10)
            for action, neighbor in enumerate(allowed[maze, state]):
                if neighbor < 0:
                    continue
                if neighbor == nxt:
                    target = len(rows)
                progress = (
                    0.0
                    if local_only
                    else distance[maze, state] - distance[maze, neighbor]
                )
                reversal = float(previous < 4 and action == (previous + 2) % 4)
                degree = 0 if local_only else int((allowed[maze, neighbor] >= 0).sum())
                sr = beta * (v[neighbor] - v[state])
                rows.append(
                    [
                        sr,
                        progress,
                        manhattan
                        - abs(neighbor // 10 - GOAL // 10)
                        - abs(neighbor % 10 - GOAL % 10),
                        float(action == previous),
                        reversal,
                        np.log1p(visits[neighbor]),
                        np.log1p(history[neighbor]),
                        np.log1p(edges[state, action]),
                        float(neighbor == GOAL),
                        float(degree == 1 and neighbor != GOAL),
                        degree / 4.0,
                        trial / 9.0 * progress,
                        trial / 9.0 * sr,
                        trial / 9.0 * reversal,
                        step / 45.0 * progress,
                        step / 45.0 * reversal,
                    ]
                )
            if target < 0:
                raise ValueError("Illegal transition in hybrid reference history")
            logits = np.asarray(rows) @ coefficients / temperature[trial]
            chosen_logit = logits[target]
        else:
            logits = beta * v[legal]
            chosen_logit = beta * v[nxt]
        top = logits.max()
        return chosen_logit - top - np.log(np.exp(logits - top).sum())

    for m in range(paths.shape[0]):
        split = int(m >= 5)
        history, edges = np.zeros(100), np.zeros((100, 4))
        for trial, recorded in enumerate(paths[m]):
            path = recorded[recorded >= 0]
            visits, previous, actions = np.zeros(100), 4, []
            visits[path[0]] = 1.0
            for step, (state, nxt) in enumerate(zip(path[:-1], path[1:])):
                legal = allowed[m + 15, state]
                legal = legal[legal >= 0]
                extras = (state, previous, trial, step, visits, history, edges, m + 15)
                base = logp(values, legal, nxt, *extras)
                for d in range(nd):
                    losses[split, d] -= logp(memory[d], legal, nxt, *extras)
                for j, horizon in enumerate(levels["limited_planning"]):
                    losses[split, nd + j] -= (
                        base
                        if horizon < 0
                        else logp(bank[horizon], legal, nxt, *extras)
                    )
                for j, epsilon in enumerate(levels["lapses"]):
                    lp = (
                        base
                        if epsilon == 0
                        else np.log((1 - epsilon) * np.exp(base) + epsilon / len(legal))
                    )
                    losses[split, nd + nk + j] -= lp
                counts[split] += 1
                memory[:, state] += alpha * (gamma * memory[:, nxt] - memory[:, state])
                values[state] += alpha * (gamma * values[nxt] - values[state])
                old = bank.copy()
                bank[1:, state] += alpha * (gamma * old[:-1, nxt] - old[1:, state])
                previous = int(np.flatnonzero(allowed[m + 15, state] == nxt)[0])
                actions.append(previous)
                visits[nxt] += 1.0
            history += visits
            if path[-1] == GOAL:
                for state, action in zip(path[:-1], actions):
                    edges[state, action] += 1.0
            for d, delta in enumerate(levels["memory_decay"]):
                if delta:
                    memory[d] = (1 - delta) * memory[d] + delta * prior
    return losses, counts


def scorer_checks(context):
    """Two focused checks: independent causal replay and exact alpha-zero flatness."""
    grid = candidate_grid()
    model = _model_name(context)
    generated = simulate(
        context, "memory_decay", 0.2, [9021], last_maze=17 if model == "hybrid" else 16
    )
    path = generated[0, 0].copy()
    # Explicitly include an empty first trial; trial-end decay must still occur.
    path[0, 0, 1:] = -1
    args = (
        path,
        context["parameters"][0],
        context["prior"][0],
        context["warm_values"][0],
        context["warm_bank"][0],
        context["allowed"],
    )
    compiled, count = _score_context_one(context, *args[:-1], grid)
    reference, ref_count = _reference_score(
        *args,
        grid["levels"],
        model=model,
        coefficients=context.get("coefficients"),
        temperature=context.get("temperature"),
        distance=context.get("distance"),
        local_only=context.get("local_only", False),
    )
    np.testing.assert_allclose(compiled, reference, atol=1e-9, rtol=1e-12)
    np.testing.assert_array_equal(count, ref_count)
    nd, nk = len(grid["levels"]["memory_decay"]), len(
        grid["levels"]["limited_planning"]
    )
    nulls = [
        int(np.flatnonzero(grid["levels"]["memory_decay"] == 0)[0]),
        nd + int(np.flatnonzero(grid["levels"]["limited_planning"] == -1)[0]),
        nd + nk + int(np.flatnonzero(grid["levels"]["lapses"] == 0)[0]),
    ]
    np.testing.assert_allclose(
        compiled[:, nulls],
        np.repeat(compiled[:, nulls[:1]], len(nulls), axis=1),
        atol=1e-10,
        rtol=0,
    )
    parameters = context["parameters"][0].copy()
    parameters[0] = 0.0
    flat, _ = _score_context_one(
        context,
        path,
        parameters,
        context["prior"][0],
        context["prior"][0],
        context["warm_bank"][0],
        grid,
    )
    np.testing.assert_allclose(
        flat[:, :nd], np.repeat(flat[:, :1], nd, axis=1), atol=1e-10, rtol=0
    )
    return dict(
        status="PASS",
        model=model,
        local_only=model == "hybrid" and bool(context.get("local_only", False)),
        independent_numpy_replay_max_error=float(abs(compiled - reference).max()),
        oracle_generated_mazes=path.shape[0],
        empty_trial_in_oracle=True,
        hybrid_map_history_and_route_features_checked=model == "hybrid"
        and not context.get("local_only", False),
        hybrid_local_history_and_route_features_checked=model == "hybrid"
        and context.get("local_only", False),
        null_aliases_equal=True,
        alpha_zero_delta_profile_range=float(np.ptp(flat[:, :nd], axis=1).max()),
    )


def _json_list(values):
    return json.dumps(
        [float(v) if isinstance(v, (float, np.floating)) else v for v in values],
        separators=(",", ":"),
    )


def _selection(nll, grid):
    """Retain validation minimizers; never select a strength from evaluation."""
    selected, diagnostics = {}, []
    for name in FAMILIES:
        indices = grid["family_indices"][name]
        validation = nll[0, indices]
        minimum = float(validation.min())
        take = validation <= minimum + EXACT_TOL
        near = validation <= minimum + NEAR_NLL
        selected[name] = indices[take]
        worse = validation[~take]
        diagnostics.append(
            dict(
                candidate_family=name,
                selected_levels=_json_list(grid["levels"][name][take].tolist()),
                selected_count=int(take.sum()),
                near_levels=_json_list(grid["levels"][name][near].tolist()),
                near_count=int(near.sum()),
                validation_min_nll=minimum,
                validation_profile_range=float(np.ptp(validation)),
                validation_next_distinct_gap=(
                    float(worse.min() - minimum) if len(worse) else None
                ),
                evaluation_selected_nll_min=float(nll[1, indices[take]].min()),
                evaluation_selected_nll_max=float(nll[1, indices[take]].max()),
                evaluation_profile_range=float(np.ptp(nll[1, indices])),
            )
        )
    return selected, diagnostics


def _winner_sets(nll, selected, grid):
    """Propagate all validation-tie resolutions, without evaluation tie-breaking."""
    exact, near, gaps = set(), set(), []
    resolutions = 0
    for choices in product(*(selected[name] for name in FAMILIES)):
        indices = np.unique(np.asarray((0, *choices), dtype=int))
        scores = nll[1, indices]
        minimum = scores.min()
        labels = [grid["candidates"][i][0] for i in indices]
        exact.update(
            label
            for label, value in zip(labels, scores)
            if value <= minimum + EXACT_TOL
        )
        near.update(
            label for label, value in zip(labels, scores) if value <= minimum + NEAR_NLL
        )
        # There is at most one candidate per non-null family in each resolution.
        ordered = np.sort(scores)
        if len(ordered) > 1:
            gaps.append(float(ordered[1] - ordered[0]))
        resolutions += 1
    return (
        dict(
            winner_set=_json_list(sorted(exact)),
            near_winner_set=_json_list(sorted(near)),
            predicted_mechanism=next(iter(exact)) if len(exact) == 1 else "ambiguous",
            validation_tie_resolutions=resolutions,
            evaluation_top_two_gap_min=min(gaps) if gaps else None,
            evaluation_top_two_gap_max=max(gaps) if gaps else None,
        ),
        exact,
    )


def _session_rows(nll, counts, metadata, grid, alpha_zero=False):
    selected, profiles = _selection(nll, grid)
    outcome, exact = _winner_sets(nll, selected, grid)
    family, level = metadata["generating_mechanism"], metadata["generating_level"]
    row = dict(
        metadata,
        **outcome,
        actions_validation=int(counts[0]),
        actions_evaluation=int(counts[1]),
        evaluation_baseline_nll=float(nll[1, 0]),
        mechanism_truth_in_winner_set=family in exact,
        mechanism_unique_correct=len(exact) == 1 and family in exact,
        alpha_zero_memory_invariance=bool(alpha_zero),
        strength_selected_levels="[]",
        strength_exact_in_set=None,
        strength_unique_exact=None,
        strength_grid_rank_error_min=None,
        strength_grid_rank_error_max=None,
        finite_k_rank_error_min=None,
        finite_k_rank_error_max=None,
        horizon_infinity_in_selected_set=None,
        horizon_finite_infinite_confusion=None,
    )
    if family in FAMILIES:
        levels, indices = grid["levels"][family], grid["family_indices"][family]
        chosen_mask = np.isin(indices, selected[family])
        chosen_levels = levels[chosen_mask]
        true_mask = np.isclose(levels, level, rtol=0, atol=1e-12)
        if true_mask.sum() != 1:
            raise ValueError(
                "Generating strength must be included in its recovery grid"
            )
        true_rank = int(np.flatnonzero(true_mask)[0])
        ranks = np.flatnonzero(chosen_mask)
        in_set = bool(np.any(np.isclose(chosen_levels, level, rtol=0, atol=1e-12)))
        row.update(
            strength_selected_levels=_json_list(chosen_levels.tolist()),
            strength_exact_in_set=in_set,
            strength_unique_exact=in_set and len(chosen_levels) == 1,
            strength_grid_rank_error_min=int(abs(ranks - true_rank).min()),
            strength_grid_rank_error_max=int(abs(ranks - true_rank).max()),
        )
        if family == "limited_planning":
            finite_levels = levels[levels >= 0]
            finite_chosen = chosen_levels[chosen_levels >= 0]
            row.update(
                horizon_infinity_in_selected_set=bool(np.any(chosen_levels < 0)),
                horizon_finite_infinite_confusion=bool(
                    np.any((chosen_levels < 0) != (level < 0))
                ),
            )
            if level >= 0 and len(finite_chosen):
                rank = int(np.flatnonzero(finite_levels == level)[0])
                errors = [
                    abs(int(np.flatnonzero(finite_levels == v)[0]) - rank)
                    for v in finite_chosen
                ]
                row.update(
                    finite_k_rank_error_min=min(errors),
                    finite_k_rank_error_max=max(errors),
                )
    return row, [dict(metadata, **profile) for profile in profiles]


def _rate_interval(values, pooled=False):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if pooled:
        # Each pooled seed cohort contributes one independent binary outcome.
        # Wilson remains informative when all finite-sample outcomes agree.
        if not np.all((values == 0.0) | (values == 1.0)):
            raise ValueError("Pooled recovery intervals require binary cohort outcomes")
        n = len(values)
        z = float(norm.ppf(0.975))
        denominator = 1.0 + z * z / n
        center = (mean + z * z / (2 * n)) / denominator
        half = z * np.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / denominator
        return dict(mean=mean, low=float(center - half), high=float(center + half))
    half = (
        float(
            student_t.ppf(0.975, len(values) - 1)
            * values.std(ddof=1)
            / np.sqrt(len(values))
        )
        if len(values) > 1
        else None
    )
    return dict(
        mean=mean,
        low=None if half is None else mean - half,
        high=None if half is None else mean + half,
    )


def _summarize(frame):
    models = frame.model.unique().tolist() if "model" in frame else ["hybrid"]
    if len(models) != 1:
        raise ValueError(
            "Summarize each base model separately; do not pool SR and hybrid recovery"
        )
    truth_order = ["baseline", *FAMILIES]
    prediction_order = [*truth_order, "ambiguous"]
    confusion = {}
    for unit, group in frame.groupby("unit", sort=False):
        counts = np.array(
            [
                [
                    int(
                        (
                            (group.generating_mechanism == a)
                            & (group.predicted_mechanism == b)
                        ).sum()
                    )
                    for b in prediction_order
                ]
                for a in truth_order
            ]
        )
        totals = counts.sum(axis=1, keepdims=True)
        proportions = np.divide(
            counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0
        )
        confusion[unit] = dict(
            truth_order=truth_order,
            prediction_order=prediction_order,
            counts=counts.tolist(),
            row_proportions=proportions.tolist(),
        )
    conditions = []
    metrics = (
        "mechanism_unique_correct",
        "mechanism_truth_in_winner_set",
        "strength_exact_in_set",
        "strength_unique_exact",
    )
    for keys, group in frame.groupby(
        ["condition_id", "generating_mechanism", "generating_level", "unit"], sort=False
    ):
        row = dict(
            zip(
                ("condition_id", "generating_mechanism", "generating_level", "unit"),
                keys,
            )
        )
        row["model"] = models[0]
        row.update(
            sessions=len(group), seed_cohorts=int(group.seed.nunique()), rates={}
        )
        for metric in metrics:
            valid = group.dropna(subset=[metric]).copy()
            if len(valid):
                valid[metric] = valid[metric].astype(float)
                row["rates"][metric] = _rate_interval(
                    valid.groupby("seed")[metric].mean().to_numpy(),
                    pooled=row["unit"] == "pooled",
                )
        conditions.append(row)
    return confusion, conditions


def _normalize_conditions(generating_conditions):
    result, seen = [], set()
    for condition in (
        DEFAULT_CONDITIONS if generating_conditions is None else generating_conditions
    ):
        if isinstance(condition, dict):
            mechanism = condition.get(
                "mechanism", condition.get("generating_mechanism")
            )
            level = condition.get("level", condition.get("generating_level"))
        else:
            mechanism, level = condition
        level = float(level)
        if mechanism in FAMILIES and level == NULL_LEVELS[mechanism]:
            mechanism, level = "baseline", 0.0
        if mechanism not in ("baseline", *FAMILIES):
            raise ValueError(f"Unknown generating mechanism: {mechanism}")
        if mechanism == "baseline" and level != 0:
            raise ValueError("Baseline level must be zero")
        if mechanism in FAMILIES and not np.any(
            np.isclose(MODULES[mechanism].RECOVERY_LEVELS, level, atol=1e-12, rtol=0)
        ):
            raise ValueError(f"Generating level absent from {mechanism} recovery grid")
        key = (mechanism, level)
        if key not in seen:
            result.append(key)
            seen.add(key)
    if not result:
        raise ValueError("At least one generating condition is required")
    return result


def run_recovery(context, output_dir, generating_conditions=None, seeds=RECOVERY_SEEDS):
    """Generate, recover, and save final session outcomes and summaries.

    Pooled rows estimate a shared mechanism/strength across all 18 fixed anchors;
    they are explicitly separate from individual recovery. No trajectory archive or
    action-probability arrays are written. Generating path hashes permit replay.
    """
    output = Path(output_dir)
    model = _model_name(context)
    local_only = model == "hybrid" and bool(context.get("local_only", False))
    conditions = _normalize_conditions(generating_conditions)
    seeds = np.asarray(seeds, dtype=np.int64)
    if seeds.ndim != 1 or not len(seeds) or len(np.unique(seeds)) != len(seeds):
        raise ValueError("Recovery seeds must be a nonempty unique vector")
    grid, checks = candidate_grid(), scorer_checks(context)
    rows, provenance = [], []
    for mechanism, level in conditions:
        condition_id = f"{mechanism}:{level:g}"
        simulated_family = "memory_decay" if mechanism == "baseline" else mechanism
        paths = simulate(context, simulated_family, level, seeds)
        audited = audit_paths(paths, context)
        losses, counts, _ = score_paths(context, paths, grid)
        provenance.append(
            dict(
                model=model,
                condition_id=condition_id,
                generating_mechanism=mechanism,
                generating_level=level,
                path_sha256=path_digest(paths),
                generated_trials=audited,
            )
        )
        for j, seed in enumerate(seeds):
            common = dict(
                model=model,
                condition_id=condition_id,
                generating_mechanism=mechanism,
                generating_level=level,
                seed=int(seed),
            )
            for p in range(paths.shape[0]):
                metadata = dict(
                    common,
                    unit="individual",
                    participant=p + 1,
                    path_sha256=path_digest(paths[p, j]),
                )
                row, _ = _session_rows(
                    losses[p, j],
                    counts[p, j],
                    metadata,
                    grid,
                    alpha_zero=context["parameters"][p, 0] == 0
                    and np.array_equal(context["warm_values"][p], context["prior"][p]),
                )
                rows.append(row)
            metadata = dict(
                common,
                unit="pooled",
                participant=0,
                path_sha256=path_digest(paths[:, j]),
            )
            row, _ = _session_rows(
                losses[:, j].sum(axis=0), counts[:, j].sum(axis=0), metadata, grid
            )
            rows.append(row)
        print(
            f"Recovery {model} {condition_id}: {paths.shape[0]*len(seeds)} individual sessions; all histories scored",
            flush=True,
        )
    frame = pd.DataFrame(rows)
    confusion, condition_summaries = _summarize(frame)
    summary = dict(
        model=model,
        status="EXPLORATORY",
        execution_status="COMPLETE",
        numerical_checks=checks,
        protocol=dict(
            model=model,
            train_mazes=[1, 15],
            strength_selection_mazes=[16, 20],
            mechanism_evaluation_mazes=[21, 25],
            seeds=seeds.tolist(),
            architecture_comparison="Recovery candidates share the generating architecture; SR and Hybrid are analyzed separately",
            generating_conditions=[
                dict(mechanism=family, level=level) for family, level in conditions
            ],
            local_only=local_only,
            policy_source=context.get("policy_source"),
            policy_sha256=context.get("policy_sha256"),
            fixed_parameters="Phase06 participant alpha/gamma/beta; never refitted",
            hybrid_parameters=(
                "Saved policy coefficients and trial temperatures frozen; no refit"
                if model == "hybrid"
                else "not used"
            ),
            policy=(
                ("Local-feature Hybrid" if local_only else "Phase06 full-map Hybrid")
                + "; delta and finite horizon affect SR features only; epsilon mixes the final hybrid distribution"
                if model == "hybrid"
                else "Pure SR legal-action softmax with fixed participant beta"
            ),
            information=(
                (
                    "Current legal moves, known goal coordinates, informative SR prior, heading, visits and successful-route memory; no full-layout policy input"
                    if local_only
                    else "Full-map shortest distances, heading, visits and successful-route memory remain available"
                )
                if model == "hybrid"
                else "SR prior and legal current actions; no full-map distance feature"
            ),
            candidate_levels={name: grid["levels"][name].tolist() for name in FAMILIES},
            initialization="human training-only warmup; each candidate replays all generated maze16--25 transitions",
            intervention_onset="maze16; after-trial decay includes empty and unsuccessful trials",
            null_class="delta0 = horizon infinity(-1) = epsilon0, collapsed to baseline",
            validation_tie_tolerance_total_nll=EXACT_TOL,
            tie_rule="retain exact validation minimizer sets; evaluation winner union over every possible fixed tie resolution",
            near_tie_total_nll=NEAR_NLL,
            near_tie_interpretation="descriptive likelihood band, not a confidence region or identifiability test",
            strength_recovery="correct-family validation minimizer exact-in-set and unique-exact; discrete grid resolution",
            pooled_interpretation="one common mechanism/strength over the 18 fixed participants, distinct from individual recovery",
            interval="Individual: 95% Student-t Monte Carlo interval over matched seed-cohort mean rates, not clipped to [0,1]. Pooled: 95% Wilson interval over independent binary seed-cohort classifications. Both condition on fixed anchors and mazes.",
            population_generalization="not tested",
            prior_phase4_recovery="FAIL unchanged",
        ),
        individual_sessions=int((frame.unit == "individual").sum()),
        pooled_sessions=int((frame.unit == "pooled").sum()),
        generated_trials=sum(item["generated_trials"] for item in provenance),
        alpha_zero_delta_uninformative_participants=[
            p + 1
            for p in range(len(context["parameters"]))
            if context["parameters"][p, 0] == 0
            and np.array_equal(context["warm_values"][p], context["prior"][p])
        ],
        generating_paths=provenance,
        mechanism_confusion=confusion,
        condition_summaries=condition_summaries,
        limitations=[
            "Finite-sample, fixed-anchor grid recovery does not establish general identifiability.",
            (
                "Hybrid delta/horizon constraints affect only its SR branch; retained non-SR features can mask or compensate for that change."
                if model == "hybrid"
                else "Baseline navigation is near the timeout floor; decay toward the pretrained prior may improve performance."
            ),
            "Finite horizon changes value magnitude as well as predictive reach while beta remains fixed.",
            "Recovery is conditional on the selected architecture, fixed participant anchors and policy, mazes, and candidate grid.",
            "Behavior matching must come from the separate frozen validation calibration; this recovery scorer does not establish matched severity.",
        ],
    )
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "recovery_sessions.csv", index=False)
    save_json(output / "recovery_summary.json", summary)
    return summary
