"""Independent likelihood and selection checks for simultaneous constraints."""

from pathlib import Path
import json
import runpy

import numpy as np
import pytest

from ccm.data import GOAL


@pytest.fixture(scope="module")
def scripted_history():
    previous = runpy.run_path(
        str(Path(__file__).with_name("test_phase8_forgetting_recovery.py"))
    )
    return previous["scripted_history"].__wrapped__()


def full_matrix_mixture_oracle(context, initial, paths, deltas, epsilons):
    """Explicit logits, full SR matrices, count memories and lapse mixture.

    Uses no production feature, probability, learning or forgetting helpers.
    The supplied record contains successful detours, timeouts and empty trials.
    """
    alpha, gamma, beta = context["parameters"][0]
    identity = np.eye(100)
    losses = np.zeros((2, len(deltas), len(epsilons)))
    counts = np.array([(paths[:5, :, 1:] >= 0).sum(), (paths[5:, :, 1:] >= 0).sum()])
    for d, delta in enumerate(deltas):
        matrix = initial.copy()
        for maze, maze_paths in enumerate(paths):
            history, edges = np.zeros(100), np.zeros((100, 4))
            for trial, padded in enumerate(maze_paths):
                path = padded[padded >= 0].tolist()
                visits, previous = np.zeros(100), 4
                visits[path[0]] = 1
                for step, (state, nxt) in enumerate(zip(path[:-1], path[1:])):
                    logits, chosen = [], None
                    md = abs(state // 10 - GOAL // 10) + abs(state % 10 - GOAL % 10)
                    for action, neighbor in enumerate(
                        context["allowed"][maze + 15, state]
                    ):
                        if neighbor < 0:
                            continue
                        if neighbor == nxt:
                            chosen, observed_action = len(logits), action
                        reverse = float(previous < 4 and action == (previous + 2) % 4)
                        sr = beta * (matrix[neighbor, GOAL] - matrix[state, GOAL])
                        x = np.zeros(16)
                        x[0] = sr
                        x[2] = (
                            md
                            - abs(neighbor // 10 - GOAL // 10)
                            - abs(neighbor % 10 - GOAL % 10)
                        )
                        x[3] = float(action == previous)
                        x[4] = reverse
                        x[5] = np.log1p(visits[neighbor])
                        x[6] = np.log1p(history[neighbor])
                        x[7] = np.log1p(edges[state, action])
                        x[8] = float(neighbor == GOAL)
                        x[12], x[13], x[15] = (
                            trial / 9 * sr,
                            trial / 9 * reverse,
                            step / 45 * reverse,
                        )
                        logits.append(
                            x @ context["coefficients"] / context["temperature"][trial]
                        )
                    assert chosen is not None
                    logits = np.asarray(logits)
                    top = logits.max()
                    logp = logits[chosen] - top - np.log(np.exp(logits - top).sum())
                    for e, epsilon in enumerate(epsilons):
                        if epsilon == 0:
                            mixed = logp
                        elif epsilon == 1:
                            mixed = -np.log(len(logits))
                        else:
                            mixed = np.logaddexp(
                                np.log1p(-epsilon) + logp,
                                np.log(epsilon) - np.log(len(logits)),
                            )
                        losses[int(maze >= 5), d, e] -= mixed
                    matrix[state] += alpha * (
                        identity[state] + gamma * matrix[nxt] - matrix[state]
                    )
                    visits[nxt] += 1
                    previous = observed_action
                history += visits
                if path[-1] == GOAL:
                    for state, nxt in zip(path[:-1], path[1:]):
                        action = np.flatnonzero(
                            context["allowed"][maze + 15, state] == nxt
                        )[0]
                        edges[state, action] += 1
                history *= 1 - delta
                edges *= 1 - delta
                matrix = (1 - delta) * matrix + delta * identity
    return losses, counts


def score(context, paths, deltas, epsilons):
    from phase_08_mechanism_checks.joint_constraints_recovery.recovery import _score_one

    return _score_one(
        paths,
        context["parameters"][0],
        context["warm_values"][0],
        context["allowed"],
        context["coefficients"],
        context["temperature"],
        np.asarray(deltas, dtype=float),
        np.asarray(epsilons, dtype=float),
    )


def test_joint_replay_matches_full_matrix_mixture_oracle(scripted_history):
    context, matrix, paths = scripted_history
    deltas, epsilons = np.array([0, 0.05, 0.5, 1]), np.array([0, 0.05, 0.35, 1])
    expected, expected_counts = full_matrix_mixture_oracle(
        context, matrix, paths, deltas, epsilons
    )
    actual, counts = score(context, paths, deltas, epsilons)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(counts, expected_counts)
    assert counts.tolist() == [280, 280]


def test_zero_axes_reproduce_both_previous_scorers(scripted_history):
    from phase_07_cognitive_constraints.recovery import _score_one_hybrid
    from phase_08_mechanism_checks.forgetting_recovery.recovery import (
        _score_one as forgetting_score,
    )

    context, _, paths = scripted_history
    deltas, epsilons = np.array([0, 0.05, 0.5]), np.array([0, 0.05, 0.35, 0.8])
    actual, counts = score(context, paths, deltas, epsilons)
    forgetting, forgetting_counts = forgetting_score(
        paths,
        context["parameters"][0],
        context["warm_values"][0],
        context["allowed"],
        context["coefficients"],
        context["temperature"],
        np.repeat(deltas[:, None], 3, axis=1),
    )
    np.testing.assert_array_equal(actual[:, :, 0], forgetting)
    np.testing.assert_array_equal(counts, forgetting_counts)
    previous, previous_counts = _score_one_hybrid(
        paths,
        context["parameters"][0],
        context["prior"][0],
        context["warm_values"][0],
        context["warm_bank"][0],
        context["allowed"],
        context["distance"],
        context["coefficients"],
        context["temperature"],
        True,
        np.array([0.0]),
        np.array([-1]),
        epsilons,
    )
    np.testing.assert_allclose(actual[:, 0, :], previous[:, 2:], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(counts, previous_counts)


def test_full_lapses_hide_forgetting_and_forced_actions_remain_certain(
    scripted_history,
):
    context, _, paths = scripted_history
    values, _ = score(context, paths, [0, 0.05, 0.5, 1], [1])
    np.testing.assert_array_equal(values, np.repeat(values[:, :1], 4, axis=1))
    forced = dict(context)
    forced["allowed"] = context["allowed"].copy()
    forced["allowed"][:, 32, 3] = -1
    forced_paths = np.full_like(paths, -1)
    forced_paths[..., :3] = [31, 32, GOAL]
    values, counts = score(forced, forced_paths, [0, 0.5, 1], [0, 0.35, 1])
    np.testing.assert_allclose(values, 0, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(counts, [100, 100])


def test_rare_observed_action_uses_stable_log_mixture(scripted_history):
    context, _, paths = scripted_history
    rare = dict(context)
    rare["coefficients"] = np.zeros(16)
    rare["coefficients"][8] = -10000
    rare["temperature"] = np.ones(10)
    record = np.full_like(paths, -1)
    record[..., :2] = [32, GOAL]
    values, counts = score(rare, record, [0, 0.5], [0, 0.05, 1])
    expected = np.array([500000.0, -50 * np.log(0.05 / 2), 50 * np.log(2)])
    np.testing.assert_allclose(
        values, np.broadcast_to(expected, values.shape), atol=1e-8, rtol=0
    )
    np.testing.assert_array_equal(counts, [50, 50])
    assert np.isfinite(values).all()


def test_candidate_order_prefix_and_input_state_are_isolated(scripted_history):
    context, _, paths = scripted_history
    frozen = {k: v.copy() for k, v in context.items() if isinstance(v, np.ndarray)}
    original_paths = paths.copy()
    deltas, epsilons = np.array([0, 0.05, 0.5]), np.array([0, 0.05, 0.35])
    values, counts = score(context, paths, deltas, epsilons)
    shuffled, shuffled_counts = score(
        context, paths, deltas[::-1].copy(), epsilons[::-1].copy()
    )
    np.testing.assert_array_equal(values[:, ::-1, ::-1], shuffled)
    np.testing.assert_array_equal(counts, shuffled_counts)
    altered = paths.copy()
    altered[5:, 1] = -1
    altered[5:, 1, :2] = [32, GOAL]
    changed, changed_counts = score(context, altered, deltas, epsilons)
    np.testing.assert_array_equal(values[0], changed[0])
    assert counts[0] == changed_counts[0]
    assert counts[1] != changed_counts[1]
    assert not np.allclose(values[1], changed[1])
    np.testing.assert_array_equal(paths, original_paths)
    for key, value in frozen.items():
        np.testing.assert_array_equal(context[key], value)


def test_canonical_boundaries_and_calibration_ties_do_not_invent_joint_effects():
    from phase_08_mechanism_checks.joint_constraints_recovery.recovery import (
        candidate_grid,
        select_session,
    )

    grid = candidate_grid()
    assert len(grid["pairs"]) == 110
    assert len({tuple(pair) for pair in grid["pairs"]}) == 110
    assert np.max(grid["pairs"][:, 1]) == 0.8
    assert grid["candidates"][0] == ("baseline", 0.0, 0.0)
    memory = grid["candidates"].index(("all_memory", 0.5, 0.0))
    lapse = grid["candidates"].index(("lapses", 0.0, 0.35))
    joint = grid["candidates"].index(("joint", 0.5, 0.35))
    # The joint fit is allowed to select a boundary. It then denotes only the
    # nonzero component, rather than artificial evidence of a joint mechanism.
    nll = np.full((2, len(grid["candidates"])), 100.0)
    nll[0, memory] = 0
    nll[0, lapse] = 1
    nll[1, [0, memory, lapse]] = [10, 1, 5]
    outcome, selected = select_session(nll, grid)
    assert outcome["predicted_mechanism"] == "all_memory"
    np.testing.assert_array_equal(selected["joint"], [memory])
    # A tied calibration fit cannot be decided by the better evaluation score.
    nll[0, joint] = 0
    nll[1, [memory, joint]] = [5, 1]
    tied, selected = select_session(nll, grid)
    assert tied["predicted_mechanism"] == "ambiguous"
    assert set(json.loads(tied["winner_set"])) == {"all_memory", "lapses", "joint"}
    # Every family selecting the shared null yields a single baseline label.
    nll[0] = 1
    nll[0, 0] = 0
    null, _ = select_session(nll, grid)
    assert null["predicted_mechanism"] == "baseline"
    assert json.loads(null["winner_pairs"]) == [[0.0, 0.0]]


def test_illegal_transition_is_rejected(scripted_history):
    context, _, paths = scripted_history
    invalid = paths.copy()
    invalid[0, 0, 1] = 40
    with pytest.raises(ValueError, match="[Ii]llegal"):
        score(context, invalid, [0, 0.5], [0, 0.35])


def test_parameter_marginals_pairs_and_complete_recovery_are_distinct():
    from phase_08_mechanism_checks.joint_constraints_recovery.recovery import (
        analyze,
        candidate_grid,
    )

    grid = candidate_grid()
    joint = grid["candidates"].index(("joint", 0.5, 0.35))
    other_epsilon = grid["candidates"].index(("joint", 0.5, 0.5))
    memory = grid["candidates"].index(("all_memory", 0.5, 0.0))
    lapse = grid["candidates"].index(("lapses", 0.0, 0.35))
    nll = np.full((2, len(grid["pairs"])), 100.0)
    nll[0, [memory, lapse, joint]] = [1, 1, 0]
    nll[1, [0, memory, lapse, joint]] = [20, 10, 1, 5]

    def analyze_one(scores, generating=("joint", 0.5, 0.35)):
        losses = np.broadcast_to(scores, (1, 2, 2, *scores.shape)).copy()
        counts = np.full(losses.shape[:-1], 500)
        return analyze(losses, counts, (17, 41), (generating,), grid)[0]

    # Conditional parameter recovery can succeed while mechanism selection fails.
    rows = analyze_one(nll)
    assert rows.delta_unique_exact.all() and rows.epsilon_unique_exact.all()
    assert rows.parameters_unique_exact.all()
    assert not rows.mechanism_unique_correct.any()
    assert not rows.complete_recovery.any()

    # Complete recovery requires the actual evaluation winner to have both
    # correct rates, not merely a correct fit within the supplied true family.
    nll[1, joint] = 0
    rows = analyze_one(nll)
    assert rows.mechanism_unique_correct.all()
    assert rows.complete_recovery.all()
    assert all(json.loads(value) == [[0.5, 0.35]] for value in rows.winner_pairs)

    # Tied pairs can determine one marginal without identifying the other.
    nll[0, other_epsilon] = 0
    nll[1, [lapse, joint, other_epsilon]] = [10, 1, 1]
    rows = analyze_one(nll)
    assert rows.mechanism_unique_correct.all()
    assert rows.delta_unique_exact.all()
    assert not rows.epsilon_unique_exact.any()
    assert rows.parameters_exact_in_set.all()
    assert not rows.parameters_unique_exact.any()
    assert not rows.complete_recovery.any()
    assert all(
        json.loads(value) == [[0.5, 0.35], [0.5, 0.5]] for value in rows.winner_pairs
    )

    # A single-constraint family must not get credit for its fixed-zero component.
    rows = analyze_one(nll, ("all_memory", 0.5, 0.0))
    assert rows.delta_unique_exact.all()
    assert rows.epsilon_unique_exact.isna().all()
    assert rows.epsilon_error_min.isna().all()

    nll[0] = 1
    nll[0, 0] = 0
    rows = analyze_one(nll, ("baseline", 0.0, 0.0))
    assert rows.complete_recovery.all()
    assert rows.delta_unique_exact.isna().all()
    assert rows.epsilon_unique_exact.isna().all()
