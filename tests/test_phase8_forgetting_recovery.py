"""Independent replay and split-isolation checks for new forgetting recovery."""

from pathlib import Path
import json
import runpy

import numpy as np
import pytest

from ccm.data import GOAL


@pytest.fixture(scope="module")
def scripted_history():
    old = runpy.run_path(str(Path(__file__).with_name("test_all_memory_forgetting.py")))
    context, matrix, trials = old["_scripted_context"]()
    # A successful detour must contribute both detour edges to route memory.
    trials[2] = [32, 31, 32, GOAL]
    context["coefficients"] = np.array(
        [1.1, 0, 0.15, 0.3, -0.4, -0.25, 0.45, 0.8, 0.5, 0, 0, 0, 0.1, -0.1, 0, 0.2]
    )
    context["temperature"] = np.linspace(0.8, 1.2, 10)
    paths = np.full((10, 10, 46), -1, dtype=np.int16)
    for maze in range(10):
        for trial, path in enumerate(trials):
            paths[maze, trial, : len(path)] = path
    return context, matrix, paths


def full_matrix_oracle(context, initial, paths, rates):
    """Full SR matrices and explicit legal-action logits, independent of scorer.

    This oracle never calls the production feature builder, SR update, forgetting
    helper, softmax, or new scoring code. All observations are scored before TD.
    """
    alpha, gamma, beta = context["parameters"][0]
    coefficients, temperature = context["coefficients"], context["temperature"]
    identity = np.eye(100)
    losses = np.zeros((2, len(rates)))
    counts = np.array([(paths[:5, :, 1:] >= 0).sum(), (paths[5:, :, 1:] >= 0).sum()])
    for candidate, (sr_delta, route_delta, history_delta) in enumerate(rates):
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
                            chosen = len(logits)
                            observed_action = action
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
                        logits.append(x @ coefficients / temperature[trial])
                    assert chosen is not None
                    logits = np.array(logits)
                    top = logits.max()
                    losses[int(maze >= 5), candidate] += (
                        top + np.log(np.exp(logits - top).sum()) - logits[chosen]
                    )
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
                history *= 1 - history_delta
                edges *= 1 - route_delta
                matrix = (1 - sr_delta) * matrix + sr_delta * identity
    return losses, counts


def score(context, paths, rates):
    from phase_08_mechanism_checks.forgetting_recovery.recovery import _score_one

    return _score_one(
        paths,
        context["parameters"][0],
        context["warm_values"][0],
        context["allowed"],
        context["coefficients"],
        context["temperature"],
        rates,
    )


def test_compiled_replay_matches_independent_full_matrix_and_count_oracle(
    scripted_history,
):
    context, matrix, paths = scripted_history
    rates = np.array([[0, 0, 0], [0.05, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1]])
    expected, expected_counts = full_matrix_oracle(context, matrix, paths, rates)
    actual, counts = score(context, paths, rates)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(counts, expected_counts)
    # Includes all 45 timeout moves, loop edges, and zero-action goal-start trials.
    assert counts.tolist() == [280, 280]


def test_null_aliases_match_previous_recovery_without_changing_inputs(scripted_history):
    from phase_07_cognitive_constraints.recovery import _score_one_hybrid
    from phase_08_mechanism_checks.forgetting_recovery.recovery import candidate_grid

    context, _, paths = scripted_history
    grid = candidate_grid()
    assert grid["candidates"][0] == ("baseline", 0.0)
    assert np.sum(np.all(grid["rates"] == 0, axis=1)) == 1
    for indices in grid["family_indices"].values():
        assert indices[0] == 0
    frozen = {
        name: value.copy()
        for name, value in context.items()
        if isinstance(value, np.ndarray)
    }
    original_paths = paths.copy()
    actual, counts = score(context, paths, grid["rates"])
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
        np.array([0.0]),
    )
    np.testing.assert_allclose(actual[:, 0], previous[:, 0], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(counts, previous_counts)
    np.testing.assert_array_equal(paths, original_paths)
    for name, value in frozen.items():
        np.testing.assert_array_equal(context[name], value)


def test_candidate_order_and_evaluation_suffix_cannot_change_earlier_scores(
    scripted_history,
):
    from phase_08_mechanism_checks.forgetting_recovery.recovery import candidate_grid

    context, _, paths = scripted_history
    rates = candidate_grid()["rates"]
    original, counts = score(context, paths, rates)
    permutation = np.arange(len(rates))[::-1].copy()
    shuffled, shuffled_counts = score(context, paths, rates[permutation])
    np.testing.assert_array_equal(original[:, permutation], shuffled)
    np.testing.assert_array_equal(counts, shuffled_counts)
    modified = paths.copy()
    modified[5:, 1, :] = -1
    modified[5:, 1, :2] = [32, GOAL]
    changed, changed_counts = score(context, modified, rates)
    np.testing.assert_array_equal(original[0], changed[0])
    assert counts[0] == changed_counts[0]
    assert counts[1] != changed_counts[1]
    assert not np.allclose(original[1], changed[1])


def test_zero_learning_rate_does_not_imply_identity_forgetting_is_uninformative(
    scripted_history,
):
    context, matrix, paths = scripted_history
    context = dict(context)
    context["parameters"] = context["parameters"].copy()
    context["parameters"][0, 0] = 0
    rates = np.array([[0, 0, 0], [0.5, 0, 0]])
    actual, counts = score(context, paths, rates)
    expected, expected_counts = full_matrix_oracle(context, matrix, paths, rates)
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(counts, expected_counts)
    assert abs(actual[0, 0] - actual[0, 1]) > 1e-3


def test_illegal_observed_move_is_rejected(scripted_history):
    context, _, paths = scripted_history
    invalid = paths.copy()
    invalid[0, 0, 1] = 40
    with pytest.raises(ValueError, match="[Ii]llegal"):
        score(context, invalid, np.zeros((1, 3)))


def test_calibration_ties_are_propagated_without_evaluation_strength_selection():
    from phase_08_mechanism_checks.forgetting_recovery.recovery import (
        candidate_grid,
        select_session,
    )

    grid = candidate_grid()
    first_sr, second_sr = grid["family_indices"]["sr_forgetting"][1:3]
    first_all = grid["family_indices"]["all_memory"][1]
    nll = np.full((2, len(grid["candidates"])), 100.0)
    nll[0, [first_sr, second_sr, first_all]] = 0
    nll[1, [0, first_sr, second_sr, first_all]] = [10, 1, 15, 5]
    outcome, selected = select_session(nll, grid)
    np.testing.assert_array_equal(selected["sr_forgetting"], [first_sr, second_sr])
    assert outcome["predicted_mechanism"] == "ambiguous"
    assert set(json.loads(outcome["winner_set"])) == {"sr_forgetting", "all_memory"}
    # An unselected strength's excellent evaluation fit cannot enter comparison.
    nll[1, grid["family_indices"]["sr_forgetting"][3]] = -1000
    unchanged, selected_again = select_session(nll, grid)
    assert unchanged == outcome
    for family in selected:
        np.testing.assert_array_equal(selected[family], selected_again[family])
    # When both families select their null, it is one baseline, not two labels.
    nll[0] = 1
    nll[0, 0] = 0
    null, _ = select_session(nll, grid)
    assert null["predicted_mechanism"] == "baseline"
    assert json.loads(null["winner_set"]) == ["baseline"]


def test_correct_family_strength_recovery_is_separate_from_joint_recovery():
    from phase_08_mechanism_checks.forgetting_recovery.recovery import (
        analyze,
        candidate_grid,
    )

    grid = candidate_grid()
    sr = grid["candidates"].index(("sr_forgetting", 0.5))
    all_memory = grid["candidates"].index(("all_memory", 0.2))
    nll = np.full((2, len(grid["candidates"])), 100.0)
    nll[0, [sr, all_memory]] = 0
    nll[1, [0, sr, all_memory]] = [20, 10, 5]
    losses = np.broadcast_to(nll, (1, 2, 2, *nll.shape)).copy()
    counts = np.full(losses.shape[:-1], 500)
    sessions, summary = analyze(
        losses, counts, (17, 41), (("sr_forgetting", 0.5),), grid
    )
    assert len(sessions) == 4
    assert sessions.strength_unique_exact.all()
    assert not sessions.mechanism_unique_correct.any()
    assert not sessions.joint_unique_correct.any()
    values = summary.set_index("metric")["mean"]
    assert values["strength_unique_exact"] == 1
    assert values["mechanism_unique_correct"] == values["joint_unique_correct"] == 0
