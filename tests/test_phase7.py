"""Independent mechanism oracles, baseline parity, and causal rollout checks."""
from collections import deque
from dataclasses import replace
import json

import numpy as np
import pytest

from ccm.data import GOAL, allowed_next
from ccm.navigation_baselines import capped_trials, simulate_baseline
from ccm.sr import initial_representation, initial_values
from phase_06_behavior.src.features import distances
from phase_06_behavior.src.simulation import initial_memories, simulate as simulate_phase6_hybrid
from phase_07_cognitive_constraints import common
from phase_07_cognitive_constraints import lapses as lapse
from phase_07_cognitive_constraints import limited_planning as planning
from phase_07_cognitive_constraints import memory_decay as decay


SEEDS = (17, 41)


@pytest.fixture(scope='module')
def context():
    return common.prepare_context(max_horizon=32, model='pure_sr')


@pytest.fixture(scope='module')
def phase6_paths(context):
    return simulate_baseline(context['dataset'], 'sr', context['parameters'], SEEDS)


@pytest.fixture(scope='module')
def random_short(context):
    return common.simulate(context, lapse.NAME, 1., SEEDS, last_maze=16)


@pytest.fixture(scope='module')
def hybrid_context():
    return common.prepare_context(max_horizon=32)


@pytest.fixture(scope='module')
def full_map_hybrid_context():
    return common.prepare_context(max_horizon=32, model='hybrid', full_map=True)


def test_all_unconstrained_anchors_exactly_reproduce_phase6(context, phase6_paths):
    for mechanism, level in ((decay.NAME, 0.), (planning.NAME, -1), (lapse.NAME, 0.)):
        actual = common.simulate(context, mechanism, level, SEEDS)
        np.testing.assert_array_equal(actual, phase6_paths)
        assert common.audit_paths(actual, context) == 18 * 2 * 10 * 10


def test_repeat_seed_order_and_private_state_are_isolated(context):
    keys = ('parameters', 'prior', 'warm_values', 'warm_bank', 'starts', 'allowed')
    before = {key: context[key].copy() for key in keys}
    for mechanism, level in ((decay.NAME, .2), (planning.NAME, 4), (lapse.NAME, .35)):
        first = common.simulate(context, mechanism, level, SEEDS, last_maze=16)
        common.simulate(context, mechanism, level, [91], last_maze=16)
        repeated = common.simulate(context, mechanism, level, SEEDS, last_maze=16)
        reversed_seeds = common.simulate(context, mechanism, level, SEEDS[::-1], last_maze=16)
        np.testing.assert_array_equal(first, repeated)
        np.testing.assert_array_equal(first[:, ::-1], reversed_seeds)
    for key in keys:
        np.testing.assert_array_equal(context[key], before[key])


def test_decay_rollout_matches_full_matrix_oracle_and_preserves_prior(context):
    """Use all SR columns, independent RNG sampling, and explicit trial boundaries."""
    data = context['dataset']
    alpha, gamma, beta = context['parameters'][0]
    prior = initial_representation(gamma, data.train_T)
    prior_copy = prior.copy()
    matrix = prior.copy()
    identity = np.eye(len(matrix))
    for path in capped_trials(data.trajectories[0, :15]).flat:
        for state, nxt in zip(path[:-1], path[1:]):
            matrix[state] += alpha * (identity[state] + gamma * matrix[nxt] - matrix[state])
    np.testing.assert_allclose(matrix[:, GOAL], context['warm_values'][0], atol=2e-14)
    for delta in (0., .2, 1.):
        column = matrix[:, GOAL].copy()
        column_prior = prior[:, GOAL].copy()
        decay.apply_decay(column, column_prior, delta)
        expected_matrix = (1. - delta) * matrix + delta * prior
        np.testing.assert_allclose(column, expected_matrix[:, GOAL], atol=2e-14)
        np.testing.assert_array_equal(column_prior, prior[:, GOAL])

    seed, delta = 23, .2
    rng = np.random.RandomState(seed)
    expected = np.full((1, 1, 1, 10, 46), -1, dtype=np.int16)
    for trial in range(10):
        state = int(context['starts'][0, 15, trial])
        expected[0, 0, 0, trial, 0] = state
        for step in range(45):
            if state == GOAL:
                break
            neighbors = context['allowed'][15, state]
            legal = neighbors >= 0
            scores = matrix[neighbors[legal], GOAL]
            weights = np.zeros(4)
            weights[legal] = np.exp(beta * (scores - scores.max()))
            threshold = rng.random_sample() * weights.sum()
            action = int(np.searchsorted(np.cumsum(weights), threshold, side='right'))
            nxt = int(neighbors[action])
            matrix[state] += alpha * (identity[state] + gamma * matrix[nxt] - matrix[state])
            expected[0, 0, 0, trial, step + 1] = nxt
            state = nxt
        matrix = (1. - delta) * matrix + delta * prior
    small = dict(context)
    for key in ('parameters', 'prior', 'warm_values', 'warm_bank', 'starts'):
        small[key] = context[key][:1]
    actual = common.simulate(small, decay.NAME, delta, [seed], last_maze=16)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(prior, prior_copy)


def test_lapse_is_probability_mixture_and_one_is_uniform(context, random_short):
    values = np.array([.2, -.4, .8, .1])
    neighbors = np.array([2, -1, 0, 3])
    beta = 2.3
    legal = neighbors >= 0
    reference = np.zeros(4)
    reference[legal] = np.exp(beta * (values[neighbors[legal]] - values[neighbors[legal]].max()))
    np.testing.assert_array_equal(common.action_weights(values, neighbors, beta, 0.), reference)
    softmax = reference / reference.sum()
    for epsilon in (.15, .65, 1.):
        weights = common.action_weights(values, neighbors, beta, epsilon)
        expected = (1. - epsilon) * softmax + epsilon * legal / legal.sum()
        np.testing.assert_allclose(weights / weights.sum(), expected, atol=2e-15)
        assert weights[1] == 0.
    changed = dict(context)
    changed['parameters'] = context['parameters'].copy()
    changed['parameters'][:, :2] = [.1, .4]
    changed['parameters'][:, 2] = 0.
    changed['warm_values'] = np.zeros_like(context['warm_values'])
    actual = common.simulate(changed, lapse.NAME, 1., SEEDS, last_maze=16)
    np.testing.assert_array_equal(actual, random_short)


def test_finite_bank_chain_semantics_and_simultaneous_self_loop_update():
    # Three transitions to goal: h counts transitions from the bank's own state.
    transition = np.zeros((4, 4))
    transition[0, 1] = transition[1, 2] = transition[2, 3] = 1.
    gamma = .8
    bank = planning.initial_bank(gamma, transition, 4, goal=3)
    expected = np.array([[0., 0., 0., 1.], [0., 0., gamma, 1.],
                         [0., gamma**2, gamma, 1.],
                         [gamma**3, gamma**2, gamma, 1.],
                         [gamma**3, gamma**2, gamma, 1.]])
    np.testing.assert_allclose(bank, expected, atol=1e-15)
    old = bank.copy()
    # A self-loop makes an accidental ascending in-place layer update observable.
    planning.update_bank(bank, state=2, nxt=2, alpha=.6, gamma=gamma)
    target = old.copy()
    target[1:, 2] = .4 * old[1:, 2] + .6 * gamma * old[:-1, 2]
    np.testing.assert_allclose(bank, target, atol=1e-15)
    np.testing.assert_array_equal(bank[0], expected[0])
    np.testing.assert_array_equal(bank[:, 3], np.ones(5))


def test_large_horizon_converges_on_identical_observed_history(context):
    data = context['dataset']
    alpha, gamma = .63, .97
    bank = planning.initial_bank(gamma, data.train_T, 1024, GOAL)
    infinite = initial_values(gamma, data.train_T)
    np.testing.assert_allclose(bank[12:], np.broadcast_to(infinite, bank[12:].shape), atol=2e-14)
    for path in capped_trials(data.trajectories[0, :3]).flat:
        for state, nxt in zip(path[:-1], path[1:]):
            planning.update_bank(bank, state, nxt, alpha, gamma)
            infinite[state] += alpha * (gamma * infinite[nxt] - infinite[state])
    np.testing.assert_allclose(bank[1024], infinite, rtol=0., atol=5e-12)
    assert np.all(bank[1:] >= bank[:-1] - 2e-14)
    assert np.all(bank <= infinite[None, :] + 2e-14)
    assert np.max(np.abs(bank[1] - infinite)) > .01
    np.testing.assert_array_equal(bank[:, GOAL], np.ones(len(bank)))


def test_zero_horizon_still_prefers_direct_goal_and_ignores_distant_goal():
    values = np.zeros(100)
    values[GOAL] = 1.
    adjacent = np.array([GOAL, 21, -1, 43])
    weights = common.action_weights(values, adjacent, beta=2., epsilon=0.)
    probs = weights / weights.sum()
    np.testing.assert_allclose(probs, np.array([np.exp(2.), 1., 0., 1.]) / (np.exp(2.) + 2.))
    distant = np.array([12, 23, 34, -1])
    weights = common.action_weights(values, distant, beta=20., epsilon=0.)
    np.testing.assert_array_equal(weights / weights.sum(), [1/3, 1/3, 1/3, 0.])


def test_future_human_actions_never_enter_warmup_or_free_rollouts(context, monkeypatch):
    data = context['dataset']
    paths = data.trajectories.copy()
    for p in range(18):
        for maze in range(15, 25):
            for trial in range(10):
                paths[p, maze, trial] = paths[p, maze, trial][:1].copy()
    monkeypatch.setattr(common, 'load_dataset', lambda: replace(data, trajectories=paths))
    changed = common.prepare_context(max_horizon=32, model='pure_sr')
    for key in ('prior', 'warm_values', 'warm_bank', 'parameters', 'starts'):
        np.testing.assert_array_equal(changed[key], context[key])
    # These evaluation quantities must also have no route into the policy.
    changed['distance'] = np.full_like(changed['distance'], 999.)
    changed['optimal'] = np.full_like(changed['optimal'], 999.)
    for mechanism, level in ((decay.NAME, .2), (planning.NAME, 4), (lapse.NAME, .35)):
        original = common.simulate(context, mechanism, level, [SEEDS[0]])
        altered = common.simulate(changed, mechanism, level, [SEEDS[0]])
        np.testing.assert_array_equal(original, altered)


def test_paths_failures_and_cohort_metrics_match_independent_counts(context, random_short):
    maze = context['dataset'].mazes[15]
    # Independent coordinate BFS, without Phase06's allowed/distances helpers.
    goal = divmod(GOAL, 10)
    shortest = {goal: 0}
    queue = deque([goal])
    while queue:
        y, x = queue.popleft()
        for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            neighbor = y + dy, x + dx
            ny, nx = neighbor
            if 0 <= ny < 10 and 0 <= nx < 10 and maze[ny, nx] != -1 and neighbor not in shortest:
                shortest[neighbor] = shortest[y, x] + 1
                queue.append(neighbor)
    table = common.cohort_table(random_short, context, SEEDS, lapse.NAME, 1.)
    assert common.audit_paths(random_short, context) == 360
    assert len(table) == len(SEEDS)
    for j, seed in enumerate(SEEDS):
        successes = moves = reversals = revisits = 0
        excess, penalized, successful_excess = [], [], []
        for p in range(18):
            for trial in range(10):
                padded = random_short[p, j, 0, trial]
                path = padded[padded >= 0]
                assert path[0] == context['starts'][p, 15, trial]
                assert GOAL not in path[:-1]
                success = bool(path[-1] == GOAL)
                assert success or len(path) == 46
                assert np.all(padded[len(path):] == -1)
                optimal = shortest[divmod(int(path[0]), 10)]
                epl = len(path) - 1 - optimal
                excess.append(epl)
                penalized.append(epl if success else 46 - optimal)
                successes += success
                if success:
                    successful_excess.append(epl)
                seen = {int(path[0])}
                for k, state in enumerate(path[1:], 1):
                    previous = int(path[k-1])
                    state = int(state)
                    assert abs(previous//10 - state//10) + abs(previous%10 - state%10) == 1
                    assert maze[state//10, state%10] != -1
                    revisits += state in seen
                    reversals += k > 1 and state == path[k-2]
                    moves += 1
                    seen.add(state)
        row = table[table.seed == seed].iloc[0]
        assert row.trials == 180
        assert row.successes == successes
        assert row.timeouts == 180 - successes > 0
        assert row.moves == moves
        assert row.revisit_moves == revisits
        assert row.reverse_moves == reversals
        assert row.capped_excess == pytest.approx(np.mean(excess))
        assert row.penalized_excess == pytest.approx(np.mean(penalized))
        assert row.success_excess_sum == pytest.approx(sum(successful_excess))
        assert row.revisit_rate == pytest.approx(revisits / moves)
        assert row.reverse_rate == pytest.approx(reversals / moves)
    # Audit must reject a timeout silently shortened below the declared cap.
    broken = random_short.copy()
    index = tuple(np.argwhere((broken == GOAL).sum(-1) == 0)[0])
    broken[index + (-1,)] = -1
    with pytest.raises(AssertionError, match='Incorrect stop'):
        common.audit_paths(broken, context)


def test_hybrid_null_controls_match_phase6_and_zero_horizon_changes_paths(full_map_hybrid_context):
    hybrid_context = full_map_hybrid_context
    assert not hybrid_context['local_only']
    data = hybrid_context['dataset']
    checkpoint = json.loads((common.ROOT / 'phase_06_behavior/results/model.json').read_text())
    parameters = np.asarray(checkpoint['parameters'])
    allowed = allowed_next(data.mazes)
    examples = dict(allowed=allowed, distance=distances(allowed))
    # Use the unchanged Phase06 generator and its independent warmup entry point.
    expected = simulate_phase6_hybrid(data, examples, parameters, initial_memories(data, parameters),
                                      checkpoint, SEEDS)
    for mechanism, level in ((decay.NAME, 0.), (planning.NAME, -1), (lapse.NAME, 0.)):
        actual = common.simulate(hybrid_context, mechanism, level, SEEDS)
        np.testing.assert_array_equal(actual, expected)
        assert common.audit_paths(actual, hybrid_context) == 3600
    restricted = common.simulate(hybrid_context, planning.NAME, 0, SEEDS)
    assert np.any(restricted != expected), 'Finite horizon must reach the Hybrid SR policy branch'
    assert common.audit_paths(restricted, hybrid_context) == 3600


def test_hybrid_constraints_only_change_sr_features_and_preserve_private_state(hybrid_context):
    keys = ('parameters', 'prior', 'warm_values', 'warm_bank', 'starts', 'allowed',
            'coefficients', 'temperature')
    before = {key: hybrid_context[key].copy() for key in keys}
    for mechanism, level in ((decay.NAME, .5), (planning.NAME, 4), (lapse.NAME, .35)):
        first = common.simulate(hybrid_context, mechanism, level, SEEDS, last_maze=17)
        common.simulate(hybrid_context, mechanism, level, [91], last_maze=17)
        repeated = common.simulate(hybrid_context, mechanism, level, SEEDS, last_maze=17)
        reordered = common.simulate(hybrid_context, mechanism, level, SEEDS[::-1], last_maze=17)
        np.testing.assert_array_equal(first, repeated)
        np.testing.assert_array_equal(first[:, ::-1], reordered)
    for key in keys:
        np.testing.assert_array_equal(hybrid_context[key], before[key])

    no_sr = dict(hybrid_context)
    no_sr['coefficients'] = hybrid_context['coefficients'].copy()
    no_sr['coefficients'][[0, 12]] = 0.  # Main SR feature and trial-by-SR interaction.
    baseline = common.simulate(no_sr, planning.NAME, -1, SEEDS, last_maze=17)
    for mechanism, level in ((decay.NAME, 1.), (planning.NAME, 0)):
        actual = common.simulate(no_sr, mechanism, level, SEEDS, last_maze=17)
        # All geometry, heading, visit and successful-edge features must remain intact.
        np.testing.assert_array_equal(actual, baseline)


def test_hybrid_full_lapse_matches_pure_sr_uniform_walks(hybrid_context, context):
    expected = common.simulate(context, lapse.NAME, 1., SEEDS)
    actual = common.simulate(hybrid_context, lapse.NAME, 1., SEEDS)
    np.testing.assert_array_equal(actual, expected)
    altered = dict(hybrid_context)
    altered['coefficients'] = np.linspace(-.3, .7, len(hybrid_context['coefficients']))
    altered['temperature'] = hybrid_context['temperature'] * 7.
    altered['warm_values'] = np.zeros_like(hybrid_context['warm_values'])
    changed = common.simulate(altered, lapse.NAME, 1., SEEDS)
    np.testing.assert_array_equal(changed, expected)


def test_hybrid_never_replays_future_human_actions(hybrid_context, monkeypatch):
    data = hybrid_context['dataset']
    paths = data.trajectories.copy()
    for index in np.ndindex(paths.shape):
        if index[1] >= 15:
            paths[index] = paths[index][:1].copy()
    monkeypatch.setattr(common, 'load_dataset', lambda: replace(data, trajectories=paths))
    changed = common.prepare_context(max_horizon=32, model='hybrid')
    for key in ('prior', 'warm_values', 'warm_bank', 'parameters', 'starts', 'distance'):
        np.testing.assert_array_equal(changed[key], hybrid_context[key])
    for mechanism, level in ((decay.NAME, .2), (planning.NAME, 4), (lapse.NAME, .35)):
        original = common.simulate(hybrid_context, mechanism, level, [SEEDS[0]])
        altered = common.simulate(changed, mechanism, level, [SEEDS[0]])
        np.testing.assert_array_equal(original, altered)


def test_joint_constraints_reproduce_all_existing_single_axis_runs(context, hybrid_context):
    cases = ((decay.NAME, 0., {}), (planning.NAME, -1, {}), (lapse.NAME, 0., {}),
             (decay.NAME, .5, {'delta': .5}), (planning.NAME, 4, {'horizon': 4}),
             (lapse.NAME, .35, {'epsilon': .35}))
    for current in (context, hybrid_context):
        for mechanism, level, constraints in cases:
            expected = common.simulate(current, mechanism, level, SEEDS, last_maze=16)
            actual = common.simulate_constraints(current, SEEDS, last_maze=16, **constraints)
            np.testing.assert_array_equal(actual, expected)


def test_joint_finite_horizon_decay_matches_independent_numpy_oracle(context):
    """Rebuild finite SR from scratch, then follow ten trials with all constraints."""
    data = context['dataset']
    alpha, gamma, beta = context['parameters'][0]
    horizon, delta, epsilon, seed = 4, .5, .35, 23
    reward = np.eye(100)[GOAL]
    prior = np.empty((horizon + 1, 100))
    prior[0] = reward
    for h in range(1, horizon + 1):
        prior[h] = reward + gamma * data.train_T @ prior[h - 1]
    bank = prior.copy()
    for path in capped_trials(data.trajectories[0, :15]).flat:
        for state, nxt in zip(path[:-1], path[1:]):
            old = bank.copy()
            bank[1:, state] = (1. - alpha) * old[1:, state] + alpha * gamma * old[:-1, nxt]
    np.testing.assert_allclose(context['prior_bank'][0, :horizon + 1], prior, atol=2e-14)
    np.testing.assert_allclose(context['warm_bank'][0, :horizon + 1], bank, atol=2e-14)
    rng = np.random.RandomState(seed)
    expected = np.full((1, 1, 1, 10, 46), -1, dtype=np.int16)
    for trial in range(10):
        state = int(context['starts'][0, 15, trial])
        expected[0, 0, 0, trial, 0] = state
        for step in range(45):
            if state == GOAL:
                break
            neighbors = context['allowed'][15, state]
            legal = neighbors >= 0
            scores = bank[horizon, neighbors[legal]]
            probabilities = np.zeros(4)
            probabilities[legal] = np.exp(beta * (scores - scores.max()))
            probabilities /= probabilities.sum()
            probabilities = (1. - epsilon) * probabilities + epsilon * legal / legal.sum()
            action = int(np.searchsorted(np.cumsum(probabilities), rng.random_sample(), side='right'))
            nxt = int(neighbors[action])
            old = bank.copy()
            bank[1:, state] = (1. - alpha) * old[1:, state] + alpha * gamma * old[:-1, nxt]
            expected[0, 0, 0, trial, step + 1] = nxt
            state = nxt
        bank = (1. - delta) * bank + delta * prior
        np.testing.assert_array_equal(bank[0], reward)
    small = dict(context)
    for key in ('parameters', 'prior', 'prior_bank', 'warm_values', 'warm_bank', 'starts'):
        small[key] = context[key][:1]
    actual = common.simulate_constraints(small, [seed], delta=delta, horizon=horizon,
                                         epsilon=epsilon, last_maze=16)
    np.testing.assert_array_equal(actual, expected)
    unforgotten = common.simulate_constraints(small, [seed], horizon=horizon,
                                              epsilon=epsilon, last_maze=16)
    assert np.any(actual != unforgotten), 'Decay must affect the finite bank used for decisions'
    # h=0 is always the fixed goal indicator, including after repeated trial-end decay.
    fixed = common.simulate_constraints(small, [seed], horizon=0, epsilon=epsilon, last_maze=16)
    for strength in (.5, 1.):
        decayed = common.simulate_constraints(small, [seed], delta=strength, horizon=0,
                                              epsilon=epsilon, last_maze=16)
        np.testing.assert_array_equal(decayed, fixed)


def test_joint_full_lapse_is_uniform_across_architectures_and_constraints(context, hybrid_context,
                                                                        random_short):
    for current in (context, hybrid_context):
        for delta in (0., .5, 1.):
            for horizon in (-1, 0, 4):
                actual = common.simulate_constraints(current, SEEDS, delta=delta, horizon=horizon,
                                                     epsilon=1., last_maze=16)
                np.testing.assert_array_equal(actual, random_short)


def test_joint_constraints_preserve_shared_initial_state_and_seed_streams(context, hybrid_context):
    keys = ('parameters', 'prior', 'prior_bank', 'warm_values', 'warm_bank', 'starts',
            'allowed', 'coefficients', 'temperature')
    constraints = dict(delta=.5, horizon=4, epsilon=.35, last_maze=17)
    for current in (context, hybrid_context):
        before = {key: current[key].copy() for key in keys}
        first = common.simulate_constraints(current, SEEDS, **constraints)
        common.simulate_constraints(current, [91], delta=1., horizon=0, epsilon=1., last_maze=17)
        repeated = common.simulate_constraints(current, SEEDS, **constraints)
        reordered = common.simulate_constraints(current, SEEDS[::-1], **constraints)
        np.testing.assert_array_equal(first, repeated)
        np.testing.assert_array_equal(first[:, ::-1], reordered)
        for key in keys:
            np.testing.assert_array_equal(current[key], before[key])
    no_sr = dict(hybrid_context)
    no_sr['coefficients'] = hybrid_context['coefficients'].copy()
    no_sr['coefficients'][[0, 12]] = 0.
    expected = common.simulate(no_sr, lapse.NAME, .35, SEEDS, last_maze=17)
    actual = common.simulate_constraints(no_sr, SEEDS, **constraints)
    np.testing.assert_array_equal(actual, expected)


def test_local_features_exactly_preserve_all_permitted_phase6_features(hybrid_context):
    from phase_06_behavior.src.features import action_features as full_features
    from phase_07_cognitive_constraints.local_features import action_features as local_features

    rng = np.random.default_rng(719)
    values = rng.normal(size=100)
    visits = rng.integers(0, 10, size=100).astype(float)
    history = rng.integers(0, 100, size=100).astype(float)
    edges = rng.integers(0, 10, size=(100, 4)).astype(float)
    for maze, neighbors in enumerate(hybrid_context['allowed']):
        for state in np.flatnonzero(np.any(neighbors >= 0, axis=1)):
            previous, trial, step = (maze + state) % 5, state % 10, state % 45
            expected = full_features(state, previous, trial, step, values, 2.7, neighbors,
                                     hybrid_context['distance'][maze], visits, history, edges)
            expected[:, [1, 9, 10, 11, 14]] = 0.
            actual = local_features(state, previous, trial, step, values, 2.7, neighbors[state],
                                    visits, history, edges)
            np.testing.assert_array_equal(actual, expected)


def test_local_policy_cannot_read_remote_adjacency_or_distances(hybrid_context):
    from phase_06_behavior.src.features import action_features as full_features
    from phase_06_behavior.src.simulation import policy_step
    from phase_07_cognitive_constraints.local_features import action_features as local_features

    neighbors = hybrid_context['allowed'][15]
    values = hybrid_context['warm_values'][0]
    visits, history, edges = np.zeros(100), np.ones(100), np.zeros((100, 4))
    for state in np.flatnonzero((neighbors >= 0).sum(axis=1) >= 2):
        poisoned = np.full_like(neighbors, -1)
        poisoned[state] = neighbors[state]
        distance = np.full(100, np.nan)
        expected = local_features(state, 1, 9, 44, values, 3., neighbors[state],
                                  visits, history, edges)
        actual = local_features(state, 1, 9, 44, values, 3., poisoned[state],
                                visits, history, edges)
        np.testing.assert_array_equal(actual, expected)
        original_policy = policy_step(expected, neighbors[state], hybrid_context['coefficients'], .8)
        altered_policy = policy_step(actual, poisoned[state], hybrid_context['coefficients'], .8)
        np.testing.assert_array_equal(altered_policy, original_policy)
        assert np.all(np.isfinite(altered_policy))
        # Positive control: full-map features really do encounter the poisoned inputs.
        full = full_features(state, 1, 9, 44, values, 3., poisoned, distance,
                             visits, history, edges)
        assert np.isnan(full[neighbors[state] >= 0, 1]).all()


def test_local_rollout_matches_masked_hybrid_and_ignores_distance(hybrid_context, random_short):
    local = dict(hybrid_context, local_only=True)
    masked = dict(hybrid_context, local_only=False)
    masked['coefficients'] = hybrid_context['coefficients'].copy()
    masked['coefficients'][[1, 9, 10, 11, 14]] = 0.
    poisoned = dict(local)
    poisoned['distance'] = np.full_like(local['distance'], np.nan)
    poisoned['optimal'] = np.full_like(local['optimal'], np.nan)
    keys = ('coefficients', 'warm_values', 'warm_bank', 'prior', 'prior_bank')
    before = {key: local[key].copy() for key in keys}
    for constraints in ({}, dict(delta=.5, horizon=4, epsilon=.35)):
        expected = common.simulate_constraints(masked, SEEDS, last_maze=17, **constraints)
        actual = common.simulate_constraints(local, SEEDS, last_maze=17, **constraints)
        altered = common.simulate_constraints(poisoned, SEEDS, last_maze=17, **constraints)
        repeated = common.simulate_constraints(local, SEEDS, last_maze=17, **constraints)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(altered, actual)
        np.testing.assert_array_equal(repeated, actual)
    uniform = common.simulate_constraints(local, SEEDS, delta=.5, horizon=4, epsilon=1., last_maze=16)
    np.testing.assert_array_equal(uniform, random_short)
    for key in keys:
        np.testing.assert_array_equal(local[key], before[key])


def test_primary_hybrid_uses_frozen_local_checkpoint_and_original_sr_anchors(
        context, hybrid_context, full_map_hybrid_context):
    from phase_06_behavior.src.policy import temperatures

    source = common.PHASE / 'hybrid/results/map_information_model.json'
    checkpoint = json.loads(source.read_text())
    assert common.MODELS == ('pure_sr', 'hybrid')
    assert hybrid_context['model'] == 'hybrid'
    assert hybrid_context['local_only'] is True
    assert hybrid_context['policy_source'] == str(source.relative_to(common.ROOT))
    assert hybrid_context['policy_sha256'] == common.digest(source)
    assert full_map_hybrid_context['policy_source'] == 'phase_06_behavior/results/model.json'
    assert full_map_hybrid_context['policy_sha256'] == checkpoint['source_checkpoint_sha256']
    for current in (context, full_map_hybrid_context):
        assert current['local_only'] is False
        np.testing.assert_array_equal(hybrid_context['parameters'], current['parameters'])
        for key in ('prior', 'prior_bank', 'warm_values', 'warm_bank'):
            np.testing.assert_array_equal(hybrid_context[key], current[key])
    np.testing.assert_array_equal(hybrid_context['coefficients'], checkpoint['coefficients'])
    np.testing.assert_array_equal(hybrid_context['coefficients'][[1, 9, 10, 11, 14]], np.zeros(5))
    np.testing.assert_array_equal(hybrid_context['temperature'],
                                  temperatures(checkpoint['temperature'], np.arange(10)))
    assert not np.array_equal(hybrid_context['coefficients'], full_map_hybrid_context['coefficients'])
    # Independent original generator with the saved zero-layout coefficient vector.
    data = hybrid_context['dataset']
    examples = dict(allowed=allowed_next(data.mazes), distance=distances(allowed_next(data.mazes)))
    parameters = np.asarray(checkpoint['parameters'])
    expected = simulate_phase6_hybrid(data, examples, parameters, initial_memories(data, parameters),
                                      checkpoint, SEEDS, last_maze=17)
    actual = common.simulate_constraints(hybrid_context, SEEDS, last_maze=17)
    np.testing.assert_array_equal(actual, expected)


def test_local_recovery_uses_strict_features_and_both_policies_match_numpy_oracle(
        hybrid_context, full_map_hybrid_context):
    from phase_07_cognitive_constraints import recovery

    poisoned = dict(hybrid_context, distance=np.full_like(hybrid_context['distance'], np.nan))
    local_checks = recovery.scorer_checks(poisoned)
    assert local_checks['status'] == 'PASS'
    assert local_checks['local_only'] is True
    assert local_checks['hybrid_local_history_and_route_features_checked']
    assert not local_checks['hybrid_map_history_and_route_features_checked']
    full_checks = recovery.scorer_checks(full_map_hybrid_context)
    assert full_checks['status'] == 'PASS'
    assert full_checks['local_only'] is False
    assert full_checks['hybrid_map_history_and_route_features_checked']
    paths = common.simulate_constraints(hybrid_context, [SEEDS[0]], last_maze=17)[0, 0]
    grid = recovery.candidate_grid()
    args = (paths, hybrid_context['parameters'][0], hybrid_context['prior'][0],
            hybrid_context['warm_values'][0], hybrid_context['warm_bank'][0], grid)
    original, counts = recovery._score_context_one(hybrid_context, *args)
    altered, altered_counts = recovery._score_context_one(poisoned, *args)
    np.testing.assert_array_equal(altered, original)
    np.testing.assert_array_equal(altered_counts, counts)


def test_map_diagnostic_reuses_checkpoint_bytes_without_refitting(
        full_map_hybrid_context, tmp_path, monkeypatch):
    from phase_06_behavior.src import features
    from phase_07_cognitive_constraints import map_fit, map_information

    original = (common.PHASE/'hybrid/results/map_information_model.json').read_bytes()
    saved = tmp_path/'phase/hybrid/results/map_information_model.json'
    saved.parent.mkdir(parents=True)
    saved.write_bytes(original)
    monkeypatch.setattr(map_information, 'PHASE', tmp_path/'phase')
    examples, builds = object(), []

    def no_fit(_context):
        pytest.fail('A diagnostic rerun must not refit its frozen primary checkpoint')

    def build_examples(dataset, parameters):
        assert dataset is full_map_hybrid_context['dataset']
        np.testing.assert_array_equal(parameters, full_map_hybrid_context['parameters'])
        builds.append(True)
        return examples

    monkeypatch.setattr(map_fit, 'fit_local', no_fit)
    monkeypatch.setattr(features, 'build_examples', build_examples)
    for name in ('first', 'repeat'):
        output = tmp_path/name
        checkpoint, actual_examples, reused = map_information.prepare_local_checkpoint(
            full_map_hybrid_context, output)
        staged = output/'map_information_model.json'
        assert reused is True
        assert actual_examples is examples
        assert checkpoint == json.loads(original)
        assert staged.read_bytes() == saved.read_bytes() == original
        assert common.digest(staged) == common.digest(saved)
        assert [path.name for path in output.iterdir()] == ['map_information_model.json']
    assert len(builds) == 2


def test_phase7_public_protocol_and_recovery_accept_both_models(context, hybrid_context, tmp_path):
    from phase_07_cognitive_constraints import recovery, run

    assert recovery.DEFAULT_CONDITIONS == (
        ('baseline', 0.), ('memory_decay', .05), ('memory_decay', .5),
        ('limited_planning', 6), ('limited_planning', 1),
        ('lapses', .35), ('lapses', .65),
    )
    reports = []
    for current in (context, hybrid_context):
        model = current['model']
        assert run.protocol(current)['model'] == model
        # One null condition and two seeds exercise the public writer and
        # cohort summaries without repeating the full recovery experiment.
        output = tmp_path / model
        report = recovery.run_recovery(current, output,
            generating_conditions=[('baseline', 0.)], seeds=SEEDS)
        assert report['model'] == model
        assert report['individual_sessions'] == 18 * len(SEEDS)
        assert report['pooled_sessions'] == len(SEEDS)
        assert report['protocol']['local_only'] == (model == 'hybrid')
        assert report['numerical_checks']['model'] == model
        assert {p.name for p in output.iterdir()} == {'recovery_sessions.csv', 'recovery_summary.json'}
        saved = json.loads((output / 'recovery_summary.json').read_text())
        assert saved['protocol']['generating_conditions'] == [{'mechanism': 'baseline', 'level': 0.}]
        reports.append(report)
    assert reports[0]['protocol']['hybrid_parameters'] == 'not used'
    assert reports[0]['protocol']['candidate_levels'] == reports[1]['protocol']['candidate_levels']


@pytest.mark.parametrize('runner_name', ['run', 'explore'])
@pytest.mark.parametrize('model', ['pure_sr', 'hybrid', 'both'])
def test_phase7_cli_dispatches_requested_models_without_simulation(runner_name, model, tmp_path, monkeypatch):
    import importlib
    import sys

    from phase_07_cognitive_constraints import plot, plot_exploration

    runner = importlib.import_module('phase_07_cognitive_constraints.' + runner_name)
    monkeypatch.setattr(runner, 'PHASE', tmp_path)
    monkeypatch.setattr(runner, 'digest', lambda path: 'test-render-hash')
    monkeypatch.setattr(runner, 'source_hashes', lambda: {})
    seen = []

    def render(directory, *args):
        seen.append(directory.name)
        return {'status': 'PASS'}

    monkeypatch.setattr(plot, 'render', render)
    monkeypatch.setattr(plot_exploration, 'plot_model', render)
    if hasattr(plot, 'render_comparison'):
        monkeypatch.setattr(plot, 'render_comparison', lambda directory: {'status': 'PASS'})
    for name in ('pure_sr', 'hybrid'):
        output = tmp_path / name / 'results'
        output.mkdir(parents=True)
        for filename in ('validation.json', 'exploration_validation.json'):
            (output / filename).write_text('{}')
    arguments = ['--stage', 'figures'] if runner_name == 'run' else ['--figures-only']
    monkeypatch.setattr(sys, 'argv', [runner_name + '.py', '--model', model, *arguments])
    runner.main()
    assert seen == (['pure_sr', 'hybrid'] if model == 'both' else [model])


def test_sr_recovery_baseline_matches_independent_softmax_and_ignores_hybrid_inputs(context):
    from scipy.special import logsumexp
    from phase_07_cognitive_constraints import recovery

    small = dict(context)
    for key in ('parameters', 'prior', 'prior_bank', 'warm_values', 'warm_bank', 'starts'):
        small[key] = context[key][:1]
    paths = common.simulate_constraints(small, [SEEDS[0]])
    losses, counts, grid = recovery.score_paths(small, paths)
    alpha, gamma, beta = small['parameters'][0]
    values = small['warm_values'][0].copy()
    expected, uniform, expected_counts = np.zeros(2), np.zeros(2), np.zeros(2, dtype=int)
    checked_probabilities = False
    for maze, trials in enumerate(paths[0, 0]):
        split = int(maze >= 5)
        for padded in trials:
            path = padded[padded >= 0]
            for state, nxt in zip(path[:-1], path[1:]):
                neighbors = small['allowed'][maze + 15, state]
                legal = neighbors[neighbors >= 0]
                logits = beta * values[legal]
                normalizer = logsumexp(logits)
                if not checked_probabilities:
                    actual = np.array([np.exp(recovery._log_choice(values, neighbors, x, beta)[0])
                                       for x in legal])
                    np.testing.assert_allclose(actual, np.exp(logits-normalizer), atol=1e-14, rtol=1e-13)
                    checked_probabilities = True
                expected[split] += normalizer - beta * values[nxt]
                uniform[split] += np.log(len(legal))
                expected_counts[split] += 1
                values[state] += alpha * (gamma * values[nxt] - values[state])
    assert checked_probabilities
    np.testing.assert_array_equal(counts[0, 0], expected_counts)
    np.testing.assert_allclose(losses[0, 0, :, 0], expected, atol=1e-9, rtol=1e-12)
    epsilon_one = grid['candidates'].index(('lapses', 1.))
    np.testing.assert_allclose(losses[0, 0, :, epsilon_one], uniform, atol=1e-9, rtol=1e-12)
    poisoned = dict(small, coefficients=np.full(16, np.nan), temperature=np.full(10, np.nan),
                    distance=np.full_like(small['distance'], np.nan), local_only=True)
    altered, altered_counts, _ = recovery.score_paths(poisoned, paths, grid)
    np.testing.assert_array_equal(altered, losses)
    np.testing.assert_array_equal(altered_counts, counts)


def test_recovery_preserves_shared_sr_state_across_architectures(context, hybrid_context):
    from phase_07_cognitive_constraints import recovery

    shared = dict(context)
    keys = ('parameters', 'prior', 'prior_bank', 'warm_values', 'warm_bank', 'starts')
    for key in keys:
        shared[key] = context[key][:1]
    hybrid = dict(hybrid_context)
    for key in keys:
        hybrid[key] = shared[key]  # Deliberately share the exact input buffers.
    before = {key: shared[key].copy() for key in keys}
    paths = [common.simulate_constraints(current, SEEDS, delta=.5) for current in (shared, hybrid)]
    copies = [path.copy() for path in paths]
    expected = [recovery.score_paths(current, path)[:2] for current, path in zip((shared, hybrid), paths)]
    # Reverse architecture order and seed order to expose in-place candidate replay.
    for current, path, (losses, counts) in reversed(list(zip((shared, hybrid), paths, expected))):
        repeated, repeated_counts, _ = recovery.score_paths(current, path)
        reordered, reordered_counts, _ = recovery.score_paths(current, path[:, ::-1].copy())
        np.testing.assert_array_equal(repeated, losses)
        np.testing.assert_array_equal(repeated_counts, counts)
        np.testing.assert_array_equal(reordered, losses[:, ::-1])
        np.testing.assert_array_equal(reordered_counts, counts[:, ::-1])
    for key in keys:
        np.testing.assert_array_equal(shared[key], before[key])
        np.testing.assert_array_equal(hybrid[key], before[key])
    for actual, original in zip(paths, copies):
        np.testing.assert_array_equal(actual, original)
