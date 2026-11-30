"""Single-hybrid gradients, causal histories, simulation and metric semantics."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from ccm.data import load_dataset, GOAL
from ccm.sr_beta import sr_beta_likelihood
from phase_06_behavior.src.features import NAMES, build_examples, capped_path
from phase_06_behavior.src.policy import linear_objective, predict, temperatures
from phase_06_behavior.src.simulation import (policy_step, initial_memories, simulate,
    human_paths, behavior_metrics, path_habits, trajectory_similarity)


@pytest.fixture(scope='module')
def fixture():
    data = load_dataset()
    parameters = np.tile([.3, .8, 7.], (18, 1))
    return data, parameters, build_examples(data, parameters)


def test_hybrid_gradient():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(12, 4, 3))
    mask = np.ones((12, 4), dtype=bool); mask[:, 3] = False
    y, theta = rng.integers(0, 3, 12), rng.normal(size=3)
    args = (x, mask, y, .001)
    _, gradient = linear_objective(theta, *args)
    numerical = approx_derivative(lambda z: linear_objective(z, *args)[0], theta).ravel()
    np.testing.assert_allclose(gradient, numerical, atol=1e-8)


def test_temperature_schedule_endpoints_and_constant_case():
    trial = np.arange(10)
    np.testing.assert_array_equal(temperatures(dict(early=.8, late=.8, tau=2), trial), np.full(10, .8))
    schedule = temperatures(dict(early=1.4, late=.7, tau=1.5), trial)
    assert schedule[0] == pytest.approx(1.4)
    assert np.all(np.diff(schedule) < 0)
    assert np.all((schedule > .7) & (schedule <= 1.4))
    assert temperatures(dict(early=1.4, late=.7, tau=1.5), [1000])[0] == pytest.approx(.7)


@pytest.mark.parametrize('key,value', [('early', 0), ('late', -.1), ('tau', 0),
                                       ('early', np.nan), ('tau', np.inf)])
def test_invalid_temperature_rejected(key, value):
    schedule = dict(early=1.2, late=.8, tau=1.5)
    schedule[key] = value
    with pytest.raises(ValueError, match='positive and finite'):
        temperatures(schedule, np.arange(10))


def test_sr_features_reproduce_existing_likelihood(fixture):
    data, parameters, examples = fixture
    take = examples['index'][:, 0] == 0
    model = dict(coefficients=np.eye(1, len(NAMES), 0)[0],
                 temperature=dict(early=1., late=1., tau=1.))
    probabilities = predict(model, examples['x'][take], examples['mask'][take], examples['index'][take, 2])
    paths = np.empty((25, 10), dtype=object)
    for index in np.ndindex(paths.shape):
        paths[index] = capped_path(data.trajectories[0][index])
    oracle = sr_beta_likelihood(paths, data.mazes, *parameters[0], data.train_T)
    nll = -np.log(probabilities[np.arange(take.sum()), examples['y'][take]]).sum()
    assert nll == pytest.approx(-oracle.total_ll, abs=1e-9)


def test_future_test_paths_do_not_change_training_or_warmup(fixture):
    data, parameters, examples = fixture
    trajectories = data.trajectories.copy()
    for p in range(18):
        for m in range(20, 25):
            for t in range(10):
                trajectories[p, m, t] = trajectories[p, m, t][:1]
    changed = replace(data, trajectories=trajectories)
    other = build_examples(changed, parameters)
    np.testing.assert_array_equal(examples['x'][examples['index'][:, 1] < 20], other['x'])
    np.testing.assert_array_equal(initial_memories(data, parameters), initial_memories(changed, parameters))


@pytest.mark.parametrize('schedule', [dict(early=.8, late=.8, tau=1.),
                                     dict(early=1.5, late=.65, tau=1.5)])
def test_scorer_generator_equivalence_and_temperature_preserves_argmax(fixture, schedule):
    _, _, examples = fixture
    rng = np.random.default_rng(12)
    coefficients = rng.normal(size=len(NAMES))
    model = dict(coefficients=coefficients, temperature=schedule)
    for index in [0, 20, 100, 3000]:
        _, maze, _, _, state, _ = examples['index'][index]
        x, mask = examples['x'][index:index+1], examples['mask'][index:index+1]
        for trial in [0, 1, 4, 9]:
            probability = predict(model, x, mask, np.array([trial]))[0]
            actual = policy_step(x[0], examples['allowed'][maze, state], coefficients,
                                 temperatures(schedule, np.array([trial]))[0])
            np.testing.assert_allclose(actual, probability, atol=1e-14)
            assert actual[~mask[0]].sum() == 0
            assert actual.sum() == pytest.approx(1)
            logits = np.where(mask[0], x[0] @ coefficients, -np.inf)
            assert actual.argmax() == logits.argmax()


def test_rollout_legal_seeded_and_success_stopping(fixture):
    data, parameters, examples = fixture
    coefficients = np.zeros(len(NAMES)); coefficients[1] = 3
    model = dict(coefficients=coefficients, temperature=dict(early=1.2, late=.7, tau=2))
    args = (data, examples, parameters, initial_memories(data, parameters), model, [19])
    paths = simulate(*args, last_maze=16)
    np.testing.assert_array_equal(paths, simulate(*args, last_maze=16))
    for p in range(18):
        for t in range(10):
            path = paths[p, 0, 0, t]; path = path[path >= 0]
            assert path[0] == data.trajectories[p, 15, t][0]
            for state, nxt in zip(path[:-1], path[1:]):
                assert nxt in examples['allowed'][15, state]
                assert state != GOAL
            assert len(path) <= 46
            assert path[-1] == GOAL or len(path) == 46


def test_exact_match_distinguishes_order_from_spatial_overlap():
    human = np.array([0, 1, 11, 10, 0, -1], dtype=np.int16).reshape(1, 1, 1, 1, 6)
    paths = np.array([[0, 1, 11, 10, 0, -1], [0, 10, 11, 1, 0, -1],
                      [0, 1, -1, -1, -1, -1]], dtype=np.int16).reshape(1, 3, 1, 1, 6)
    exact, overlap = trajectory_similarity(paths, human)
    assert exact == pytest.approx(1/3)
    assert overlap == pytest.approx(5/6)
    assert trajectory_similarity(human, human) == (1., 1.)


def test_reversal_and_revisit_counts_on_noncontiguous_paths():
    paths = np.full((2, 2, 5), -1, dtype=np.int16)
    paths[0, 1, :4], paths[1, 1, :4] = [0, 1, 0, 1], [0, 1, 11, 21]
    sliced = paths[:, 1, :]
    assert not sliced.flags.c_contiguous
    reverse, revisits, steps = path_habits(sliced)
    np.testing.assert_array_equal(reverse, [2, 0])
    np.testing.assert_array_equal(revisits, [2, 0])
    np.testing.assert_array_equal(steps, [3, 3])
    assert reverse.sum()/steps.sum() == pytest.approx(1/3)


def test_behavior_metric_identity_and_goal_cap(fixture):
    data, _, examples = fixture
    human = human_paths(data, 20, 25)
    metrics = behavior_metrics(human, human, examples['distance'], 20)
    for name in ('behavior_score', 'evolution_score', 'epl_curve_rmse', 'success_curve_mae'):
        assert metrics[name] == 0
    np.testing.assert_array_equal(capped_path([1, GOAL, 34]), [1, GOAL])
    assert len(capped_path(np.ones(60, dtype=int))) == 46


def test_phase6_requires_replicated_likelihoods(tmp_path, monkeypatch):
    from test_gates import runner_checker
    check = runner_checker(tmp_path, monkeypatch, likelihood_status='FAIL')
    with pytest.raises(RuntimeError, match='All likelihood models must pass'):
        check('6')
