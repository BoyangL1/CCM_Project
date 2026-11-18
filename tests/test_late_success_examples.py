"""Outcome-selected examples retain deterministic selection and honest controls."""
import numpy as np
import pandas as pd
import pytest

from ccm.data import allowed_next, load_dataset
from phase_04_5_inverse_temperature.src import late_success_examples as late


def test_fallback_uses_candidate_order_not_highest_success_rate():
    cases = ((15, 23, 9), (15, 24, 9), (15, 25, 9))
    results = {case: dict(eligible=True, free_goal_count=count, reason=None)
               for case, count in zip(cases, (0, 22, 123))}
    selected, rejected = late.select_case(cases, results)
    assert selected == cases[1]
    assert len(rejected) == 1 and rejected[0]['case'] == cases[0]
    assert rejected[0]['free_goal_count'] == 0


def test_selection_records_ineligible_and_exhausted_candidates():
    cases = ((1, 21, 8), (1, 22, 8), (1, 23, 8))
    results = {
        cases[0]: dict(eligible=False, free_goal_count=9, reason='Human start mismatch'),
        cases[1]: dict(eligible=True, free_goal_count=0, reason=None),
        cases[2]: dict(eligible=True, free_goal_count=1, reason=None),
    }
    selected, rejected = late.select_case(cases, results)
    assert selected == cases[2]
    assert [item['case'] for item in rejected] == list(cases[:2])
    assert rejected[0]['reason'] == 'Human start mismatch'
    assert rejected[1]['reason'] == 'No new-model goal among the searched seeds'


def test_selection_fails_explicitly_when_all_declared_candidates_fail():
    case = (15, 23, 9)
    with pytest.raises(RuntimeError, match='No successful example'):
        late.select_case((case,), {case: dict(eligible=True, free_goal_count=0, reason=None)})


def test_first_success_seed_is_not_shortest_path_and_keeps_same_seed_control(monkeypatch):
    data = load_dataset()
    case = (1, 22, 10)
    monkeypatch.setattr(late, 'CANDIDATE_GROUPS', ((case,),))
    human = data.trajectories[0, 21, 9]
    assert len(human) - 1 == 17 and human[-1] == data.goal
    start = int(human[0])
    allowed = allowed_next(data.mazes)
    neighbor = int(next(n for n in allowed[21, start] if n >= 0 and n != data.goal))
    failure = np.array([start, neighbor] * 23)  #45 transitions without the goal.
    first_success = np.r_[np.tile([start, neighbor], 14), human]
    assert len(first_success) - 1 == 45  #Goal on the final allowed move is success.
    calls = []

    def session(path):
        paths = np.empty((25, 10), dtype=object)
        for ix in np.ndindex(paths.shape):
            paths[ix] = path.copy()
        return paths

    def original(mazes, alpha, gamma, transition, seed, **kwargs):
        assert len(mazes) == 25 and kwargs['max_steps'] == 45
        assert (alpha, gamma) == tuple(data.params['SR'][0])
        calls.append(('original', seed))
        return session(failure if seed == 1 else human)

    def free(mazes, alpha, gamma, beta, transition, seed, **kwargs):
        assert len(mazes) == 25 and (alpha, gamma, beta) == (.3, .8, 7.)
        calls.append(('free', seed))
        return session((failure, first_success, human)[seed])

    monkeypatch.setattr(late, 'simulate_sr', original)
    monkeypatch.setattr(late, 'simulate_sr_beta', free)
    fits = pd.DataFrame([dict(participant=1, fit_scope='full', free_alpha=.3,
                              free_gamma=.8, free_beta=7.)])
    examples, selection, audit = late.build_late_successes(data, fits, n_seeds=3)
    example = examples[0]
    assert example['display_seed'] == selection[0]['first_successful_seed'] == 1
    np.testing.assert_array_equal(example['paths']['free'], first_success)
    np.testing.assert_array_equal(example['paths']['original'], failure)
    np.testing.assert_array_equal(example['paths']['human'], human)
    assert example['outcomes']['free']['reached_goal']
    assert not example['outcomes']['original']['reached_goal']
    assert example['outcomes']['free']['steps'] == 45
    assert example['outcomes']['free']['goal_count'] == 2
    assert example['outcomes']['free']['goal_rate'] == pytest.approx(2 / 3)
    assert example['outcomes']['original']['goal_count'] == 2
    assert audit[0]['selected_seed'] == 1 and audit[0]['free_goal_count'] == 2
    assert calls == [(model, seed) for seed in range(3) for model in ('original', 'free')]
