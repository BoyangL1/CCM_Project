"""Baseline source-policy parity, derivative and autonomous-history checks."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative

from ccm.data import GOAL, allowed_next, load_dataset
from ccm.sr import initial_values, pack_trajectories
from ccm.other_models import mb_likelihood, mf_likelihood
from ccm.navigation_baselines import (capped_trials, _mb_design, mb_objective,
    mf_objective, prepare_memories, simulate_baseline)
from phase_06_behavior.src.features import build_examples
from phase_06_behavior.src.simulation import initial_memories, simulate


@pytest.fixture(scope='module')
def data():
    return load_dataset()


@pytest.fixture(scope='module')
def packed(data):
    trajectories = capped_trials(data.trajectories[0,:3])
    allowed = allowed_next(data.mazes[:3])
    packed = pack_trajectories(trajectories)
    design = _mb_design(*packed[:3],allowed,(data.mazes[:3]==-1).reshape(3,100))
    return trajectories,allowed,packed,design


def test_free_beta_one_matches_verified_mb_mf_likelihood(data,packed):
    trajectories,allowed,packed,design = packed
    alpha,gamma = .37,.83
    mb,_ = mb_objective(np.array([gamma,0.]),*design[:3])
    mf,_ = mf_objective(np.array([alpha,gamma,0.]),*packed[:3],allowed,data.pre_q)
    assert mb == pytest.approx(-mb_likelihood(trajectories,data.mazes[:3],gamma).total_ll,abs=1e-10)
    assert mf == pytest.approx(-mf_likelihood(trajectories,data.mazes[:3],alpha,gamma,data.pre_q).total_ll,abs=1e-10)


def test_mb_analytic_gradient(packed):
    *_,design = packed
    theta = np.array([.81,np.log(8.)])
    _,gradient = mb_objective(theta,*design[:3])
    numerical = approx_derivative(lambda x:mb_objective(x,*design[:3])[0],theta).ravel()
    np.testing.assert_allclose(gradient,numerical,rtol=1e-6,atol=1e-5)


def test_mf_analytic_gradient(data,packed):
    _,allowed,packed,_ = packed
    theta = np.array([.37,.81,np.log(8.)])
    args = (*packed[:3],allowed,data.pre_q)
    _,gradient = mf_objective(theta,*args)
    numerical = approx_derivative(lambda x:mf_objective(x,*args)[0],theta).ravel()
    np.testing.assert_allclose(gradient,numerical,rtol=2e-5,atol=2e-5)


@pytest.mark.parametrize('name',['sr','mb','mf'])
def test_warmup_never_uses_future_human_actions(data,name):
    parameters = np.tile([.3,.8,8.],(18,1))
    changed_paths = data.trajectories.copy()
    for p in range(18):
        for m in range(15,25):
            for t in range(10):
                changed_paths[p,m,t] = changed_paths[p,m,t][:1]
    changed = replace(data,trajectories=changed_paths)
    original_memory = prepare_memories(data,name,parameters)
    changed_memory = prepare_memories(changed,name,parameters)
    for a,b in zip(original_memory,changed_memory): np.testing.assert_array_equal(a,b)
    original_paths = simulate_baseline(data,name,parameters,[7])
    np.testing.assert_array_equal(original_paths,simulate_baseline(changed,name,parameters,[7]))
    # Independent coordinate check and first-goal/cap stopping for every saved path.
    assert original_paths.shape == (18,1,10,10,46)
    for p in range(18):
        for m in range(10):
            for t in range(10):
                path = original_paths[p,0,m,t]; path = path[path>=0]
                assert path[0] == data.trajectories[p,m+15,t][0]
                assert path[-1] == GOAL or len(path)==46
                assert GOAL not in path[:-1]
                for s,n in zip(path[:-1],path[1:]):
                    assert abs(s//10-n//10)+abs(s%10-n%10)==1
                    assert data.mazes[m+15].ravel()[n]>=0


def test_pure_sr_matches_single_feature_hybrid_generator(data):
    parameters = np.tile([.3,.8,8.],(18,1))
    examples = build_examples(data,parameters)
    coef = np.zeros(examples['x'].shape[-1]); coef[0] = 1.
    model = dict(coefficients=coef,temperature=dict(early=1.,late=1.,tau=1.))
    expected = simulate(data,examples,parameters,initial_memories(data,parameters),model,[31])
    actual = simulate_baseline(data,'sr',parameters,[31])
    np.testing.assert_array_equal(actual,expected)


def test_uniform_beta_zero_ignores_values(data):
    parameters = np.tile([.3,.8,0.],(18,1))
    # Common seeds and starts yield the exact same legal random walks.
    sr = simulate_baseline(data,'sr',parameters,[13])
    np.testing.assert_array_equal(sr,simulate_baseline(data,'mb',parameters,[13]))
    np.testing.assert_array_equal(sr,simulate_baseline(data,'mf',parameters,[13]))
