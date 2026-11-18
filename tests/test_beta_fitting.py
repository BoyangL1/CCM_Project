"""Checks for the optimization coordinates and nested SR fits."""
import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from threadpoolctl import threadpool_limits

from ccm.data import allowed_next, load_dataset
from ccm.sr import pack_trajectories
from phase_04_5_inverse_temperature.src.fit import (
    _projected_gradient, _select_best, fit_sr, log_beta_objective,
)


def test_log_beta_gradient_matches_finite_differences():
    data = load_dataset()
    packed = pack_trajectories(data.trajectories[0, :2])
    allowed = allowed_next(data.mazes[:2])
    point = np.array([0.43, 0.81, np.log(7.0)])
    with threadpool_limits(limits=1):
        _, gradient = log_beta_objective(point, packed, allowed, data.train_T)
        numeric = np.empty(3)
        for coordinate in range(3):
            offset = np.eye(3)[coordinate] * 1e-6
            plus = log_beta_objective(point + offset, packed, allowed, data.train_T)[0]
            minus = log_beta_objective(point - offset, packed, allowed, data.train_T)[0]
            numeric[coordinate] = (plus - minus) / 2e-6
    np.testing.assert_allclose(gradient, numeric, atol=2e-5, rtol=2e-5)


def test_free_fit_contains_fixed_beta_submodel():
    data = load_dataset()
    packed = pack_trajectories(data.trajectories[0, :2])
    allowed = allowed_next(data.mazes[:2])
    with threadpool_limits(limits=1):
        fixed = fit_sr(packed, allowed, data.train_T, free_beta=False)
        start = (fixed['alpha'], fixed['gamma'], 1.0)
        free = fit_sr(packed, allowed, data.train_T, extra_starts=[start])
    assert fixed['beta'] == 1.0
    assert free['nll'] <= fixed['nll'] + 1e-7
    assert 0.01 <= free['beta'] <= 100.0 + 1e-10
    assert free['n_starts'] >= 10
    assert free['n_converged'] > 0
    assert free['n_nonfinite'] == 0
    assert free['nll_spread'] >= 0.0


def test_selection_does_not_hide_a_better_nonconverged_solution():
    failed = OptimizeResult(x=np.array([0.2, 0.8]), fun=10., success=False)
    worse = OptimizeResult(x=np.array([0.4, 0.8]), fun=10.01, success=True)
    tied = OptimizeResult(x=np.array([0.3, 0.8]), fun=10. + 1e-9, success=True)
    assert _select_best([failed, worse])[0] is failed
    assert _select_best([failed, worse, tied])[0] is tied
    with pytest.raises(RuntimeError, match='nonfinite'):
        _select_best([OptimizeResult(x=np.array([np.nan]), fun=np.inf, success=False)])


def test_projected_gradient_respects_active_bounds():
    assert _projected_gradient([0., 1.], [2., -3.], [(0., 1.), (0., 1.)]) == 0.
    assert _projected_gradient([0., 1.], [-2., 3.], [(0., 1.), (0., 1.)]) == 3.


def test_invalid_extra_starts_are_rejected_before_optimization():
    with pytest.raises(ValueError, match='within bounds'):
        fit_sr(None, None, None, extra_starts=[(.5, .8, 0.)])
    with pytest.raises(ValueError, match='beta=1'):
        fit_sr(None, None, None, free_beta=False, extra_starts=[(.5, .8, 5.)])
