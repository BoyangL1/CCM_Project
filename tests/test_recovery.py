"""Independent numerical checks for SR parameter recovery."""
import importlib.util
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from ccm.data import load_dataset, allowed_next
from ccm.sr import simulate_sr

spec = importlib.util.spec_from_file_location('recovery_run', Path(__file__).resolve().parents[1]/'phase_04_recovery/src/run.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def test_recovery_gradient_and_full_matrix_agree():
    data = load_dataset()
    with threadpool_limits(limits=1):
        checks = recovery.validate_objective(data, allowed_next(data.mazes))
    assert checks['gradient_max_absolute_error'] < 1e-4
    assert checks['objective_vs_full_matrix_absolute_error'] < 1e-8


def test_simulator_seed_replay_and_legal_paths():
    data = load_dataset()
    allowed = allowed_next(data.mazes[:2])
    with threadpool_limits(limits=1):
        a = simulate_sr(data.mazes[:2], .4, .8, data.train_T, seed=123, allowed=allowed)
        b = simulate_sr(data.mazes[:2], .4, .8, data.train_T, seed=123, allowed=allowed)
    for ix in np.ndindex(a.shape):
        assert np.array_equal(a[ix], b[ix])
        assert len(a[ix]) <= 46
        for state, nxt in zip(a[ix][:-1], a[ix][1:]):
            assert nxt in allowed[ix[0], state]
        assert 33 not in a[ix][:-1]
