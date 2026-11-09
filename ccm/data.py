"""Read the unmodified de Cothi v1 MATLAB release.

Public Python states are zero-based, row-major (goal 33). Source MATLAB states
are one-based, row-major (goal 34). Participant, maze and trial labels are one-based.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
GOAL = 33
ACTIONS = ('N', 'E', 'S', 'W')


@dataclass(frozen=True)
class Dataset:
    trajectories: np.ndarray
    mazes: np.ndarray
    success: np.ndarray
    params: dict[str, np.ndarray]
    stored_ll: dict[str, np.ndarray]
    train_T: np.ndarray
    pre_q: np.ndarray
    goal: int = GOAL


@dataclass(frozen=True)
class Trial:
    participant: int
    maze: int
    trial: int
    states: np.ndarray
    success: float
    start: int | None
    design_start: int


def load_dataset(root: Path | str = ROOT) -> Dataset:
    """Load humans only; no fitting, filtering, imputation or trajectory truncation."""
    raw = Path(root) / 'data' / 'raw'
    human = loadmat(raw / 'Analyses/Humans/humans.mat')
    trajectories = np.empty(human['humans'].shape, dtype=object)
    for ix in np.ndindex(trajectories.shape):
        source = np.asarray(human['humans'][ix]).reshape(-1)
        if not np.all(np.isfinite(source)) or not np.all(source == np.floor(source)):
            raise ValueError(f'Invalid source state values in {ix}')
        trajectories[ix] = source.astype(np.int64) - 1
    mazes = np.stack(loadmat(raw / 'Standard Functions (add to path)/mazes.mat')['mazes'].reshape(-1)).astype(np.int64)
    folders = {'SR': 'SR', 'MB': 'Model-based', 'MF': 'Model-free'}
    params = {name: loadmat(raw / f'Modelling/{folder}/human_params.mat')['ppt_params'].astype(float)
              for name, folder in folders.items()}
    likelihoods = loadmat(raw / 'Analyses/Humans/likelihoods_individuals.mat')
    stored_ll = {}
    for name, prefix in [('SR', 'SR'), ('MB', 'MB'), ('MF', 'Q')]:
        cells = likelihoods[prefix + '_llik']
        values = np.empty(cells.shape, dtype=float)
        for ix in np.ndindex(cells.shape):
            values[ix] = np.asarray(cells[ix], dtype=float).sum()
        stored_ll[name] = values
    return Dataset(trajectories, mazes, human['human_succ'].astype(float), params, stored_ll,
                   loadmat(raw / 'Modelling/SR/train_T.mat')['T'].astype(float),
                   loadmat(raw / 'Modelling/Model-free/PreQ.mat')['PreQ'].astype(float))


def iter_trials(dataset: Dataset) -> Iterator[Trial]:
    """Yield chronological trials within each participant, retaining all labels."""
    for p, m, t in np.ndindex(dataset.trajectories.shape):
        states = dataset.trajectories[p, m, t]
        starts = np.flatnonzero(dataset.mazes[m].reshape(-1) == t + 1)
        if len(starts) != 1:
            raise ValueError(f'Maze {m+1} has {len(starts)} labels for trial {t+1}')
        yield Trial(p + 1, m + 1, t + 1, states, float(dataset.success[p, m, t]),
                    int(states[0]) if len(states) else None, int(starts[0]))


def allowed_next(mazes: np.ndarray) -> np.ndarray:
    """Return (maze,100,4) next states, -1 when blocked; action order N,E,S,W.

    Like original map2allowed.m, only destination traversability is tested.
    Entries for blocked origin states are unused by valid trajectories.
    """
    mazes = np.asarray(mazes)
    if mazes.ndim == 2:
        mazes = mazes[None, :, :]
    if mazes.shape[1:] != (10, 10):
        raise ValueError('The source task requires 10 x 10 mazes')
    result = np.full((len(mazes), 100, 4), -1, dtype=np.int64)
    for state in range(100):
        y, x = divmod(state, 10)
        for action, (dx, dy) in enumerate(((0,-1), (1,0), (0,1), (-1,0))):
            nx, ny = x + dx, y + dy
            if 0 <= nx < 10 and 0 <= ny < 10:
                legal = mazes[:, ny, nx] >= 0
                result[legal, state, action] = 10 * ny + nx
    return result
