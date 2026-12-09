"""Paired Pure SR/Hybrid experiments, causal simulation and compact metrics.

Primary Hybrid uses the saved local-feature refit; Phase 6's full-map policy
remains an explicit reference. Pure SR uses the same participant anchors,
task conditions and constraint definitions. Constraints act on SR memory/prediction
or the final action mixture; all fitted parameters stay fixed.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import t as student_t

from ccm.data import GOAL, allowed_next, load_dataset
from ccm.sr import initial_values, pack_trajectories
from ccm.navigation_baselines import capped_trials, prepare_memories
from phase_06_behavior.src.features import distances, action_features
from phase_06_behavior.src.policy import temperatures
from phase_06_behavior.src.simulation import path_habits, path_statistics, policy_step
from phase_07_cognitive_constraints import memory_decay as decay
from phase_07_cognitive_constraints import limited_planning as planning
from phase_07_cognitive_constraints import lapses as lapse
from phase_07_cognitive_constraints.local_features import (
    REMOVED_FEATURES,
    action_features as local_action_features,
)

ROOT = Path(__file__).resolve().parents[1]
PHASE = Path(__file__).resolve().parent
MODELS = ("pure_sr", "hybrid")
MODULES = {m.NAME: m for m in (decay, planning, lapse)}
CAP = 45
TRAIN_END = 15
TEST_START = 20
MAIN_SEEDS = tuple(range(1000, 1100))
PILOT_SEEDS = tuple(range(200, 210))
RECOVERY_SEEDS = tuple(range(2000, 2020))
METRICS = (
    "success",
    "penalized_excess",
    "capped_excess",
    "revisit_rate",
    "reverse_rate",
)


def save_json(path, obj):
    """Write portable metadata, converting NumPy values and rejecting NaNs."""

    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(obj, indent=2, default=convert, allow_nan=False) + "\n"
    )


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def path_digest(paths):
    return hashlib.sha256(np.asarray(paths, dtype="<i2").tobytes()).hexdigest()


def source_hashes():
    """Record upstream inputs without changing their historical result files."""
    names = [
        "phase_06_behavior/results/model.json",
        "phase_06_behavior/results/sr_parameters.csv",
        "phase_06_behavior/results/validation.json",
        "phase_06_behavior/heatmap_comparison/results/metrics.csv",
        "ccm/data.py",
        "ccm/sr.py",
        "ccm/navigation_baselines.py",
        "phase_06_behavior/src/features.py",
        "phase_06_behavior/src/simulation.py",
        "phase_06_behavior/src/policy.py",
        "phase_06_behavior/results/test_metrics.json",
        "data/raw/Analyses/Humans/humans.mat",
        "data/raw/Standard Functions (add to path)/mazes.mat",
        "data/raw/Modelling/SR/train_T.mat",
    ]
    return {name: digest(ROOT / name) for name in names}


@njit(cache=True)
def warm_bank(bank, alpha, gamma, states, next_states):
    """Replay training transitions into a private finite-horizon value bank."""
    out = bank.copy()
    for i in range(len(states)):
        planning.update_bank(out, states[i], next_states[i], alpha, gamma)
    return out


def prepare_context(max_horizon=32, model="hybrid", *, full_map=False):
    """Load frozen policies; Hybrid defaults to its saved local-feature refit.

    ``full_map=True`` selects the unchanged Phase 6 Hybrid reference explicitly.
    ``model='pure_sr'`` uses only the Phase 6 anchors, without a Hybrid checkpoint.
    This entry point never fits parameters or recalibrates temperature.
    """
    if model not in MODELS:
        raise ValueError(model)
    if full_map and model != "hybrid":
        raise ValueError("The full-map reference is only available for Hybrid")
    data = load_dataset()
    phase6_path = ROOT / "phase_06_behavior/results/model.json"
    phase6 = json.loads(phase6_path.read_text())
    local_only = model == "hybrid" and not full_map
    policy_path = (
        PHASE / "hybrid/results/map_information_model.json"
        if local_only
        else phase6_path
    )
    checkpoint = json.loads(policy_path.read_text()) if local_only else phase6
    parameters = np.asarray(checkpoint["parameters"], dtype=float)
    np.testing.assert_array_equal(
        parameters, np.asarray(phase6["parameters"], dtype=float)
    )
    table = pd.read_csv(
        ROOT / "phase_06_behavior/results/sr_parameters.csv",
        float_precision="round_trip",
    )
    np.testing.assert_array_equal(
        parameters, table[["alpha", "gamma", "beta"]].to_numpy()
    )
    coefficients = np.asarray(checkpoint["coefficients"], dtype=float)
    if local_only:
        if checkpoint.get("name") != "local_hybrid":
            raise ValueError(
                "Primary Hybrid requires the saved local_hybrid checkpoint"
            )
        if checkpoint.get("source_checkpoint_sha256") != digest(phase6_path):
            raise ValueError(
                "Local Hybrid checkpoint does not match its Phase 6 source"
            )
        np.testing.assert_array_equal(checkpoint["removed_indices"], REMOVED_FEATURES)
        np.testing.assert_array_equal(
            coefficients[list(REMOVED_FEATURES)], np.zeros(len(REMOVED_FEATURES))
        )
    assert checkpoint["protocol"]["train_mazes"] == [1, 15]
    assert checkpoint["protocol"]["validation_mazes"] == [16, 20]
    assert checkpoint["protocol"]["test_mazes"] == [21, 25]
    allowed = allowed_next(data.mazes)
    prior = np.array(
        [initial_values(gamma, data.train_T) for _, gamma, _ in parameters]
    )
    warm_values = prepare_memories(data, "sr", parameters)[0]
    banks, prior_banks = [], []
    for p, (alpha, gamma, _) in enumerate(parameters):
        bank = planning.initial_bank(gamma, data.train_T, max_horizon, GOAL)
        prior_banks.append(bank.copy())
        packed = pack_trajectories(capped_trials(data.trajectories[p, :TRAIN_END]))
        banks.append(warm_bank(bank, alpha, gamma, *packed[:2]))
    starts = np.array([int(path[0]) for path in data.trajectories.flat]).reshape(
        data.trajectories.shape
    )
    distance = distances(
        allowed
    )  # Policy input only for the explicit full-map Hybrid reference.
    optimal = distance[np.arange(25)[None, :, None], starts]
    # Complexity is operationalized by required route length, not an unmeasured cognitive construct.
    cutpoints = np.quantile(optimal[:, 15:20].ravel(), [1 / 3, 2 / 3]).tolist()
    complexity = np.digitize(optimal, cutpoints, right=True)
    return dict(
        model=model,
        local_only=local_only,
        coefficients=coefficients,
        policy_source=str(policy_path.relative_to(ROOT)),
        policy_sha256=digest(policy_path),
        temperature=temperatures(checkpoint["temperature"], np.arange(10)),
        dataset=data,
        parameters=parameters,
        prior=prior,
        warm_values=warm_values,
        warm_bank=np.asarray(banks),
        prior_bank=np.asarray(prior_banks),
        allowed=allowed,
        starts=starts,
        distance=distance,
        optimal=optimal,
        complexity=complexity,
        complexity_cutpoints=cutpoints,
        max_horizon=max_horizon,
    )


@njit(cache=True)
def action_weights(values, neighbors, beta, epsilon):
    """Return stable softmax weights, with lapses restricted to legal actions."""
    top = -np.inf
    for a in range(4):
        if neighbors[a] >= 0:
            top = max(top, values[neighbors[a]])
    weights = np.zeros(4)
    for a in range(4):
        if neighbors[a] >= 0:
            weights[a] = np.exp(beta * (values[neighbors[a]] - top))
    lapse.mix_weights(weights, neighbors, epsilon)
    return weights


@njit(cache=True)
def _forget_sr_to_identity(values, delta):
    """Goal column of M <- (1-delta) M + delta I; keep the known goal reward."""
    if delta:
        for state in range(len(values)):
            if state == GOAL:
                values[state] = 1.0
            else:
                values[state] *= 1.0 - delta


@njit(cache=True)
def _simulate(
    parameters,
    prior,
    prior_banks,
    warm_values,
    warm_banks,
    allowed,
    starts,
    seeds,
    delta,
    horizon,
    epsilon,
    use_bank,
    first_maze,
    last_maze,
    cap,
    hybrid,
    local_only,
    distance,
    coefficients,
    temperature,
    sr_forgetting=False,
    history_decay=0.0,
    route_decay=0.0,
):
    """Generate padded paths with private state and the original random streams.

    SR survives maze boundaries; route/maze counts reset at each maze and
    within-trial visits reset at each trial. Only the explicit full-map branch
    passes global geometry to the policy. Trial-end forgetting follows normal
    learning and count accumulation, including on timeout trials.
    """
    paths = np.full(
        (len(parameters), len(seeds), last_maze - first_maze, 10, cap + 1),
        -1,
        dtype=np.int16,
    )
    for p in range(len(parameters)):
        alpha, gamma, beta = parameters[p]
        for j in range(len(seeds)):
            # Matches Phase06's exact stream and one draw per executed move.
            np.random.seed(int(seeds[j]) + p * 100003)
            values = warm_values[p].copy()
            bank = warm_banks[p].copy()
            for m in range(first_maze, last_maze):
                history, edges = np.zeros(100), np.zeros((100, 4))
                for trial in range(10):
                    state = starts[p, m, trial]
                    paths[p, j, m - first_maze, trial, 0] = state
                    visits, previous = np.zeros(100), 4
                    visits[state] = 1
                    actions = np.zeros(cap, dtype=np.int64)
                    length = 0
                    for step in range(cap):
                        if state == GOAL:
                            break
                        read_values = bank[horizon] if horizon >= 0 else values
                        if hybrid:
                            if local_only:
                                features = local_action_features(
                                    state,
                                    previous,
                                    trial,
                                    step,
                                    read_values,
                                    beta,
                                    allowed[m, state],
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
                                    read_values,
                                    beta,
                                    allowed[m],
                                    distance[m],
                                    visits,
                                    history,
                                    edges,
                                )
                            weights = policy_step(
                                features,
                                allowed[m, state],
                                coefficients,
                                temperature[trial],
                            )
                            lapse.mix_weights(weights, allowed[m, state], epsilon)
                        else:
                            weights = action_weights(
                                read_values, allowed[m, state], beta, epsilon
                            )
                        draw, cumulative, chosen = (
                            np.random.random() * weights.sum(),
                            0.0,
                            int(np.argmax(weights)),
                        )
                        for a in range(4):
                            cumulative += weights[a]
                            if draw < cumulative:
                                chosen = a
                                break
                        nxt = allowed[m, state, chosen]
                        if nxt < 0:
                            raise ValueError("Illegal generated move")
                        # Ordinary SR learning always remains active, including epsilon=1.
                        values[state] += alpha * (gamma * values[nxt] - values[state])
                        if use_bank:
                            planning.update_bank(bank, state, nxt, alpha, gamma)
                        paths[p, j, m - first_maze, trial, step + 1] = nxt
                        actions[step] = chosen
                        visits[nxt] += 1
                        previous, length = chosen, step + 1
                        state = nxt
                    if hybrid:
                        history += visits
                        if state == GOAL:
                            for step in range(length):
                                edges[
                                    paths[p, j, m - first_maze, trial, step],
                                    actions[step],
                                ] += 1
                        # Forget raw counts after adding this trial, including failures.
                        # Within-trial visits and their reset rule remain unchanged.
                        if history_decay:
                            history *= 1.0 - history_decay
                        if route_decay:
                            edges *= 1.0 - route_decay
                    if sr_forgetting:
                        _forget_sr_to_identity(values, delta)
                        if use_bank and delta:
                            for h in range(1, len(bank)):
                                _forget_sr_to_identity(bank[h], delta)
                    else:
                        # Preserve the original prior-reversion operations exactly.
                        decay.apply_decay(values, prior[p], delta)
                        if use_bank and delta:
                            # Decay the representation read by a finite-horizon policy.
                            # Layer zero remains the fixed goal reward in either mode.
                            for h in range(1, len(bank)):
                                decay.apply_decay(bank[h], prior_banks[p, h], delta)
    return paths


def simulate(context, mechanism, level, seeds, last_maze=25):
    """Run one constraint family through the shared simulator."""
    if mechanism not in MODULES:
        raise ValueError(mechanism)
    delta = float(level) if mechanism == decay.NAME else 0.0
    epsilon = float(level) if mechanism == lapse.NAME else 0.0
    horizon = int(level) if mechanism == planning.NAME else -1
    if mechanism == planning.NAME and float(level) != horizon:
        raise ValueError("Invalid prediction horizon")
    return simulate_constraints(
        context,
        seeds,
        delta,
        horizon,
        epsilon,
        last_maze,
        _use_bank=mechanism == planning.NAME,
    )


def simulate_constraints(
    context,
    seeds,
    delta=0.0,
    horizon=-1,
    epsilon=0.0,
    last_maze=25,
    *,
    _use_bank=False,
    sr_forgetting=False,
    history_decay=0.0,
    route_decay=0.0,
):
    """Combine constraints without changing fitted parameters or online learning.

    By default, delta retains its original meaning: SR reversion toward the
    pre-learning prior. With sr_forgetting=True it instead forgets toward the
    identity SR, shrinking non-goal values while keeping the goal value at one.
    The selected target also applies to every positive finite-horizon layer;
    layer zero remains fixed. The two SR targets are never applied together.

    Hybrid history_decay and route_decay multiply the raw across-trial visit
    and successful-edge counts after accumulating each trial, including failures.
    Within-trial visits are not decayed. These rates do not affect Pure SR.
    The internal flag preserves the original infinity-bank control calculation.
    """
    if not isinstance(sr_forgetting, bool):
        raise ValueError("sr_forgetting must be a Python bool")
    delta, epsilon = float(delta), float(epsilon)
    history_decay, route_decay = float(history_decay), float(route_decay)
    if not all(
        0 <= value <= 1 for value in (delta, epsilon, history_decay, route_decay)
    ):
        raise ValueError("Probability out of range")
    if (
        not np.isfinite(horizon)
        or int(horizon) != horizon
        or horizon < -1
        or horizon > context["max_horizon"]
    ):
        raise ValueError("Invalid prediction horizon")
    horizon = int(horizon)
    if not 15 < last_maze <= 25:
        raise ValueError("Invalid maze range")
    seeds = np.asarray(seeds, dtype=np.int64)
    if (
        seeds.ndim != 1
        or not len(seeds)
        or np.any(seeds < 0)
        or np.any(seeds + 18 * 100003 >= 2**32)
    ):
        raise ValueError("Invalid seeds")
    return _simulate(
        context["parameters"],
        context["prior"],
        context["prior_bank"],
        context["warm_values"],
        context["warm_bank"],
        context["allowed"],
        context["starts"],
        seeds,
        delta,
        horizon,
        epsilon,
        _use_bank or horizon >= 0,
        15,
        last_maze,
        CAP,
        context.get("model", "hybrid") == "hybrid",
        context.get("local_only", False),
        context["distance"],
        context["coefficients"],
        context["temperature"],
        sr_forgetting,
        history_decay,
        route_decay,
    )


def audit_paths(paths, context, first_maze=15):
    """Independent coordinates and stopping checks; vectorized over all cohorts."""
    if not np.array_equal(
        paths[..., 0],
        np.broadcast_to(
            context["starts"][:, None, first_maze : first_maze + paths.shape[2]],
            paths.shape[:-1],
        ),
    ):
        raise AssertionError("Starting cells changed")
    count = (paths >= 0).sum(-1)
    if np.any(count < 1):
        raise AssertionError("Empty path")
    terminal = np.take_along_axis(paths, (count - 1)[..., None], axis=-1)[..., 0]
    if not np.all((terminal == GOAL) | (count == CAP + 1)):
        raise AssertionError("Incorrect stop")
    if np.any((paths == GOAL).any(-1) & (terminal != GOAL)):
        raise AssertionError("Continued after goal")
    if np.any((paths == GOAL).sum(-1) > 1):
        raise AssertionError("Continued after goal")
    left, right = paths[..., :-1], paths[..., 1:]
    legal = right >= 0
    if np.any(left[legal] < 0):
        raise AssertionError("Noncontiguous padding")
    if not np.all(
        np.abs(left[legal] // 10 - right[legal] // 10)
        + np.abs(left[legal] % 10 - right[legal] % 10)
        == 1
    ):
        raise AssertionError("Nonadjacent move")
    for m in range(paths.shape[2]):
        state = paths[:, :, m]
        valid = state >= 0
        if np.any(context["dataset"].mazes[first_maze + m].ravel()[state[valid]] == -1):
            raise AssertionError("Wall visited")
    return int(np.prod(paths.shape[:-1]))


def cohort_table(paths, context, seeds, mechanism, level, validation_only=False):
    """One row per seed cohort/group, never treats actions as independent samples.

    Penalized excess = (steps-d*) on success; (45-d*+1) on timeout.
    It is an explicitly assigned capped loss, NOT latent route length after timeout.
    """
    steps, success, excess = path_statistics(paths, context["distance"], 15)
    reversals, revisits, moves = path_habits(paths)
    shape = steps.shape
    reversals, revisits, moves = (
        x.reshape(shape) for x in (reversals, revisits, moves)
    )
    penalized = excess + (~success)
    optimal = context["optimal"][:, 15 : 15 + paths.shape[2]]
    complexity = context["complexity"][:, 15 : 15 + paths.shape[2]]
    rows = []
    splits = [("validation", slice(0, min(5, paths.shape[2])))]
    if paths.shape[2] > 5 and not validation_only:
        splits.append(("evaluation", slice(5, 10)))
    for split, mazes in splits:
        size = steps[:, 0, mazes].shape
        groups = [("overall", "all", np.ones(size, dtype=bool))]
        if split == "evaluation":
            groups += [
                ("trial", str(t + 1), np.broadcast_to(np.arange(10) == t, size))
                for t in range(10)
            ]
            groups += [
                ("complexity", name, complexity[:, mazes] == i)
                for i, name in enumerate(("short", "medium", "long"))
            ]
        for group, label, mask in groups:
            n = int(mask.sum())
            if not n:
                continue
            for j, seed in enumerate(seeds):
                succ = success[:, j, mazes][mask]
                n_success = int(succ.sum())
                n_moves = int(moves[:, j, mazes][mask].sum())
                row = dict(
                    mechanism=mechanism,
                    level=level,
                    split=split,
                    group=group,
                    bin=label,
                    seed=int(seed),
                    trials=n,
                    successes=n_success,
                    timeouts=n - n_success,
                    moves=n_moves,
                    revisit_moves=int(revisits[:, j, mazes][mask].sum()),
                    reverse_moves=int(reversals[:, j, mazes][mask].sum()),
                    success=n_success / n,
                    penalized_excess=float(penalized[:, j, mazes][mask].mean()),
                    capped_excess=float(excess[:, j, mazes][mask].mean()),
                    revisit_rate=float(
                        revisits[:, j, mazes][mask].sum() / max(n_moves, 1)
                    ),
                    reverse_rate=float(
                        reversals[:, j, mazes][mask].sum() / max(n_moves, 1)
                    ),
                    success_excess_sum=float(excess[:, j, mazes][mask][succ].sum()),
                    optimal_mean=float(optimal[:, mazes][mask].mean()),
                )
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_cohorts(frame):
    """Aggregate independent seed cohorts, conditional on the fixed participants.

    Mean/interval columns use seed-level outcomes. Successful-only excess is
    retained as a secondary descriptive measure; failures remain in all other
    outcomes and must not be omitted from interpretation.
    """
    keys = ["mechanism", "level", "split", "group", "bin"]
    rows = []
    for key, group in frame.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        row["cohorts"] = len(group)
        row["trials"] = int(group.trials.sum())
        for metric in METRICS:
            values = group[metric].to_numpy()
            half = (
                student_t.ppf(0.975, len(values) - 1)
                * values.std(ddof=1)
                / np.sqrt(len(values))
                if len(values) > 1
                else 0.0
            )
            row[metric] = float(values.mean())
            row[metric + "_low"], row[metric + "_high"] = float(
                values.mean() - half
            ), float(values.mean() + half)
        row["success_only_excess"] = (
            float(group.success_excess_sum.sum() / group.successes.sum())
            if group.successes.sum()
            else None
        )
        rows.append(row)
    return pd.DataFrame(rows)


def paired_effects(frame, baseline_mechanism=decay.NAME, baseline_level=0):
    """Paired seed-cohort differences, conditional on the fixed people and mazes."""
    base = frame[
        (frame.mechanism == baseline_mechanism) & (frame.level == baseline_level)
    ].copy()
    keys = ["split", "group", "bin", "seed"]
    joint = frame.merge(
        base[keys + list(METRICS)],
        on=keys,
        suffixes=("", "_baseline"),
        validate="many_to_one",
    )
    for metric in METRICS:
        joint[metric] -= joint[metric + "_baseline"]
    return summarize_cohorts(joint)
