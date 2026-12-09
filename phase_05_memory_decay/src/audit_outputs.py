"""Independently audit the published two-memory experiment's persisted files.

Run from any directory. The default prints checks without changing files.
Use --output PATH to save a new audit separately from the archived report.
"""

from collections import deque
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import t as student_t
from ccm.provenance import source_hash_matches

PHASE = ROOT / "phase_05_memory_decay"
RESULTS = PHASE / "results"
DELTAS = np.array([0.0, 0.1, 0.25, 0.5, 0.75])
GOAL = 33


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def same(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, err_msg=label)


def near(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-12, err_msg=label)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def trial_table():
    """Find the trial table, verifying a compressed copy against its manifest."""
    csv_path = RESULTS / "memory_decay_simulation.csv"
    if csv_path.exists():
        return csv_path
    archive_path = csv_path.with_suffix(".csv.gz")
    manifest = json.loads((ROOT / "config/result_archives.json").read_text())
    relative = archive_path.relative_to(ROOT).as_posix()
    item = next(
        (row for row in manifest["archives"] if row["archive"] == relative), None
    )
    require(item is not None, "Missing compressed-table manifest entry")
    require(
        digest(archive_path) == item["archive_sha256"], "Compressed-table hash mismatch"
    )
    checksum = hashlib.sha256()
    byte_count = 0
    with gzip.open(archive_path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            checksum.update(chunk)
            byte_count += len(chunk)
    require(
        byte_count == item["source_bytes"], "Uncompressed-table byte count mismatch"
    )
    require(
        checksum.hexdigest() == item["source_sha256"],
        "Uncompressed-table hash mismatch",
    )
    return archive_path


def shortest_distances(maze):
    """Independent unit-edge BFS, without calling the experiment's A* code."""
    distances = np.full(100, -1, dtype=np.int16)
    distances[GOAL] = 0
    pending = deque([GOAL])
    while pending:
        state = pending.popleft()
        y, x = divmod(state, 10)
        for ny, nx in ((y - 1, x), (y, x + 1), (y + 1, x), (y, x - 1)):
            if 0 <= ny < 10 and 0 <= nx < 10:
                nxt = ny * 10 + nx
                if maze[ny, nx] >= 0 and distances[nxt] < 0:
                    distances[nxt] = distances[state] + 1
                    pending.append(nxt)
    return distances


def interval(values):
    """Mean and 95% t Monte Carlo interval over the 100 seed cohorts."""
    mean = values.mean(axis=1)
    half = student_t.ppf(0.975, 99) * values.std(axis=1, ddof=1) / 10
    return mean, mean - half, mean + half


def check_table(filename, keys, expected):
    table = pd.read_csv(RESULTS / filename, float_precision="round_trip").sort_values(
        keys
    )
    require(len(table) == len(next(iter(expected.values()))), f"{filename}: row count")
    for column, values in expected.items():
        near(table[column].to_numpy(), values, f"{filename}: {column}")
    return table


def main(output=None):
    # Refuse to inspect or certify historical softmax-generator outputs.
    config = json.loads((ROOT / "config/memory_decay_protocol.json").read_text())
    protocol = json.loads((RESULTS / "protocol.json").read_text())
    for name, document in (("config", config), ("published protocol", protocol)):
        require(
            document.get("baseline_protocol") == "original_behavior_sr_td",
            name + ": baseline",
        )
        require(
            document.get("decay_protocol") == "sr_behavior_two_memory_decay_v1",
            name + ": decay",
        )
    for key, value in config.items():
        require(protocol.get(key) == value, "Published configuration differs: " + key)
    same(config["delta_values"], DELTAS, "Five declared deltas")
    same(config["seeds"], np.arange(100), "100 declared seeds")
    require(config["max_steps"] == 45, "Original 45-step cap")

    manifest = json.loads((ROOT / "data/raw/manifest.json").read_text())
    source_hashes = {item["path"]: item["sha256"] for item in manifest["files"]}
    require(
        protocol["original_file_sha256"] == source_hashes, "Source manifest differs"
    )
    hash_counts = {}
    reviewed_source_changes = []
    for section in ("original_file_sha256", "implementation_sha256", "upstream_sha256"):
        require(bool(protocol[section]), "Missing recorded hashes: " + section)
        for name, expected in protocol[section].items():
            current = digest(ROOT / name)
            if section == "implementation_sha256":
                require(
                    source_hash_matches(ROOT / name, expected, root=ROOT),
                    "Hash mismatch: " + name,
                )
                if current != expected:
                    reviewed_source_changes.append(
                        dict(
                            path=name, recorded_sha256=expected, current_sha256=current
                        )
                    )
            else:
                require(current == expected, "Hash mismatch: " + name)
        hash_counts[section] = len(protocol[section])

    params = loadmat(ROOT / "data/raw/Modelling/SR/human_params.mat")["ppt_params"]
    cells = loadmat(ROOT / "data/raw/Standard Functions (add to path)/mazes.mat")[
        "mazes"
    ]
    mazes = np.stack(cells.ravel())
    starts = np.array(
        [
            [np.flatnonzero(maze.ravel() == trial)[0] for trial in range(1, 11)]
            for maze in mazes
        ]
    )
    optimal = np.stack(
        [shortest_distances(maze)[starts[m]] for m, maze in enumerate(mazes)]
    )
    require(np.all(optimal > 0), "Every design start must reach the goal")
    with np.load(RESULTS / "simulated_trajectories.npz", allow_pickle=False) as archive:
        states, counts = archive["states"], archive["node_counts"]
        metadata = {
            key: archive[key]
            for key in ("participant", "delta", "seed", "rng_seed", "alpha", "gamma")
        }
        require(
            int(archive["state_index_base"]) == 0 and int(archive["padding"]) == -1,
            "NPZ state indexing/padding",
        )
    require(
        states.shape == (9000, 25, 10, 46) and counts.shape == (9000, 25, 10),
        "NPZ shapes",
    )
    require(
        np.issubdtype(states.dtype, np.integer)
        and np.issubdtype(counts.dtype, np.integer),
        "NPZ states/counts must be integers",
    )
    participant, delta_index, seed = (axis.ravel() for axis in np.indices((18, 5, 100)))
    expected_metadata = dict(
        participant=participant + 1,
        delta=DELTAS[delta_index],
        seed=seed,
        rng_seed=(participant + 1) * 100000 + seed,
        alpha=params[participant, 0],
        gamma=params[participant, 1],
    )
    for key, expected in expected_metadata.items():
        same(metadata[key], expected, "NPZ metadata: " + key)
    require(np.all((counts >= 2) & (counts <= 46)), "NPZ node counts outside [2,46]")
    lengths = counts - 1
    terminal = np.take_along_axis(states, lengths[..., None], axis=3)[..., 0]
    success = terminal == GOAL
    for begin in range(0, 9000, 100):
        batch = states[begin : begin + 100]
        edges = lengths[begin : begin + 100]
        used = np.arange(46) < counts[begin : begin + 100, ..., None]
        require(np.all((batch[used] >= 0) & (batch[used] < 100)), "NPZ invalid state")
        require(np.all(batch[~used] == -1), "NPZ invalid padding")
        same(
            batch[..., 0], np.broadcast_to(starts, batch.shape[:3]), "NPZ design starts"
        )
        before, after = batch[..., :-1], batch[..., 1:]
        edge_mask = np.arange(45) < edges[..., None]
        step = np.abs(after - before)
        adjacent = (step == 10) | ((step == 1) & (before // 10 == after // 10))
        destinations_open = (
            mazes.reshape(25, 100)[np.arange(25)[None, :, None, None], after.clip(0)]
            >= 0
        )
        require(
            np.all((adjacent & destinations_open)[edge_mask]), "NPZ illegal transition"
        )
        require(not np.any((before == GOAL) & edge_mask), "NPZ post-goal transition")
    require(np.all(success | (lengths == 45)), "NPZ failed trial stopped before cap")
    with np.load(
        ROOT / "phase_03_5_behavior_replication/results/simulated_trajectories.npz",
        allow_pickle=False,
    ) as original:
        same(
            states[delta_index == 0].reshape(18, 100, 25, 10, 46),
            original["states"],
            "All delta=0 paths equal Phase 3.5",
        )
        same(
            counts[delta_index == 0].reshape(18, 100, 25, 10),
            original["node_counts"],
            "All delta=0 node counts equal Phase 3.5",
        )
        same(
            metadata["alpha"][delta_index == 0].reshape(18, 100)[:, 0],
            original["alpha"],
            "Phase 3.5 source alpha",
        )
        same(
            metadata["gamma"][delta_index == 0].reshape(18, 100)[:, 0],
            original["gamma"],
            "Phase 3.5 source gamma",
        )
        for di in range(5):
            same(
                states[delta_index == di, 0, 0].reshape(18, 100, 46),
                original["states"][:, :, 0, 0],
                "First trial unchanged by decay",
            )
    print(
        "NPZ: 2,250,000 valid paths; all 450,000 delta=0 paths match Phase 3.5.",
        flush=True,
    )

    totals = {
        key: np.zeros(5000)
        for key in ("n", "epl", "length", "success", "completed_epl")
    }
    offset = 0
    table_path = trial_table()
    for chunk in pd.read_csv(
        table_path, chunksize=100000, float_precision="round_trip"
    ):
        rows = np.arange(offset, offset + len(chunk))
        require(rows[-1] < 2250000, "CSV has extra rows")
        case, maze, trial = rows // 250, rows % 250 // 10, rows % 10
        edge = lengths[case, maze, trial]
        reached = success[case, maze, trial]
        epl = edge - optimal[maze, trial]
        expected = {key: values[case] for key, values in expected_metadata.items()}
        expected.update(
            maze=maze + 1,
            trial=trial + 1,
            path_length=edge,
            optimal_path_length=optimal[maze, trial],
            EPL=epl,
            success=reached,
            route_censored=~reached,
            hit_step_limit=edge == 45,
            start_state=starts[maze, trial] + 1,
            goal_state=np.full(len(chunk), GOAL + 1),
            terminal_state=terminal[case, maze, trial] + 1,
            completed_EPL=np.where(reached, epl, np.nan),
        )
        require(set(chunk.columns) == set(expected), "Unexpected CSV schema")
        for key, values in expected.items():
            same(chunk[key].to_numpy(), values, f"CSV rows {offset}+: {key}")
        group = (delta_index[case] * 100 + seed[case]) * 10 + trial
        for key, weight in dict(
            n=np.ones(len(chunk)),
            epl=epl,
            length=edge,
            success=reached,
            completed_epl=epl * reached,
        ).items():
            totals[key] += np.bincount(group, weights=weight, minlength=5000)
        offset += len(chunk)
    require(offset == 2250000, "CSV row count")
    same(
        totals["n"],
        np.full(5000, 450),
        "Every delta/seed/trial contains 18*25 observations",
    )
    epl = (totals["epl"] / 450).reshape(5, 100, 10)
    rate = (totals["success"] / 450).reshape(5, 100, 10)
    mean_length = (totals["length"] / 450).reshape(5, 100, 10)
    completed = np.divide(
        totals["completed_epl"],
        totals["success"],
        out=np.full(5000, np.nan),
        where=totals["success"] > 0,
    ).reshape(5, 100, 10)
    di, si, ti = (axis.ravel() for axis in np.indices((5, 100, 10)))
    check_table(
        "seed_cohort_learning_curves.csv",
        ["delta", "seed", "trial"],
        dict(
            delta=DELTAS[di],
            seed=si,
            trial=ti + 1,
            mean_epl=epl.ravel(),
            success_rate=rate.ravel(),
            mean_path_length=mean_length.ravel(),
            censored_rate=(1 - rate).ravel(),
            completed_mean_epl=completed.ravel(),
        ),
    )
    x = np.arange(1, 11)
    centered = x - x.mean()
    slope = (epl * centered).sum(axis=2) / (centered @ centered)
    mean_epl, mean_success = epl.mean(axis=2), rate.mean(axis=2)
    cap_only = 45 - optimal.mean(axis=0)
    cap_slope = float(cap_only @ centered / (centered @ centered))
    check_table(
        "cap_only_reference.csv",
        ["trial"],
        dict(
            trial=x,
            mean_optimal_path_length=optimal.mean(axis=0),
            cap_only_epl=cap_only,
        ),
    )
    di, si = (axis.ravel() for axis in np.indices((5, 100)))
    check_table(
        "learning_slopes.csv",
        ["delta", "seed"],
        dict(
            delta=DELTAS[di],
            seed=si,
            learning_slope=slope.ravel(),
            cap_only_reference_slope=np.full(500, cap_slope),
            slope_minus_cap_reference=(slope - cap_slope).ravel(),
            mean_epl=mean_epl.ravel(),
            success_rate=mean_success.ravel(),
            paired_slope_change_vs_delta0=(slope - slope[0]).ravel(),
            extra_epl_vs_delta0=(mean_epl - mean_epl[0]).ravel(),
            success_change_vs_delta0=(mean_success - mean_success[0]).ravel(),
        ),
    )
    pooled_completed = totals["completed_epl"].reshape(5, 100, 10).sum(axis=1)
    pooled_completed /= totals["success"].reshape(5, 100, 10).sum(axis=1)
    curve_epl, curve_low, curve_high = interval(epl)
    curve_rate, rate_low, rate_high = interval(rate)
    check_table(
        "epl_by_trial_and_decay.csv",
        ["delta", "trial"],
        dict(
            delta=np.repeat(DELTAS, 10),
            trial=np.tile(x, 5),
            mean_epl=curve_epl.ravel(),
            mc_ci95_low=curve_low.ravel(),
            mc_ci95_high=curve_high.ravel(),
            success_rate=curve_rate.ravel(),
            success_mc_ci95_low=rate_low.ravel(),
            success_mc_ci95_high=rate_high.ravel(),
            censored_rate=(1 - curve_rate).ravel(),
            completed_mean_epl=pooled_completed.ravel(),
            mean_path_length=mean_length.mean(axis=1).ravel(),
            seed_cohorts=np.full(50, 100),
        ),
    )
    summary = dict(
        delta=DELTAS,
        seed_cohorts=np.full(5, 100),
        cap_only_reference_slope=np.full(5, cap_slope),
    )
    for values, columns in (
        (slope, ("mean_learning_slope", "mc_ci95_low", "mc_ci95_high")),
        (
            slope - slope[0],
            (
                "paired_slope_change_vs_delta0",
                "paired_change_ci95_low",
                "paired_change_ci95_high",
            ),
        ),
        (mean_epl, ("mean_epl", "mean_epl_ci95_low", "mean_epl_ci95_high")),
        (mean_success, ("success_rate", "success_mc_ci95_low", "success_mc_ci95_high")),
        (
            mean_epl - mean_epl[0],
            ("mean_extra_epl", "extra_epl_ci95_low", "extra_epl_ci95_high"),
        ),
        (
            mean_success - mean_success[0],
            (
                "paired_success_change_vs_delta0",
                "paired_success_change_ci95_low",
                "paired_success_change_ci95_high",
            ),
        ),
    ):
        summary.update(zip(columns, interval(values)))
    check_table("learning_slope_summary.csv", ["delta"], summary)
    validation = json.loads((RESULTS / "validation.json").read_text())
    require(
        validation["simulation_rows"] == offset
        and validation["zero_decay_exact_match"] is True
        and validation["zero_decay_trajectories_compared"] == 450000
        and validation["numerical_validation"] == "PASS",
        "Validation report counts/checks",
    )
    near(
        validation["baseline_success_rate"],
        mean_success[0].mean(),
        "Validation baseline success",
    )
    reported = pd.DataFrame(validation["slopes"]).sort_values("delta")
    for column, expected in summary.items():
        near(
            reported[column].to_numpy(),
            expected,
            "Validation embedded summary: " + column,
        )

    figure_names = (
        "epl_by_trial_and_decay",
        "learning_slope_vs_decay",
        "success_by_trial_and_decay",
        "success_rate_vs_decay",
    )
    for name in figure_names:
        path = PHASE / "figures" / f"{name}.png"
        signature = b"\x89PNG\r\n\x1a\n"
        require(path.stat().st_size > 1000, "Missing/empty figure: " + path.name)
        with path.open("rb") as stream:
            require(
                stream.read(len(signature)) == signature,
                "Invalid figure format: " + path.name,
            )
    report = dict(
        status="PASS",
        baseline_protocol=protocol["baseline_protocol"],
        decay_protocol=protocol["decay_protocol"],
        serialized_cases_checked=9000,
        serialized_trajectories_checked=2250000,
        csv_rows_checked=offset,
        zero_decay_phase35_paths_exactly_matched=450000,
        legal_transitions_starts_goal_stopping_and_padding="PASS",
        fixed_source_parameters_rng_seeds_and_case_ids="PASS",
        csv_fields_exactly_match_npz_and_independent_bfs="PASS",
        csv_float_reader='pandas.read_csv(float_precision="round_trip")',
        cohort_means_ols_slopes_paired_changes_and_mc_intervals="PASS",
        source_and_upstream_hashes="PASS",
        verified_hash_counts=hash_counts,
        implementation_hash_check="PASS: exact hashes or explicitly reviewed cleanup mapping",
        reviewed_source_changes=reviewed_source_changes,
        trial_table=table_path.relative_to(ROOT).as_posix(),
        figure_files_verified=4,
        scientific_validation_status=validation["status"],
        scope="Persisted artifact consistency; does not change the exploratory scientific status.",
        recomputed_results=[
            dict(
                delta=float(delta),
                mean_epl=float(mean_epl[i].mean()),
                mean_learning_slope=float(slope[i].mean()),
                success_rate=float(mean_success[i].mean()),
            )
            for i, delta in enumerate(DELTAS)
        ],
        audit_script_sha256=digest(Path(__file__)),
    )
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Optional destination for the current audit JSON"
    )
    main(parser.parse_args().output)
