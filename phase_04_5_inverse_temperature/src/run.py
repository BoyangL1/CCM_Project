"""Run Phase 04.5 with compact fit results and original-maze illustrations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import itertools
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ccm-matplotlib")

import pandas as pd
from phase_04_5_inverse_temperature.src import experiment as exp
from phase_04_5_inverse_temperature.src.plot_results import make_plots
from phase_04_5_inverse_temperature.src.trajectory_examples import (
    generate_trajectory_examples,
)

PHASE = ROOT / "phase_04_5_inverse_temperature"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_jobs(pool, function, jobs, label):
    pending = [pool.submit(function, job) for job in jobs]
    rows = []
    for future in as_completed(pending):
        rows.append(future.result())
        if len(rows) % 15 == 0 or len(rows) == len(jobs):
            print(f"{label}: {len(rows)}/{len(jobs)}", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, default=10, help="Recovery replicates per cell (at least5)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Independent processes; one BLAS thread each",
    )
    args = parser.parse_args()
    if args.seeds < 5 or args.workers < 1:
        parser.error("Use at least five seeds per cell and one worker.")
    with tempfile.TemporaryDirectory(prefix="ccm_phase45_") as temporary:
        execute(args, Path(temporary))


def execute(args, stage):
    from scripts.run_all import check_prerequisites

    check_prerequisites("4.5")
    started = time.monotonic()
    input_hashes = exp.input_provenance()
    previous = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for phase in ["phase_04_recovery", "phase_05_memory_decay"]
        for p in (ROOT / phase / "results").glob("*.json")
    }
    exp.initialize_worker()
    checks = exp.numerical_checks()
    protocol = exp.protocol(args.seeds, args.workers)
    # Persist the design before fitting, alongside the pending output set.
    # Failed computation cannot pair an old result set with a new protocol.
    write_json(stage / "protocol.json", protocol)
    human_jobs = list(itertools.product(range(1, 19), ["full", "train"]))
    recovery_jobs = list(
        itertools.product(exp.ALPHAS, exp.GAMMAS, exp.BETAS, range(args.seeds))
    )
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=exp.initialize_worker,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        human = run_jobs(pool, exp.human_job, human_jobs, "Human fits")
        recovery = run_jobs(pool, exp.recovery_job, recovery_jobs, "Recovery")
    human = human.sort_values(["participant", "fit_scope"]).reset_index(drop=True)
    recovery = recovery.sort_values(
        ["alpha_true", "gamma_true", "beta_true", "seed"]
    ).reset_index(drop=True)
    cells = exp.recovery_summary(recovery)
    validation = exp.summarize(human, recovery, cells, checks)
    validation.update(
        input_sha256=input_hashes,
        packages={
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "scipy",
                "pandas",
                "numba",
                "matplotlib",
                "threadpoolctl",
            ]
        },
        python=sys.version,
        elapsed_seconds=time.monotonic() - started,
        human_rows=len(human),
        recovery_datasets=len(recovery),
        synthetic_trials=int(recovery.n_trials.sum()),
    )
    validation["prior_validation_files_unchanged"] = all(
        hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == digest
        for p, digest in previous.items()
    )
    if not validation["prior_validation_files_unchanged"]:
        raise RuntimeError("Previous validation files changed during Phase04.5")
    sources = [
        "ccm/sr.py",
        "ccm/sr_beta.py",
        "ccm/data.py",
        "scripts/run_all.py",
        "tests/test_sr_beta.py",
        "tests/test_beta_fitting.py",
        "tests/test_beta_experiment.py",
        "tests/test_trajectory_examples.py",
    ] + [str(p.relative_to(ROOT)) for p in sorted((PHASE / "src").glob("*.py"))]
    validation["code_sha256"] = {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources
    }
    for name, frame in [
        ("human_fits", human),
        ("recovery_fits", recovery),
        ("recovery_summary", cells),
    ]:
        path = stage / f"{name}.csv"
        frame.to_csv(path, index=False)
        saved = pd.read_csv(path, float_precision="round_trip")
        pd.testing.assert_frame_equal(frame, saved, check_dtype=False)
    make_plots(human, recovery, stage)
    trajectories = generate_trajectory_examples(
        stage, stage / "human_fits.csv", data=exp.DATA
    )
    validation["trajectory_illustrations"] = {
        key: trajectories[key]
        for key in [
            "status",
            "protocol",
            "cases",
            "trials",
            "display_seed",
            "simulated_sessions",
            "original_generator_trajectories_exactly_matched",
        ]
    }
    validation["output_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(stage.iterdir())
    }
    write_json(stage / "validation.json", validation)
    for p in stage.iterdir():
        destination = PHASE / ("figures" if p.suffix == ".png" else "results") / p.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(p.read_bytes())
    print(
        json.dumps(
            {
                k: validation[k]
                for k in [
                    "status",
                    "recovery_status",
                    "human_comparison",
                    "recovery_by_beta",
                    "elapsed_seconds",
                ]
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
