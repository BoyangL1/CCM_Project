"""Run historical phases 1–6 with their scientific prerequisite checks.

For Phase 07 use phase_07_cognitive_constraints/run.py. With no --phase
argument this runner recomputes all historical stages, including expensive fits.
"""

from pathlib import Path
import argparse
import importlib.metadata
import json
import os
import platform
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from threadpoolctl import threadpool_limits

PHASES = {
    "1": "phase_01_data",
    "2": "phase_02_epl",
    "3": "phase_03_replication",
    "3.5": "phase_03_5_behavior_replication",
    "4": "phase_04_recovery",
    "4.5": "phase_04_5_inverse_temperature",
    "5": "phase_05_memory_decay",
    "6": "phase_06_behavior",
}


def read_gate(phase):
    path = ROOT / phase / "results/validation.json"
    if not path.exists():
        raise RuntimeError(f"Missing prerequisite validation: {path}")
    return json.loads(path.read_text())


def check_prerequisites(number):
    number = str(number)
    if number not in PHASES:
        raise ValueError(f"Unknown phase: {number}")
    prerequisites = [] if number == "1" else ["1"] if number == "2" else ["1", "2"]
    for previous in prerequisites:
        if read_gate(PHASES[previous]).get("status") != "PASS":
            raise RuntimeError(f"{PHASES[previous]} must pass first")
    if number in ("3.5", "4", "4.5", "5", "6"):
        gate = read_gate(PHASES["3"])
        if any(
            gate.get(name, {}).get("status") != "PASS" for name in ("SR", "MB", "MF")
        ):
            raise RuntimeError(
                "All likelihood models must pass before behavior replication, recovery or decay"
            )
    if number == "5":
        behavior = read_gate(PHASES["3.5"])
        if (
            behavior.get("status") != "PASS"
            or behavior.get("baseline_protocol") != "original_behavior_sr_td"
        ):
            raise RuntimeError(
                "Phase 3.5 original behavior replication must pass before memory decay"
            )
        gate = record_memory_gate()
        if not gate["allowed_to_run"]:
            raise SystemExit(gate["reason"])
        return gate


def run_script(path):
    saved_argv = sys.argv
    try:
        sys.argv = [str(path)]
        return runpy.run_path(str(path), run_name="__main__")
    finally:
        sys.argv = saved_argv


def record_memory_gate():
    module = runpy.run_path(str(ROOT / "phase_05_memory_decay/src/run.py"))
    return module["check_gate"]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=PHASES,
        help="Run one phase after checking previous validation files",
    )
    args = parser.parse_args()
    run_script(ROOT / "scripts/fetch_original.py")
    versions = {
        p: importlib.metadata.version(p)
        for p in [
            "numpy",
            "scipy",
            "pandas",
            "matplotlib",
            "numba",
            "threadpoolctl",
            "pytest",
        ]
    }
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": versions,
        "threads_per_process": 1,
        "phases": {},
    }
    try:
        with threadpool_limits(limits=1):
            for number in [args.phase] if args.phase else PHASES:
                memory_gate = check_prerequisites(number)
                if memory_gate is not None:
                    report["memory_decay_gate"] = memory_gate
                phase = PHASES[number]
                print(f"Running {phase}", flush=True)
                start = time.perf_counter()
                run_script(ROOT / phase / "src/run.py")
                report["phases"][phase] = {
                    "elapsed_seconds": time.perf_counter() - start,
                    "validation": read_gate(phase),
                }
    finally:
        (ROOT / "data/processed").mkdir(parents=True, exist_ok=True)
        (ROOT / "data/processed/execution.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
