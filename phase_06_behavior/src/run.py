"""Train, calibrate and evaluate one interpretable hybrid navigation model."""

from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ccm-matplotlib")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ccm.data import load_dataset, allowed_next
from ccm.sr import pack_trajectories
from phase_04_5_inverse_temperature.src.fit import fit_sr
from phase_06_behavior.src.features import build_examples, capped_path
from phase_06_behavior.src.policy import fit_linear, predict
from phase_06_behavior.src.simulation import (
    simulate,
    initial_memories,
    human_paths,
    behavior_metrics,
    curve_table,
    trajectory_similarity,
)

PHASE = ROOT / "phase_06_behavior"
SR_COLUMNS = [
    "participant",
    "alpha",
    "gamma",
    "beta",
    "nll",
    "converged",
    "boundary_alpha",
    "boundary_gamma",
    "boundary_beta",
]
# Only fitted-model dependencies require refitting when reusing a checkpoint.
MODEL_SOURCES = {
    "ccm/data.py",
    "ccm/sr.py",
    "ccm/sr_beta.py",
    "phase_04_5_inverse_temperature/src/fit.py",
    "phase_06_behavior/src/features.py",
    "phase_06_behavior/src/policy.py",
    "phase_06_behavior/src/simulation.py",
}
PROTOCOL = dict(
    model="hybrid",
    train_mazes=[1, 15],
    validation_mazes=[16, 20],
    test_mazes=[21, 25],
    cap=45,
    truncation="first grid goal or 45 transitions for human and generated paths",
    prediction="prequential conditional prediction, observed past actions but never future actions",
    rollout="human SR warmup mazes1-15; generated actions and memory from maze16 onward",
    starts="observed initial cell as external task condition",
    temperature="late + (early-late)*exp(-zero_based_trial/tau)",
    early_grid=[0.8, 1.0, 1.25, 1.5],
    late_grid=[0.65, 0.8, 0.95],
    tau_grid=[0.5, 1.5, 3.0],
    validation_seeds=list(range(20)),
    refinement_seeds=list(range(500, 600)),
    test_seeds=list(range(1000, 1100)),
    validation_nll_tolerance=0.03,
    selection="minimum refined eligible evolution_score; NLL <= constant0.8 NLL +0.03",
    evolution_score="mean maze/trial EPL W1 +10*success cell MAE +5*maze occupancy TV +EPL trial curve RMSE +10*success trial curve MAE",
    information="full maze geometry and goal known; SR and route/visit memories learned causally",
    test_status="reused exploratory evaluation: these mazes were inspected in the previous Phase06 comparison",
    interpretation="predictive coefficients, not identified cognitive causes; prior recovery FAIL unchanged",
)


def save_json(path, value):
    """Serialize NumPy values without allowing non-finite JSON numbers."""

    def serial(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)

    path.write_text(json.dumps(value, default=serial, indent=2, allow_nan=False) + "\n")


def provenance():
    """Record the source files and inputs used by a newly fitted checkpoint."""
    paths = [
        ROOT / "data/raw/manifest.json",
        ROOT / "phase_04_recovery/results/validation.json",
        ROOT / "phase_04_5_inverse_temperature/src/fit.py",
        *sorted((ROOT / "ccm").glob("*.py")),
        *sorted((PHASE / "src").glob("*.py")),
    ]
    manifest = json.loads((ROOT / "data/raw/manifest.json").read_text())
    paths.extend(
        ROOT / item["path"] for item in manifest["files"] if item["path"].startswith("data/raw/")
    )
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def fit_core(dataset, output):
    """Fit SR anchors and shared Hybrid weights using only mazes 1–15."""
    diagnostics, parameters = [], []
    for p in range(18):
        paths = np.empty((15, 10), dtype=object)
        for ix in np.ndindex(paths.shape):
            paths[ix] = capped_path(dataset.trajectories[p][ix])
        fit = fit_sr(pack_trajectories(paths), allowed_next(dataset.mazes[:15]), dataset.train_T)
        if not fit["converged"]:
            raise RuntimeError(f"Participant {p+1} SR fit did not converge")
        diagnostics.append(dict(participant=p + 1, **fit))
        parameters.append([fit["alpha"], fit["gamma"], fit["beta"]])
    pd.DataFrame(diagnostics)[SR_COLUMNS].to_csv(output / "sr_parameters.csv", index=False)
    examples = build_examples(dataset, parameters)
    train = examples["index"][:, 1] < 15
    coefficients, fit = fit_linear(
        examples["x"][train], examples["mask"][train], examples["y"][train]
    )
    model = dict(
        name="hybrid",
        parameters=parameters,
        coefficients=coefficients,
        temperature=dict(early=0.8, late=0.8, tau=1.0),
        protocol=PROTOCOL,
        fit_diagnostics=fit,
    )
    print("Fitted SR anchors and the single hybrid core", flush=True)
    return model, examples


def calibrate(dataset, model, examples):
    """Choose temperature on mazes 16–20; evaluation mazes are excluded."""
    val = (examples["index"][:, 1] >= 15) & (examples["index"][:, 1] < 20)
    memory = initial_memories(dataset, model["parameters"])
    human = human_paths(dataset, 15, 20)
    rows = []

    def score(schedule, seeds, stage):
        candidate = dict(model, temperature=schedule)
        probs = predict(
            candidate, examples["x"][val], examples["mask"][val], examples["index"][val, 2]
        )
        nll = float(-np.log(probs[np.arange(val.sum()), examples["y"][val]]).mean())
        paths = simulate(
            dataset,
            examples,
            np.asarray(model["parameters"]),
            memory,
            candidate,
            seeds,
            last_maze=20,
        )
        return dict(
            stage=stage,
            **schedule,
            validation_nll=nll,
            **behavior_metrics(paths, human, examples["distance"], 15),
        )

    constant = dict(early=0.8, late=0.8, tau=1.0)
    reference = score(constant, PROTOCOL["validation_seeds"], "coarse")
    ceiling = reference["validation_nll"] + PROTOCOL["validation_nll_tolerance"]
    reference["eligible"] = True
    rows.append(reference)
    for early, late, tau in itertools.product(
        PROTOCOL["early_grid"], PROTOCOL["late_grid"], PROTOCOL["tau_grid"]
    ):
        if early == late:
            continue  # constant already included
        row = score(dict(early=early, late=late, tau=tau), PROTOCOL["validation_seeds"], "coarse")
        row["eligible"] = row["validation_nll"] <= ceiling
        rows.append(row)
    shortlist = sorted([r for r in rows if r["eligible"]], key=lambda r: r["evolution_score"])[:5]
    if reference not in shortlist:
        shortlist.append(reference)
    for row in shortlist:
        refined = score(
            {key: row[key] for key in ("early", "late", "tau")},
            PROTOCOL["refinement_seeds"],
            "refined",
        )
        refined["eligible"] = refined["validation_nll"] <= ceiling
        rows.append(refined)
    eligible = [r for r in rows if r["stage"] == "refined" and r["eligible"]]
    selected = min(eligible, key=lambda r: (r["evolution_score"], r["validation_nll"]))
    model["temperature"] = {key: selected[key] for key in ("early", "late", "tau")}
    model["selection"] = dict(
        selected=selected,
        rule=PROTOCOL["selection"],
        test_used_for_selection=False,
        validation_nll_ceiling=ceiling,
        coarse_count=sum(r["stage"] == "coarse" for r in rows),
        refined_count=sum(r["stage"] == "refined" for r in rows),
        constant_reference=next(
            r for r in rows if r["stage"] == "refined" and r["early"] == r["late"]
        ),
    )
    print(
        f"Validation selected {model['temperature']}, evolution score {selected['evolution_score']:.4f}",
        flush=True,
    )


def evaluate(dataset, model, examples, output):
    """Score human choices and autonomous paths separately on mazes 21–25."""
    test = examples["index"][:, 1] >= 20
    index, y, mask = examples["index"][test], examples["y"][test], examples["mask"][test]
    probs = predict(model, examples["x"][test], mask, index[:, 2])
    loss = -np.log(probs[np.arange(len(y)), y])
    correct = probs.argmax(axis=1) == y
    memory = initial_memories(dataset, model["parameters"])
    paths = simulate(
        dataset, examples, np.asarray(model["parameters"]), memory, model, PROTOCOL["test_seeds"]
    )[:, :, 5:]
    human = human_paths(dataset, 20, 25)
    np.savez_compressed(
        output / "paths_hybrid.npz", paths=paths, seeds=PROTOCOL["test_seeds"], first_maze=21
    )
    participant = []
    for p in range(18):
        take = index[:, 0] == p
        participant.append(
            dict(
                participant=p + 1,
                actions=int(take.sum()),
                correct=int(correct[take].sum()),
                accuracy=correct[take].mean(),
                nll=loss[take].mean(),
            )
        )
    participant = pd.DataFrame(participant)
    participant.to_csv(output / "participant_prediction.csv", index=False)
    pd.DataFrame(
        [
            dict(
                trial=t + 1,
                actions=int((index[:, 2] == t).sum()),
                accuracy=correct[index[:, 2] == t].mean(),
                nll=loss[index[:, 2] == t].mean(),
            )
            for t in range(10)
        ]
    ).to_csv(output / "prediction_by_trial.csv", index=False)
    bootstrap = np.random.default_rng(20261129).integers(0, 18, (5000, 18))
    samples = participant.correct.to_numpy()[bootstrap].sum(
        axis=1
    ) / participant.actions.to_numpy()[bootstrap].sum(axis=1)
    low, high = np.quantile(samples, [0.025, 0.975])
    exact, jaccard = trajectory_similarity(paths, human)
    metrics = dict(
        actions=len(y),
        accuracy=float(correct.mean()),
        nll=float(loss.mean()),
        brier=float(np.mean(np.sum((probs - np.eye(4)[y]) ** 2, axis=1))),
        accuracy_low=low,
        accuracy_high=high,
        trajectory_exact_match=exact,
        trajectory_state_jaccard=jaccard,
        **behavior_metrics(paths, human, examples["distance"], 20),
    )
    save_json(output / "test_metrics.json", metrics)
    pd.concat(
        [
            curve_table(human, examples["distance"], 20, "human"),
            curve_table(paths, examples["distance"], 20, "hybrid"),
        ]
    ).to_csv(output / "test_learning_curves.csv", index=False)
    print(
        f"Action accuracy {metrics['accuracy']:.4%}; full-path match {exact:.4%}; EPL curve RMSE {metrics['epl_curve_rmse']:.4f}",
        flush=True,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", "evaluate"],
        default="all",
        help="all: fit, calibrate, and evaluate; evaluate: reuse the saved checkpoint",
    )
    args = parser.parse_args()
    from scripts.run_all import check_prerequisites

    check_prerequisites("6")
    started = time.perf_counter()
    with (
        threadpool_limits(limits=1),
        tempfile.TemporaryDirectory(prefix="ccm_phase6_") as temporary,
    ):
        stage = Path(temporary)
        output = stage / "results"
        output.mkdir()
        dataset = load_dataset()
        if args.stage == "evaluate":
            model = json.loads((PHASE / "results/model.json").read_text())
            if model["protocol"] != PROTOCOL:
                raise RuntimeError("Protocol changed; rerun all")
            for name, sha in model["provenance"].items():
                if name not in MODEL_SOURCES and not name.startswith("data/raw/"):
                    continue
                if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha:
                    raise RuntimeError(f"Source changed: {name}; rerun all")
            shutil.copy2(PHASE / "results/sr_parameters.csv", output / "sr_parameters.csv")
            examples = build_examples(dataset, model["parameters"])
        else:
            model, examples = fit_core(dataset, output)
            calibrate(dataset, model, examples)
            model["provenance"] = provenance()
        save_json(output / "model.json", model)  # freeze before computing test metrics
        metrics = evaluate(dataset, model, examples, output)
        validation = dict(
            status="EXPLORATORY",
            execution_status="COMPLETE",
            model="hybrid",
            selected=metrics,
            elapsed_seconds=time.perf_counter() - started,
            upstream_recovery="FAIL (unchanged)",
            parameter_recovery="not established",
            packages={
                key: importlib.metadata.version(key)
                for key in ["numpy", "scipy", "pandas", "numba", "matplotlib"]
            },
            provenance=provenance(),
        )
        save_json(output / "validation.json", validation)
        from phase_06_behavior.src.audit import audit

        validation["audit"] = audit(stage)
        save_json(output / "validation.json", validation)
        from phase_06_behavior.src.report import write_report

        write_report(stage)
        # Replace only Phase06 generated directories, after fitting, audit and rendering pass.
        for name in ["results", "figures"]:
            target = PHASE / name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(stage / name, target)
        shutil.copy2(stage / "README.md", PHASE / "README.md")


if __name__ == "__main__":
    main()
