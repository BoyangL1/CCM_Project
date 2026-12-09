"""Compare full-map Hybrid, frozen removal, and a refitted local-input Hybrid."""

from pathlib import Path
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from phase_06_behavior.src.policy import temperatures
from phase_07_cognitive_constraints.common import (
    PHASE,
    MAIN_SEEDS,
    PILOT_SEEDS,
    prepare_context,
    simulate_constraints,
    audit_paths,
    cohort_table,
    summarize_cohorts,
    paired_effects,
    source_hashes,
    save_json,
    digest,
    path_digest,
)
from phase_07_cognitive_constraints.explore import SCENARIOS
from phase_07_cognitive_constraints.local_features import REMOVED_FEATURES

VARIANTS = ("full", "frozen_no_layout", "refit_no_layout")


def branch_context(context, checkpoint, variant):
    coefficients = np.asarray(checkpoint["coefficients"], dtype=float).copy()
    if variant != "full":
        coefficients[list(REMOVED_FEATURES)] = 0.0
    return dict(
        context,
        model="hybrid",
        local_only=variant != "full",
        coefficients=coefficients,
        temperature=temperatures(checkpoint["temperature"], np.arange(10)),
    )


def prepare_local_checkpoint(context, output):
    """Reuse the frozen primary checkpoint exactly; fit only for bootstrap."""
    from phase_06_behavior.src.features import build_examples
    from phase_07_cognitive_constraints.map_fit import _check_local, fit_local

    source = PHASE / "hybrid/results/map_information_model.json"
    target = Path(output) / "map_information_model.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        checkpoint = json.loads(source.read_text())
        _check_local(checkpoint, context["parameters"])
        if checkpoint.get("source_checkpoint_sha256") != digest(
            ROOT / "phase_06_behavior/results/model.json"
        ):
            raise ValueError("Saved local checkpoint has a different Phase 6 source")
        shutil.copy2(source, target)
        examples = build_examples(
            context["dataset"], np.asarray(checkpoint["parameters"], dtype=float)
        )
        return checkpoint, examples, True
    checkpoint, examples = fit_local(context)
    save_json(target, checkpoint)
    return checkpoint, examples, False


def run_experiment(output):
    from phase_07_cognitive_constraints.map_fit import evaluate_choices

    context = prepare_context(model="hybrid", full_map=True)
    inputs = source_hashes()
    full = json.loads((ROOT / "phase_06_behavior/results/model.json").read_text())
    local, examples, reused_checkpoint = prepare_local_checkpoint(context, output)
    # The checkpoint is fixed before evaluating mazes 21--25 or adding constraints.
    choice = evaluate_choices(context, local, examples, include_participants=False)
    pd.DataFrame(choice["summary"]).to_csv(
        output / "map_information_choices.csv", index=False
    )
    del examples
    # Keep this diagnostic anchored to the original full-map model even after
    # the primary Hybrid branch switches to the local refit.
    saved_path = PHASE / "hybrid/results/map_information_validation.json"
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else {}
    original = {
        row["condition"]: row["all_paths_sha256"]
        for row in saved.get("checks", [])
        if row["variant"] == "full"
    }
    state_keys = ("parameters", "prior", "prior_bank", "warm_values", "warm_bank")
    states = {key: context[key].copy() for key in state_keys}
    frames, summaries, effects, checks = [], [], [], []
    uniform = simulate_constraints(context, MAIN_SEEDS[:1], epsilon=1.0)
    for variant in VARIANTS:
        branch = branch_context(
            context, local if variant == "refit_no_layout" else full, variant
        )
        np.testing.assert_array_equal(branch["parameters"], context["parameters"])
        if variant != "full":
            baseline = simulate_constraints(branch, MAIN_SEEDS[:1])
            poisoned = dict(branch, distance=np.full_like(branch["distance"], np.nan))
            np.testing.assert_array_equal(
                baseline, simulate_constraints(poisoned, MAIN_SEEDS[:1])
            )
            np.testing.assert_array_equal(
                uniform, simulate_constraints(branch, MAIN_SEEDS[:1], epsilon=1.0)
            )
        current = []
        for name, (delta, horizon, epsilon) in SCENARIOS.items():
            paths = simulate_constraints(
                branch, PILOT_SEEDS, delta, horizon, epsilon, last_maze=20
            )
            audit_paths(paths, branch)
        print(
            f"Pilot complete: {variant}; fixed constraint levels retained", flush=True
        )
        for name, (delta, horizon, epsilon) in SCENARIOS.items():
            paths = simulate_constraints(branch, MAIN_SEEDS, delta, horizon, epsilon)
            count = audit_paths(paths, branch)
            checksum = path_digest(paths)
            if variant == "full" and name in original and checksum != original[name]:
                raise AssertionError(f"Original Hybrid trajectories changed: {name}")
            if variant == "full" and name == "baseline":
                from phase_06_behavior.src.simulation import simulate as simulate_phase6

                reference = simulate_phase6(
                    context["dataset"],
                    context,
                    context["parameters"],
                    context["warm_values"],
                    full,
                    MAIN_SEEDS,
                )
                np.testing.assert_array_equal(paths, reference)
                del reference
            checks.append(
                dict(
                    variant=variant,
                    condition=name,
                    trials=count,
                    all_paths_sha256=checksum,
                )
            )
            current.append(cohort_table(paths, branch, MAIN_SEEDS, name, 0))
            print(
                f"{variant:17s} {name:16s}: success={(paths[:,:,5:]==33).any(-1).mean():.4%}",
                flush=True,
            )
        frame = pd.concat(current, ignore_index=True)
        summary = summarize_cohorts(frame)
        effect = paired_effects(frame, "baseline").drop(columns="success_only_excess")
        for table in (frame, summary, effect):
            table.insert(0, "variant", variant)
        frames.append(frame)
        summaries.append(summary)
        effects.append(effect)
    all_frames = pd.concat(frames, ignore_index=True)
    all_frames[all_frames.group == "overall"].to_csv(
        output / "map_information_cohorts.csv", index=False
    )
    pd.concat(summaries, ignore_index=True).to_csv(
        output / "map_information_summary.csv", index=False
    )
    pd.concat(effects, ignore_index=True).to_csv(
        output / "map_information_effects.csv", index=False
    )
    # Direct paired comparisons with the full-map policy, not independent error bars.
    contrasts = []
    for condition in SCENARIOS:
        frame = all_frames[
            (all_frames.mechanism == condition) & (all_frames.group == "overall")
        ].copy()
        frame["mechanism"] = frame["variant"]
        contrast = paired_effects(frame, "full").drop(columns="success_only_excess")
        contrast.insert(0, "condition", condition)
        contrasts.append(contrast)
    pd.concat(contrasts, ignore_index=True).to_csv(
        output / "map_information_contrasts.csv", index=False
    )
    for key in state_keys:
        np.testing.assert_array_equal(states[key], context[key])
    if source_hashes() != inputs:
        raise AssertionError("Earlier phase inputs changed")
    save_json(
        output / "map_information_protocol.json",
        dict(
            status="EXPLORATORY; no clinical data fitted",
            variants=list(VARIANTS),
            removed_indices=list(REMOVED_FEATURES),
            removed_features=local["removed_features"],
            retained_information=local["information"],
            policy_boundary="Local feature builder accepts only the current legal-action row; no distance or full adjacency input.",
            remaining_assumptions="Exact self-location, known goal coordinates, and the informative open-maze SR prior remain.",
            fitting="Full and frozen use original Phase6 coefficients/temperature. Refit uses 11 retained features on human mazes1-15, "
            "original temperature calibration on mazes16-20. All variants keep the same fitted alpha/gamma/beta.",
            checkpoint_handling="Reuse the saved primary local checkpoint byte-for-byte; fit only if it is missing.",
            checkpoint_reused=reused_checkpoint,
            local_checkpoint_sha256=digest(output / "map_information_model.json"),
            frozen_diagnostic="Removal with fixed coefficients measures dependence of the fitted policy; it is not a refitted competitor.",
            calibration_equivalence="Original calibration may compute excluded features, but their coefficients are exact zero. "
            "Tests verify equivalence to the strict local-input policy used in final rollouts.",
            constraint_fitting="Each variant is fitted without constraints, then frozen for all eight settings; no per-setting refits.",
            scenarios={
                name: dict(delta=d, k=k, epsilon=e)
                for name, (d, k, e) in SCENARIOS.items()
            },
            pilot_seeds=PILOT_SEEDS,
            main_seeds=MAIN_SEEDS,
            train_mazes=[1, 15],
            calibration_mazes=[16, 20],
            evaluation_mazes=[21, 25],
            evaluation_status="Same participants and reused exploratory evaluation; no unseen confirmatory dataset.",
            simulation="Same starts, goal33,45-move cap, normal online learning and reset rules as Phase7; failures retained.",
            uncertainty="95% Monte Carlo t intervals over100 seed cohorts pooling fixed18 participants; paired differences by seed.",
            seed_pairing="Same participant/seed streams, which can shift after paths have different lengths.",
            penalized_excess="L-d* on success;45-d*+1 on timeout; assigned loss, not eventual path length.",
            identification="This map diagnostic does not perform recovery; primary Hybrid single-family recovery is reported separately. Joint recovery is not performed.",
            human_experiment_source="https://pmc.ncbi.nlm.nih.gov/articles/PMC9616735/",
            human_information="Paper reports visibility limited by fog to adjacent modules plus a distal directional cue; "
            "open-maze goal training precedes25 changing layouts. Full-layout distances were not supplied.",
        ),
    )
    return dict(
        status="PASS",
        source_hashes=inputs,
        checks=checks,
        choice_checks=choice["validation"],
        all_full_map_conditions_exact=set(SCENARIOS).issubset(original),
        archived_full_conditions_checked=len(set(SCENARIOS).intersection(original)),
        full_baseline_phase6_paths_exact=True,
        checkpoint_reused=reused_checkpoint,
        fitted_this_run=not reused_checkpoint,
        local_checkpoint_sha256=digest(output / "map_information_model.json"),
        local_policy_ignores_distance=True,
        epsilon_one_paths_equal=True,
        shared_states_unchanged=True,
        evaluation_trials_per_condition=90000,
        fit_seconds=local["runtime_seconds"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    from phase_07_cognitive_constraints.plot import render_map_information

    target = PHASE / "hybrid"
    if args.figures_only:
        path = target / "results/map_information_validation.json"
        report = json.loads(path.read_text())
        report["figure"] = render_map_information(target)
        report["rendering_code_hash"] = digest(PHASE / "plot.py")
        save_json(path, report)
        return
    started = time.perf_counter()
    with (
        threadpool_limits(limits=1),
        tempfile.TemporaryDirectory(prefix="ccm_map_information_") as temporary,
    ):
        stage = Path(temporary)
        (stage / "results").mkdir()
        os.environ["MPLCONFIGDIR"] = str(stage / "matplotlib")
        report = run_experiment(stage / "results")
        report["figure"] = render_map_information(stage)
        report["code_hashes"] = {p.name: digest(p) for p in PHASE.glob("*.py")}
        report["elapsed_seconds"] = time.perf_counter() - started
        save_json(stage / "results/map_information_validation.json", report)
        for folder in ("results", "figures"):
            (target / folder).mkdir(parents=True, exist_ok=True)
            for file in (stage / folder).glob("map_information_*"):
                shutil.copy2(file, target / folder / file.name)
            if folder == "figures":
                # The figure has no suffix after its study prefix.
                shutil.copy2(
                    stage / "figures/map_information.png",
                    target / "figures/map_information.png",
                )
    print(
        f"Completed map-information comparison in {time.perf_counter()-started:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
