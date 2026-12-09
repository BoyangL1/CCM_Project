"""Run paired Pure SR and local-refit Hybrid constraints, recovery and figures.

All generated artifacts are staged in a temporary directory and published only
after numerical checks and figure generation succeed. Earlier phases are read-only.
"""

from pathlib import Path
import argparse
import hashlib
import importlib.metadata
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

from ccm.navigation_baselines import simulate_baseline
from phase_07_cognitive_constraints.common import (
    PHASE,
    MODELS,
    MODULES,
    MAIN_SEEDS,
    PILOT_SEEDS,
    RECOVERY_SEEDS,
    METRICS,
    prepare_context,
    simulate,
    audit_paths,
    cohort_table,
    summarize_cohorts,
    paired_effects,
    source_hashes,
    save_json,
    digest,
    path_digest,
)


def select_matches(pilot_summary, cutpoints):
    """Freeze severity comparisons from validation-only pilot seeds.

    Target 20% relative loss of baseline success. A match must be impaired and each
    member within 1 percentage point of target; this does not assert equivalence.
    If a three-family match is impossible, retain the feasible planning/lapse pair.
    """
    frame = pilot_summary[
        (pilot_summary.group == "overall") & (pilot_summary.split == "validation")
    ]
    baseline = float(
        frame[(frame.mechanism == "memory_decay") & (frame.level == 0)].success.iloc[0]
    )
    target = 0.8 * baseline
    candidates, choices = {}, []
    for mechanism in MODULES:
        sub = frame[frame.mechanism == mechanism]
        sub = sub[sub.level != (-1 if mechanism == "limited_planning" else 0)].copy()
        sub["target_gap"] = abs(sub.success - target)
        candidates[mechanism] = sub
        best = sub.sort_values(["target_gap", "level"]).iloc[0]
        eligible = bool(best.success < baseline and abs(best.success - target) <= 0.01)
        choices.append(
            dict(
                mechanism=mechanism,
                level=float(best.level),
                validation_success=float(best.success),
                target_gap=float(best.target_gap),
                eligible=eligible,
                direction="worse" if best.success < baseline else "better_or_equal",
            )
        )
    three_way = all(c["eligible"] for c in choices)
    profiles = (
        [dict(mechanism=c["mechanism"], level=c["level"]) for c in choices]
        if three_way
        else []
    )
    pair = None
    if not three_way:
        # Match TWO actually impaired mechanisms; memory improvement is never relabelled impairment.
        rows = []
        for _, a in candidates["limited_planning"].iterrows():
            for _, b in candidates["lapses"].iterrows():
                if a.success >= baseline or b.success >= baseline:
                    continue
                rows.append(
                    (
                        abs(a.success - target)
                        + abs(b.success - target)
                        + abs(a.success - b.success),
                        a,
                        b,
                    )
                )
        if rows:
            feasible = [
                item
                for item in rows
                if abs(item[1].success - item[2].success) <= 0.01
                and max(abs(item[1].success - target), abs(item[2].success - target))
                <= 0.02
            ]
            _, a, b = min(feasible or rows, key=lambda item: item[0])
            acceptable = bool(
                abs(a.success - b.success) <= 0.01
                and max(abs(a.success - target), abs(b.success - target)) <= 0.02
            )
            pair = dict(
                eligible=acceptable,
                validation_gap=float(abs(a.success - b.success)),
                conditions=[
                    dict(
                        mechanism=str(r.mechanism),
                        level=float(r.level),
                        validation_success=float(r.success),
                    )
                    for r in (a, b)
                ],
            )
            if acceptable:
                profiles = [
                    {k: c[k] for k in ("mechanism", "level")}
                    for c in pair["conditions"]
                ]
    # A second, stronger calibration-only target was used for the recovery cells.
    # Retain BOTH pairs even if only one transfers to the evaluation mazes.
    stronger = None
    strong_target = 0.4 * baseline
    strong_rows = []
    for _, a in candidates["limited_planning"].iterrows():
        for _, b in candidates["lapses"].iterrows():
            if a.success >= baseline or b.success >= baseline:
                continue
            if (
                abs(a.success - b.success) > 0.01
                or max(abs(a.success - strong_target), abs(b.success - strong_target))
                > 0.02
            ):
                continue
            strong_rows.append(
                (
                    abs(a.success - strong_target)
                    + abs(b.success - strong_target)
                    + abs(a.success - b.success),
                    a,
                    b,
                )
            )
    if strong_rows:
        _, a, b = min(strong_rows, key=lambda item: item[0])
        stronger = dict(
            eligible=True,
            target_validation_success=strong_target,
            validation_gap=float(abs(a.success - b.success)),
            conditions=[
                dict(
                    mechanism=str(r.mechanism),
                    level=float(r.level),
                    validation_success=float(r.success),
                )
                for r in (a, b)
            ],
        )
        profiles.extend(
            dict(mechanism=c["mechanism"], level=c["level"], linestyle="--")
            for c in stronger["conditions"]
            if not any(
                p["mechanism"] == c["mechanism"] and p["level"] == c["level"]
                for p in profiles
            )
        )
    # An unsuccessful match is reported; the evaluated grids/seeds are frozen after the pilot.
    if not profiles:
        profiles = [
            dict(mechanism="limited_planning", level=8),
            dict(mechanism="lapses", level=0.35),
        ]
    return dict(
        selection_data="pilot seeds200-209, mazes16-20 only",
        baseline_validation_success=baseline,
        target_validation_success=target,
        rule="target 0.8*baseline success; each within0.01 absolute; only actual impairment",
        two_way_rule="both impaired; pair success gap<=0.01; each within0.02 of target; minimize sum of two target gaps and pair gap",
        three_way_eligible=three_way,
        three_way_candidates=choices,
        two_way=pair,
        stronger_two_way=stronger,
        profile_conditions=profiles,
        profile_status=(
            "matched_on_validation"
            if three_way or (pair and pair["eligible"]) or stronger
            else "unmatched_descriptive"
        ),
        complexity_cutpoints=cutpoints,
    )


def pilot(context, output):
    if context["model"] not in MODELS:
        raise ValueError(context["model"])
    rows = []
    for name, module in MODULES.items():
        for level in module.PILOT_LEVELS:
            paths = simulate(context, name, level, PILOT_SEEDS, last_maze=20)
            audit_paths(paths, context)
            table = cohort_table(
                paths, context, PILOT_SEEDS, name, level, validation_only=True
            )
            rows.append(summarize_cohorts(table))
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(output / "pilot.csv", index=False)
    matching = select_matches(summary, context["complexity_cutpoints"])
    matching["model"] = context["model"]
    if (
        context["model"] == "hybrid"
        and matching["profile_status"] == "unmatched_descriptive"
    ):
        matching["profile_conditions"] = [
            dict(mechanism="memory_decay", level=0.5),
            dict(mechanism="limited_planning", level=1),
            dict(mechanism="lapses", level=0.35),
        ]
        matching["profile_selection"] = (
            "Predefined descriptive conditions; severity match unavailable."
        )
    save_json(output / "matching.json", matching)
    print(f"Pilot {context['model']}: validation-only success by condition", flush=True)
    print(
        summary[["mechanism", "level", "success", "revisit_rate"]].to_string(
            index=False
        ),
        flush=True,
    )
    print("Three-way impairment match:", matching["three_way_eligible"], flush=True)
    return summary, matching


def main_experiment(context, stage):
    if context["model"] not in MODELS:
        raise ValueError(context["model"])
    frames, hashes = [], []
    baseline = simulate(context, "memory_decay", 0.0, MAIN_SEEDS)
    if context["model"] == "pure_sr":
        reference = simulate_baseline(
            context["dataset"], "sr", context["parameters"], MAIN_SEEDS
        )
    else:
        from phase_06_behavior.src.simulation import simulate as simulate_hybrid

        checkpoint = json.loads((ROOT / context["policy_source"]).read_text())
        reference = simulate_hybrid(
            context["dataset"],
            context,
            context["parameters"],
            context["warm_values"],
            checkpoint,
            MAIN_SEEDS,
        )
    np.testing.assert_array_equal(baseline, reference)
    del reference
    initial_hashes = {
        name: hashlib.sha256(context[name].tobytes()).hexdigest()
        for name in ("prior", "warm_values", "warm_bank")
    }
    total_audited, unique_trials = 0, 0
    for name, module in MODULES.items():
        subset = []
        for level in module.LEVELS:
            control = level == (-1 if name == "limited_planning" else 0)
            paths = baseline if control else simulate(context, name, level, MAIN_SEEDS)
            n = audit_paths(paths, context)
            total_audited += n
            if not control or name == "memory_decay":
                unique_trials += n
            subset.append(cohort_table(paths, context, MAIN_SEEDS, name, level))
            hashes.append(
                dict(
                    mechanism=name,
                    level=level,
                    all_paths_sha256=path_digest(paths),
                    trials=n,
                )
            )
            print(
                f"Main {context['model']} {name:17s} {str(level):>4s}: goal rate {(paths[:,:,5:]==33).any(-1).mean():.4%}",
                flush=True,
            )
        frame = pd.concat(subset, ignore_index=True)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(stage / "results/cohorts.csv", index=False)
    summary = summarize_cohorts(frame)
    summary.to_csv(stage / "results/summary.csv", index=False)
    effects = paired_effects(frame).drop(columns=["success_only_excess"])
    effects.to_csv(stage / "results/paired_effects.csv", index=False)
    for name, old in initial_hashes.items():
        if hashlib.sha256(context[name].tobytes()).hexdigest() != old:
            raise AssertionError("Shared state modified")
    base_row = summary[
        (summary.mechanism == "memory_decay")
        & (summary.level == 0)
        & (summary.split == "evaluation")
        & (summary.group == "overall")
    ].iloc[0]
    if context["model"] == "pure_sr":
        archived = pd.read_csv(
            ROOT / "phase_06_behavior/heatmap_comparison/results/metrics.csv"
        )
        reference = archived[archived.model == "sr"]
        np.testing.assert_allclose(
            base_row.success, reference.success.mean(), atol=1e-12
        )
        np.testing.assert_allclose(
            base_row.capped_excess, reference.mean_epl.mean(), atol=1e-12
        )
    else:
        archived = pd.read_csv(PHASE / "hybrid/results/map_information_summary.csv")
        local = archived[
            (archived.variant == "refit_no_layout")
            & (archived.mechanism == "baseline")
            & (archived.split == "evaluation")
            & (archived.group == "overall")
        ].iloc[0]
        for metric in METRICS:
            np.testing.assert_allclose(base_row[metric], local[metric], atol=1e-12)
    return (
        frame,
        summary,
        dict(
            model=context["model"],
            reference_baseline_paths_exact=True,
            policy_source=context["policy_source"],
            policy_sha256=context["policy_sha256"],
            local_only=context["local_only"],
            baseline_trials_compared=int(np.prod(baseline.shape[:-1])),
            trajectories_audited_including_aliases=total_audited,
            unique_main_generated_trials=unique_trials,
            unique_main_evaluation_trials=unique_trials // 2,
            baseline_archived_metrics_match=True,
            shared_states_unchanged=True,
            path_hashes=hashes,
        ),
    )


def protocol(context):
    if context["model"] not in MODELS:
        raise ValueError(context["model"])
    hybrid = context["model"] == "hybrid"
    return dict(
        status="EXPLORATORY",
        model=context["model"],
        fitted_parameters=(
            "Phase06 participant alpha/gamma/beta fixed; local Hybrid coefficients and temperature fixed from map_information_model.json"
            if hybrid
            else "Phase06 participant alpha/gamma/beta fixed; SR softmax uses beta directly, without Hybrid coefficients or temperature"
        ),
        policy_source=context["policy_source"],
        policy_sha256=context["policy_sha256"],
        local_only=context["local_only"],
        train_mazes=[1, 15],
        calibration_mazes=[16, 20],
        evaluation_mazes=[21, 25],
        evaluation_status="reused exploratory mazes, same 18 participants; not new confirmatory holdout",
        constraints_start="maze16; no re-fitting; decay only after first generated trial",
        cap=45,
        goal=33,
        starts="recorded first state of each participant/maze/trial",
        memories=(
            "SR and horizon bank persist across trials/mazes; all reset per participant/seed. "
            + (
                "Hybrid history/route edges reset per maze and visits per trial."
                if hybrid
                else "No Hybrid heading, visit or successful-route features."
            )
        ),
        initialization="released open-maze goal-directed transition prior; analytic SR before any human replay",
        memory_decay="after EVERY generated trial, including failures, v<-(1-delta)v+delta*v0",
        limited_planning="learned finite prediction horizon; k transitions beyond candidate next cell; -1=exact infinity",
        horizon_initial="v_h=sum_{j=0}^h gamma^j P0^j e_goal; all horizons warm on training human history",
        horizon_update="simultaneous TD: v_h(s)+=alpha*(gamma*v_(h-1)(next)-v_h(s)); v0=e_goal",
        horizon_control="exact infinity anchor with original TD update in the same simulator; gamma,beta unchanged",
        lapse="probability mixture (1-epsilon)*p_model+epsilon*Uniform(legal moves); all online learning remains active",
        information=(
            "Local feature builder receives only current legal actions, SR, known position/goal, and experienced history/route memories. Global distances and unobserved neighbor geometry are removed."
            if hybrid
            else "Only learned SR values and current legal moves enter the policy; informative open-maze prior and known goal retained; full-map distances used only for evaluation."
        ),
        constrained_scope="delta and k affect only SR representation; epsilon affects the complete final policy",
        bypass=(
            "Known-goal Manhattan progress, heading, visits and route-edge features remain intact under delta/k; no full-layout features."
            if hybrid
            else "No non-SR policy features; no Hybrid checkpoint required."
        ),
        pilot_seeds=PILOT_SEEDS,
        main_seeds=MAIN_SEEDS,
        recovery_seeds=RECOVERY_SEEDS,
        main_levels={name: module.LEVELS for name, module in MODULES.items()},
        pilot_adaptation="k=6 inserted between8 and4 after validation pilot; redundant32 omitted from main; same pilot seeds; no evaluation-based tuning",
        paired_severity_targets="0.8 and0.4 of pilot baseline success; both matched pairs retained regardless of evaluation transfer",
        random_pairing="same participant/seed stream as Phase06; one uniform per performed move; streams shift after unequal trial lengths",
        uncertainty="95% Student-t Monte Carlo intervals over100 seed cohorts, each pooling fixed18 people; paired differences by seed",
        confidence_scope="conditional on fitted parameters/participants/mazes; does not include human-population or fitting uncertainty",
        success="goal visited before or on transition45; all failures retained",
        capped_excess="observed transitions minus exact shortest distance from supplied start",
        penalized_excess="capped_excess+1 for timeout, capped_excess on success; assigned loss, not imputed eventual length",
        revisit_rate="moves into previously visited cell / all moves, pooled within seed cohort",
        reverse_rate="immediate A-B-A moves / all moves",
        complexity="shortest start-goal route length strata, calibration-only tertile cutpoints",
        complexity_cutpoints=context["complexity_cutpoints"],
        caveats=[
            (
                "Local Hybrid was refitted to healthy choices, not TBI behavior; map removal is a modeling assumption."
                if hybrid
                else "Low Pure SR baseline success creates floor and censoring effects."
            ),
            "Decay toward an informative prior need not impair navigation.",
            "Finite horizons can also flatten choices at fixed beta.",
            "Trial curves mix learning with prescribed starting-cell differences.",
            (
                "Hybrid non-SR features can compensate for SR constraints; no assumed monotonic impairment."
                if hybrid
                else "Restoring the informative prior can improve navigation; delta is not a monotonic impairment scale."
            ),
            "Task, participant SR parameters, seeds and constraints are shared across models; retained policy features differ.",
            "No claim of clinical impairment or human mechanism identification.",
        ],
    )


def update_evaluation_matches(matching, summary):
    """Report transfer of already selected pairs; never select from evaluation."""
    selected = []
    for c in matching["profile_conditions"]:
        row = summary[
            (summary.mechanism == c["mechanism"])
            & (summary.level == c["level"])
            & (summary.split == "evaluation")
            & (summary.group == "overall")
        ].iloc[0]
        selected.append(
            dict(
                **c,
                evaluation_success=float(row.success),
                evaluation_revisit_rate=float(row.revisit_rate),
            )
        )
    matching["evaluation_conditions"] = selected
    for key in ("two_way", "stronger_two_way"):
        pair = matching.get(key)
        if pair and pair["eligible"]:
            rows = [
                next(
                    r
                    for r in selected
                    if r["mechanism"] == c["mechanism"] and r["level"] == c["level"]
                )
                for c in pair["conditions"]
            ]
            pair["evaluation_conditions"] = rows
            pair["evaluation_success_gap"] = abs(
                rows[0]["evaluation_success"] - rows[1]["evaluation_success"]
            )
            pair["evaluation_within_one_percentage_point"] = (
                pair["evaluation_success_gap"] <= 0.01
            )
    return matching


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "pilot", "figures"], default="all")
    parser.add_argument("--model", choices=["both", *MODELS], default="both")
    args = parser.parse_args()
    models = MODELS if args.model == "both" else (args.model,)
    started = time.perf_counter()
    before = source_hashes()
    from phase_07_cognitive_constraints.plot import render

    if args.stage == "figures":
        for model in models:
            directory = PHASE / model
            report = json.loads((directory / "results/validation.json").read_text())
            report["figure_audit"] = render(directory)
            report["rendering_code_hashes"] = {"plot.py": digest(PHASE / "plot.py")}
            save_json(directory / "results/validation.json", report)
        return
    root_validation = PHASE / "validation.json"
    previous_root = (
        json.loads(root_validation.read_text()) if root_validation.exists() else {}
    )
    with (
        threadpool_limits(limits=1),
        tempfile.TemporaryDirectory(prefix="ccm_phase7_") as temporary,
    ):
        stage = Path(temporary)
        os.environ["MPLCONFIGDIR"] = str(stage / "matplotlib")
        reports = {}
        for model in models:
            branch = prepare_context(max_horizon=32, model=model)
            output = stage / model
            (output / "results").mkdir(parents=True)
            _, matching = pilot(branch, output / "results")
            if args.stage == "pilot":
                print(json.dumps(matching, indent=2))
                continue
            frame, summary, checks = main_experiment(branch, output)
            old_path = PHASE / model / "results/validation.json"
            if old_path.exists():
                previous = json.loads(old_path.read_text())
                if "path_hashes" in previous.get("checks", {}):
                    previous_policy = previous["checks"].get("policy_sha256")
                    phase6_policy = before["phase_06_behavior/results/model.json"]
                    migrated = (
                        model == "hybrid"
                        and branch["local_only"]
                        and previous_policy in (None, phase6_policy)
                    )
                    if migrated:
                        checks["primary_model_change"] = (
                            "Original full-map Hybrid replaced by saved local refit"
                        )
                    else:
                        if checks["path_hashes"] != previous["checks"]["path_hashes"]:
                            raise AssertionError(
                                f"{model}: existing main trajectories changed"
                            )
                        checks["previous_phase7_main_paths_preserved"] = True
            if model == "hybrid":
                diagnostic = json.loads(
                    (
                        PHASE / "hybrid/results/map_information_validation.json"
                    ).read_text()
                )
                expected = {
                    row["condition"]: row["all_paths_sha256"]
                    for row in diagnostic["checks"]
                    if row["variant"] == "refit_no_layout"
                }
                from phase_07_cognitive_constraints.explore import SINGLE_ALIASES

                generated = {
                    (row["mechanism"], row["level"]): row["all_paths_sha256"]
                    for row in checks["path_hashes"]
                }
                for name, key in SINGLE_ALIASES.items():
                    if generated[key] != expected[name]:
                        raise AssertionError(
                            f"Local refit diagnostic trajectories changed: {name}"
                        )
                checks["local_refit_diagnostic_single_paths_exact"] = True
            save_json(
                output / "results/matching.json",
                update_evaluation_matches(matching, summary),
            )
            from phase_07_cognitive_constraints.recovery import run_recovery

            recovery = run_recovery(branch, output / "results")
            save_json(output / "results/protocol.json", protocol(branch))
            figures = render(output)
            if source_hashes() != before:
                raise AssertionError("Earlier-phase inputs changed")
            if digest(ROOT / branch["policy_source"]) != branch["policy_sha256"]:
                raise AssertionError(
                    "Selected policy checkpoint changed during experiment"
                )
            report = dict(
                status="PASS",
                scientific_status="EXPLORATORY",
                model=model,
                checks=checks,
                recovery=recovery,
                figure_audit=figures,
                source_hashes=before,
                phase7_code_hashes={
                    str(p.relative_to(PHASE)): digest(p)
                    for p in sorted(PHASE.glob("*.py"))
                },
                packages={
                    p: importlib.metadata.version(p)
                    for p in ("numpy", "scipy", "pandas", "numba", "matplotlib")
                },
            )
            save_json(output / "results/validation.json", report)
            reports[model] = report
        if args.stage == "pilot":
            return
        # A single-model rerun retains the other model's recorded checks unchanged.
        model_checks = {
            name: checks
            for name, checks in previous_root.get("model_checks", {}).items()
            if name in MODELS
        }
        model_checks.update(
            {name: report["checks"] for name, report in reports.items()}
        )
        root_report = dict(
            status="PASS",
            models=[name for name in MODELS if name in model_checks],
            rerun_models=list(models),
            source_hashes=before,
            paired_seeds=list(MAIN_SEEDS),
            model_checks=model_checks,
            elapsed_seconds=time.perf_counter() - started,
        )
        diagnostic = PHASE / "hybrid/results/map_information_validation.json"
        if diagnostic.exists():
            root_report["map_information_diagnostic"] = dict(
                validation=str(diagnostic.relative_to(PHASE)),
                sha256=digest(diagnostic),
                role="Separate full/frozen/refit comparison; primary Hybrid uses its saved local-refit checkpoint",
            )
        save_json(stage / "validation.json", root_report)
        if source_hashes() != before:
            raise AssertionError("Earlier-phase inputs changed")
        # Publish only after all requested branches and figure checks pass.
        for model in models:
            output = stage / model
            for relative in ("results", "figures"):
                target = PHASE / model / relative
                # Preserve the independently reproducible joint study and map diagnostic.
                if target.exists():
                    for pattern in ("exploration_*", "map_information*"):
                        for artifact in target.glob(pattern):
                            if artifact.is_file():
                                shutil.copy2(
                                    artifact, output / relative / artifact.name
                                )
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(output / relative, target)
        shutil.copy2(stage / "validation.json", PHASE / "validation.json")
        print(
            f'Completed Phase7 {", ".join(models)} in {time.perf_counter()-started:.1f}s; results at {PHASE}',
            flush=True,
        )


if __name__ == "__main__":
    main()
