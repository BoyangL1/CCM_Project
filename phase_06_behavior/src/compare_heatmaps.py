"""Per-participant human/Hybrid/SR/MB/MF occupancy on mazes 21–25.

This diagnostic leaves the retained hybrid checkpoint and its trajectories intact.
Baseline policies extend the replicated likelihood models with fitted temperature.
"""

from pathlib import Path
import argparse
import hashlib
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
from ccm.data import GOAL, load_dataset
from ccm.navigation_baselines import fit_baselines, simulate_baseline
from phase_06_behavior.src.features import distances
from ccm.data import allowed_next
from phase_06_behavior.src.simulation import human_paths, path_statistics
from phase_06_behavior.src.plot_heatmaps import make_figures

PHASE = ROOT / "phase_06_behavior"
DESTINATION = PHASE / "heatmap_comparison"
MODELS = ["human", "hybrid", "sr", "mb", "mf"]
SEEDS = np.arange(1000, 1100)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def occupancy(paths):
    """Counts (participant,maze,state), including starts, repeats and goal samples."""
    counts = np.zeros((paths.shape[0], paths.shape[2], 100), dtype=np.int64)
    for p in range(paths.shape[0]):
        for m in range(paths.shape[2]):
            cells = paths[p, :, m].ravel()
            counts[p, m] = np.bincount(cells[cells >= 0], minlength=100)
    return counts


def check_paths(paths, dataset):
    """Independent coordinate-based legality, starts, padding and stop checks."""
    assert paths.shape[0] == 18 and paths.shape[2:] == (5, 10, 46)
    assert np.all((paths >= -1) & (paths < 100))
    lengths = (paths >= 0).sum(axis=-1)
    np.testing.assert_array_equal(paths >= 0, np.arange(46) < lengths[..., None])
    for m in range(5):
        block = paths[:, :, m]
        starts = np.array(
            [[dataset.trajectories[p, m + 20, t][0] for t in range(10)] for p in range(18)]
        )
        np.testing.assert_array_equal(
            block[..., 0], np.broadcast_to(starts[:, None], block[..., 0].shape)
        )
        current, nxt = block[..., :-1], block[..., 1:]
        valid = nxt >= 0
        assert np.all(current[valid] != GOAL)
        assert np.all(
            abs(current[valid] // 10 - nxt[valid] // 10)
            + abs(current[valid] % 10 - nxt[valid] % 10)
            == 1
        )
        assert np.all(dataset.mazes[m + 20].ravel()[nxt[valid]] >= 0)
    return lengths


def summarize(paths_by_model, dataset, output):
    """Validate paths and save occupancy and metrics, retaining failed trials."""
    distance = distances(allowed_next(dataset.mazes))
    counts = np.stack([occupancy(paths_by_model[name]) for name in MODELS], axis=1)
    probabilities = counts / counts.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1, atol=1e-14)
    rows = []
    for i, name in enumerate(MODELS):
        paths = paths_by_model[name]
        lengths = check_paths(paths, dataset)
        if name != "human":
            assert np.all((lengths == 46) | np.any(paths == GOAL, axis=-1))
        steps, success, epl = path_statistics(paths, distance, 20)
        for p in range(18):
            for m in range(5):
                assert np.all(counts[p, i, m][dataset.mazes[m + 20].ravel() < 0] == 0)
                assert counts[p, i, m].sum() == lengths[p, :, m].sum()
                rows.append(
                    dict(
                        participant=p + 1,
                        maze=m + 21,
                        model=name,
                        occupancy_tv=float(
                            0.5 * np.abs(probabilities[p, i, m] - probabilities[p, 0, m]).sum()
                        ),
                        success=float(success[p, :, m].mean()),
                        mean_epl=float(epl[p, :, m].mean()),
                        mean_steps=float(steps[p, :, m].mean()),
                        trajectories=int(paths.shape[1] * 10),
                    )
                )
    np.savez_compressed(
        output / "occupancy.npz",
        counts=counts,
        probabilities=probabilities,
        participants=np.arange(1, 19),
        mazes=np.arange(21, 26),
        models=np.array(MODELS),
    )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    return metrics


def write_readme(folder, metrics):
    """Describe the supplementary gallery and its matched simulation protocol."""
    summary = metrics.groupby("model", sort=False).agg(
        occupancy_tv=("occupancy_tv", "mean"),
        success=("success", "mean"),
        mean_epl=("mean_epl", "mean"),
        mean_steps=("mean_steps", "mean"),
    )
    table = "\n".join(
        f"| {name} | {row.occupancy_tv:.3f} | {row.success:.2%} | {row.mean_epl:.3f} |"
        for name, row in summary.iterrows()
    )
    (folder / "README.md").write_text(
        f"""# Supplementary occupancy comparison

The 18 participant PNGs compare **Human | Full-map Hybrid | Pure SR | MB | MF** on mazes 21–25. Each row pools ten trials from one maze. This diagnostic assesses visited locations, not next-action prediction or identification of a cognitive mechanism.

## Reading the figures

Heat is the fraction of state visits, including starts, repeated visits, and the first goal arrival. Each panel sums to one; longer paths contribute more visits. Human panels contain ten paths; model panels pool 100 seeds × ten paths. Scales are shared across models and participants within each maze, with a separate scale per maze. Walls are masked and the star marks the goal.

Total variation (TV) is half the summed absolute difference from the corresponding human visitation distribution. Zero indicates identical empirical occupancy. Values below average the 90 participant/maze pairs equally; all failures remain included.

| Model | Mean TV | Goal reaching | Mean capped EPL |
|---|---:|---:|---:|
{table}

EPL is observed moves minus shortest distance. Timeout lengths are capped and do not measure eventual completed-route inefficiency. Ten observed human paths per maze also limit the precision of the human reference.

## Protocol and scope

SR uses the saved Phase 06 participant estimates. MB and MF fit human mazes 1–15 only, adding fitted inverse temperature to the released likelihood policies. All baselines warm memory on these training paths, then act autonomously through mazes 16–25; mazes 21–25 are evaluated. Paths stop at the goal or 45 moves, with seeds 1000–1099 and recorded starts. Human evaluation paths are not replayed. Hybrid uses its saved Phase 06 trajectories.

Information differs: full-map Hybrid receives complete geometry; MB learns wall beliefs from the current cell and its neighbors; SR/MF retain the source initial priors. These fitted-softmax baselines also differ from the original epsilon-greedy behavioral simulator. Earlier inspection of evaluation mazes makes the comparison exploratory. Occupancy similarity alone does not establish a human strategy.

## Reproduce and files

Run from the project root:

```bash
# Redraw saved occupancy; no fitting or simulation.
python phase_06_behavior/src/compare_heatmaps.py --figures-only
# Expensive: fit MB/MF, simulate baselines, audit, and plot.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/compare_heatmaps.py
```

`results/` contains `occupancy.npz` (counts and probabilities), `metrics.csv` (all comparisons), `baseline_parameters.csv` (training fits), and `validation.json` (protocol, checks, and provenance). Baseline paths are checked in memory, then discarded; no duplicate trajectory archive is retained.

`figures/participant_01_heatmaps.png` through `participant_18_heatmaps.png` show each participant. [occupancy_similarity_summary.png](figures/occupancy_similarity_summary.png) summarizes participant/model TV. All figures are PNG.
"""
    )


def render_outputs(folder, data):
    """Redraw PNGs from compact results and record rendering provenance."""
    figures = make_figures(folder, data)
    assert len(figures) == 19 and all(p.suffix == ".png" for p in (folder / "figures").iterdir())
    write_readme(folder, pd.read_csv(folder / "results/metrics.csv"))
    return dict(
        figure_sha256={p.name: digest(p) for p in figures},
        rendering_provenance={
            str(p.relative_to(ROOT)): digest(p)
            for p in [Path(__file__).resolve(), PHASE / "src/plot_heatmaps.py"]
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="redraw saved occupancy without refitting or simulating",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        data = load_dataset()
        if args.figures_only:
            validation_path = DESTINATION / "results/validation.json"
            validation = json.loads(validation_path.read_text())
            validation.update(render_outputs(DESTINATION, data))
            save_json(validation_path, validation)
            return
        started = time.perf_counter()
        audit = json.loads((PHASE / "results/validation.json").read_text())["audit"]
        assert audit["status"] == "PASS"
        for name in ["model.json", "paths_hybrid.npz"]:
            assert (
                digest(PHASE / "results" / name) == audit["sha256"][name]
            ), f"Changed hybrid artifact: {name}"
        model = json.loads((PHASE / "results/model.json").read_text())
        with np.load(PHASE / "results/paths_hybrid.npz") as saved:
            hybrid = saved["paths"]
            np.testing.assert_array_equal(saved["seeds"], SEEDS)
        human = human_paths(data, 20, 25)
        with tempfile.TemporaryDirectory(prefix="ccm_heatmaps_") as temporary:
            stage = Path(temporary)
            out = stage / "results"
            out.mkdir()
            parameters = fit_baselines(data)
            sr = pd.read_csv(PHASE / "results/sr_parameters.csv").sort_values("participant")
            np.testing.assert_allclose(
                sr[["alpha", "gamma", "beta"]], model["parameters"], atol=1e-12
            )
            sr = sr.rename(columns={"nll": "train_nll"})
            sr.insert(0, "model", "sr")
            parameters = pd.concat([sr, parameters], ignore_index=True)
            parameters.to_csv(out / "baseline_parameters.csv", index=False)
            paths_by_model = {"human": human, "hybrid": hybrid}
            for name in MODELS[2:]:
                values = parameters[parameters.model == name].sort_values("participant")
                np.testing.assert_array_equal(values.participant, np.arange(1, 19))
                paths = simulate_baseline(
                    data, name, values[["alpha", "gamma", "beta"]].to_numpy(), SEEDS
                )
                assert paths.shape == (18, 100, 10, 10, 46)
                paths_by_model[name] = paths[:, :, 5:]
                print(f"Simulated {name}: 90,000 evaluated paths", flush=True)
            summarize(paths_by_model, data, out)
            source_paths = [PHASE / "results" / name for name in ["model.json", "paths_hybrid.npz"]]
            source_paths += [
                ROOT / "ccm/navigation_baselines.py",
                Path(__file__).resolve(),
                PHASE / "src/plot_heatmaps.py",
                ROOT / "data/raw/manifest.json",
            ]
            protocol = dict(
                models=MODELS,
                participants=list(range(1, 19)),
                training_mazes=[1, 15],
                simulated_mazes=[16, 25],
                evaluated_mazes=[21, 25],
                seeds=SEEDS.tolist(),
                max_steps=45,
                occupancy="state-visit fraction including starts,revisits,first goal; pooled trials/seeds",
                color_scale="linear shared across all participants/models for each maze separately",
                baselines="likelihood-policy forms with fitted beta; known goal and source initial priors",
                provenance={str(p.relative_to(ROOT)): digest(p) for p in source_paths},
            )
            rendering = render_outputs(stage, data)
            save_json(
                out / "validation.json",
                dict(
                    status="PASS",
                    baseline_paths_checked=270000,
                    hybrid_paths_checked=90000,
                    human_paths_checked=900,
                    occupancy_panels=450,
                    normalized=True,
                    coordinate_legality_checked=True,
                    hybrid_artifacts_unchanged=True,
                    baseline_fits_converged=bool(parameters.converged.all()),
                    elapsed_seconds=time.perf_counter() - started,
                    protocol=protocol,
                    **rendering,
                    artifact_sha256={p.name: digest(p) for p in out.iterdir() if p.is_file()},
                ),
            )
            for name in ["model.json", "paths_hybrid.npz"]:
                assert digest(PHASE / "results" / name) == audit["sha256"][name]
            if DESTINATION.exists():
                shutil.rmtree(DESTINATION)
            shutil.copytree(stage, DESTINATION)
            print(f"Created 18 participant comparisons: {DESTINATION}", flush=True)


if __name__ == "__main__":
    main()
