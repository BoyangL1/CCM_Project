"""Audit the retained hybrid using recomputed predictions and independent geometry."""

from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from ccm.data import load_dataset, GOAL
from phase_06_behavior.src.features import build_examples
from phase_06_behavior.src.policy import predict
from phase_06_behavior.src.simulation import (
    behavior_metrics,
    curve_table,
    human_paths,
    trajectory_similarity,
)


def audit(phase=ROOT / "phase_06_behavior"):
    """Check staged or published outputs; never fit or generate replacement paths."""
    results = Path(phase) / "results"
    data = load_dataset()
    assert sorted(path.name for path in results.glob("paths_*.npz")) == ["paths_hybrid.npz"]
    assert sorted(path.name for path in results.glob("model*.json")) == ["model.json"]
    model = json.loads((results / "model.json").read_text())
    parameters = np.asarray(model["parameters"])
    model["coefficients"] = np.asarray(model["coefficients"])
    assert parameters.shape == (18, 3) and model["coefficients"].shape == (16,)
    assert np.isfinite(parameters).all() and np.isfinite(model["coefficients"]).all()
    metrics = json.loads((results / "test_metrics.json").read_text())

    # Construct graph distances from coordinates, independently of allowed_next/BFS.
    states = np.arange(100)
    adjacent = (
        abs(states[:, None] // 10 - states[None, :] // 10)
        + abs(states[:, None] % 10 - states[None, :] % 10)
    ) == 1
    distance = np.zeros((25, 100))
    for m, maze in enumerate(data.mazes):
        walkable = maze.ravel() >= 0
        graph = adjacent & walkable[:, None] & walkable[None, :]
        distance[m] = shortest_path(graph.astype(float), directed=False, indices=GOAL)
    human = human_paths(data, 20, 25)
    with np.load(results / "paths_hybrid.npz") as saved:
        paths = saved["paths"]
        assert paths.shape == (18, 100, 5, 10, 46)
        np.testing.assert_array_equal(saved["seeds"], np.arange(1000, 1100))
    assert np.issubdtype(paths.dtype, np.integer)
    assert np.all((paths >= -1) & (paths < 100))
    lengths = np.sum(paths >= 0, axis=-1)
    np.testing.assert_array_equal(paths >= 0, np.arange(46) < lengths[..., None])
    assert np.all((lengths == 46) | np.any(paths == GOAL, axis=-1))
    for m in range(5):
        block = paths[:, :, m]
        start = np.array(
            [[data.trajectories[p, m + 20, t][0] for t in range(10)] for p in range(18)]
        )
        np.testing.assert_array_equal(block[..., 0], np.broadcast_to(start[:, None], (18, 100, 10)))
        current, nxt = block[..., :-1], block[..., 1:]
        valid = nxt >= 0
        assert np.all(current[valid] != GOAL)
        assert np.all(adjacent[current[valid], nxt[valid]])
        assert np.all(data.mazes[m + 20].ravel()[nxt[valid]] >= 0)
    for name, value in behavior_metrics(paths, human, distance, 20).items():
        np.testing.assert_allclose(value, metrics[name], rtol=1e-12, atol=1e-12)
    exact, overlap = trajectory_similarity(paths, human)
    np.testing.assert_allclose(exact, metrics["trajectory_exact_match"], atol=1e-12)
    np.testing.assert_allclose(overlap, metrics["trajectory_state_jaccard"], atol=1e-12)

    examples = build_examples(data, parameters)
    test = examples["index"][:, 1] >= 20
    index, target, mask = examples["index"][test], examples["y"][test], examples["mask"][test]
    probability = predict(model, examples["x"][test], mask, index[:, 2])
    assert index.shape == (len(target), 6)
    assert probability.shape == mask.shape == (len(target), 4)
    assert mask.dtype == np.bool_ and np.isfinite(probability).all()
    assert np.all((probability >= 0) & (probability <= 1))
    assert np.all(probability[~mask] == 0)
    assert np.all(mask[np.arange(len(target)), target])
    np.testing.assert_allclose(probability.sum(axis=1), 1, atol=1e-12)
    assert metrics["actions"] == len(target)
    chosen = probability[np.arange(len(target)), target]
    np.testing.assert_allclose(
        metrics["accuracy"], np.mean(probability.argmax(axis=1) == target), atol=1e-12
    )
    np.testing.assert_allclose(
        metrics["nll"], -np.log(np.maximum(chosen, 1e-300)).mean(), atol=1e-12
    )
    np.testing.assert_allclose(
        metrics["brier"],
        np.mean(np.sum((probability - np.eye(4)[target]) ** 2, axis=1)),
        atol=1e-12,
    )
    anchors = pd.read_csv(results / "sr_parameters.csv")
    np.testing.assert_array_equal(anchors.participant, np.arange(1, 19))
    np.testing.assert_allclose(anchors[["alpha", "gamma", "beta"]], parameters, atol=1e-12)
    correct = probability.argmax(axis=1) == target
    loss = -np.log(chosen)
    for filename, column, axis, size in [
        ("participant_prediction.csv", "participant", 0, 18),
        ("prediction_by_trial.csv", "trial", 2, 10),
    ]:
        table = pd.read_csv(results / filename)
        np.testing.assert_array_equal(table[column], np.arange(1, size + 1))
        for row in table.itertuples(index=False):
            take = index[:, axis] == getattr(row, column) - 1
            assert row.actions == int(take.sum())
            if column == "participant":
                assert row.correct == int(correct[take].sum())
            np.testing.assert_allclose(
                [row.accuracy, row.nll], [correct[take].mean(), loss[take].mean()], atol=1e-12
            )
    curves = pd.concat(
        [curve_table(human, distance, 20, "human"), curve_table(paths, distance, 20, "hybrid")],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(results / "test_learning_curves.csv"),
        curves,
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )

    selection = model["selection"]
    assert selection["test_used_for_selection"] is False
    selected = selection["selected"]
    assert selected["stage"] == "refined" and selected["eligible"]
    assert selected["validation_nll"] <= selection["validation_nll_ceiling"]
    assert selected["evolution_score"] <= selection["constant_reference"]["evolution_score"] + 1e-12
    assert selection["coarse_count"] >= selection["refined_count"] > 0
    for key in ("early", "late", "tau"):
        np.testing.assert_allclose(model["temperature"][key], selected[key], atol=1e-12)
    recovery = "phase_04_recovery/results/validation.json"
    provenance = model["provenance"]
    assert hashlib.sha256((ROOT / recovery).read_bytes()).hexdigest() == provenance[recovery]
    artifacts = (
        "model.json",
        "paths_hybrid.npz",
        "sr_parameters.csv",
        "test_metrics.json",
        "participant_prediction.csv",
        "prediction_by_trial.csv",
        "test_learning_curves.csv",
    )
    hashes = {name: hashlib.sha256((results / name).read_bytes()).hexdigest() for name in artifacts}
    report = dict(
        status="PASS",
        trajectories_audited=int(np.prod(paths.shape[:-1])),
        models=1,
        human_paths_checked=900,
        actions_checked=len(target),
        independent_geometry=True,
        prediction_metrics_reproduced=True,
        selection_metadata_checked=True,
        upstream_recovery_preserved=True,
        sha256=hashes,
    )
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
