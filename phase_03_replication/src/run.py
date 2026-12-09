"""Reproduce SR, then MB, then MF against every stored v1 likelihood cell."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import json
import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from ccm.data import load_dataset, allowed_next
from ccm.sr import sr_likelihood


def main():
    out = ROOT / "phase_03_replication/results"
    fig = ROOT / "phase_03_replication/figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    d = load_dataset()
    allowed = allowed_next(d.mazes)
    references = loadmat(ROOT / "data/raw/Analyses/Humans/likelihoods_individuals.mat")
    metrics, rows = {}, []
    for name, prefix in [("SR", "SR"), ("MB", "MB"), ("MF", "Q")]:
        if name != "SR":
            if metrics["SR"]["status"] != "PASS":
                raise RuntimeError("SR must pass before other models")
            from ccm.other_models import mb_likelihood, mf_likelihood
        participants, trial_rows = [], []
        max_step_error, max_trial_error, scored_actions = 0.0, 0.0, 0
        for p in range(18):
            params = d.params[name][p]
            if name == "SR":
                result = sr_likelihood(
                    d.trajectories[p], d.mazes, *params, d.train_T, allowed
                )
            elif name == "MB":
                result = mb_likelihood(d.trajectories[p], d.mazes, params[0], allowed)
            else:
                result = mf_likelihood(
                    d.trajectories[p], d.mazes, *params, d.pre_q, allowed
                )
            for m, t in np.ndindex((25, 10)):
                expected = references[prefix + "_llik"][p, m, t].ravel()
                actual = result.step_ll[m, t]
                if expected.shape != actual.shape:
                    raise AssertionError(f"{name}: step count mismatch {(p,m,t)}")
                max_step_error = max(
                    max_step_error, float(np.max(np.abs(actual - expected), initial=0))
                )
                error = result.trial_ll[m, t] - d.stored_ll[name][p, m, t]
                max_trial_error = max(max_trial_error, abs(float(error)))
                scored_actions += len(actual) - 1
                trial_rows.append(
                    dict(
                        participant=p + 1,
                        maze=m + 1,
                        trial=t + 1,
                        original_ll=float(expected.sum()),
                        python_ll=result.trial_ll[m, t],
                        difference=error,
                        scored_actions=len(actual) - 1,
                    )
                )
            original = float(d.stored_ll[name][p].sum())
            participants.append(
                dict(
                    participant=p + 1,
                    alpha=float(params[0]) if len(params) > 1 else np.nan,
                    gamma=float(params[-1]),
                    original_ll=original,
                    python_ll=result.total_ll,
                    difference=result.total_ll - original,
                )
            )
        frame = pd.DataFrame(participants)
        original, reproduced = float(frame.original_ll.sum()), float(
            frame.python_ll.sum()
        )
        passed = (
            abs(reproduced - original) < 1e-3
            and max_step_error < 1e-4
            and max_trial_error < 1e-4
        )
        metrics[name] = dict(
            status="PASS" if passed else "FAIL",
            original_ll=original,
            python_ll=reproduced,
            difference=reproduced - original,
            max_step_error=max_step_error,
            max_trial_error=max_trial_error,
            scored_actions=scored_actions,
        )
        total = dict(
            participant="TOTAL",
            alpha=np.nan,
            gamma=np.nan,
            original_ll=original,
            python_ll=reproduced,
            difference=reproduced - original,
        )
        pd.concat([frame, pd.DataFrame([total])], ignore_index=True).to_csv(
            out / f"{name.lower()}_likelihood.csv", index=False
        )
        pd.DataFrame(trial_rows).to_csv(
            out / f"{name.lower()}_trial_likelihood.csv", index=False
        )
        (out / "validation.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(name, metrics[name], flush=True)
        if not passed:
            raise RuntimeError(f"{name} likelihood failed; stopping subsequent phases")
        rows.append(dict(model=name, original=original, python=reproduced))
    values = pd.DataFrame(rows)
    assert values.python.iloc[0] > values.python.iloc[1] > values.python.iloc[2]
    fig_, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    x = np.arange(3)
    ax.scatter(
        x - 0.08,
        values.original,
        s=85,
        marker="o",
        label="Original stored likelihood",
        color="#455b78",
    )
    ax.scatter(
        x + 0.08,
        values.python,
        s=85,
        marker="x",
        label="Python reproduction",
        color="#168a7a",
    )
    ax.set(
        xticks=x,
        xticklabels=values.model,
        ylabel="Total log likelihood",
        ylim=(-85800, -82600),
        xlim=(-0.5, 2.5),
    )
    for i, row in values.iterrows():
        ax.annotate(
            f"{row.python:,.3f}",
            (i, row.python),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
        )
    ax.legend(loc="lower left")
    ax.set_title("All three models reproduce the v1 likelihoods")
    ax.spines[["top", "right"]].set_visible(False)
    fig_.savefig(fig / "model_replication.png", dpi=180)
    plt.close(fig_)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with threadpool_limits(limits=1):
        main()
