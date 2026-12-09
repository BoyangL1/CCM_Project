"""Generate reproducible examples from unmodified human trajectories.

Run this file for figures only, or run the full Phase 01 data audit. No model
simulation, path smoothing, truncation at the goal, or statistical fitting occurs.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from ccm.data import ROOT, iter_trials, load_dataset

FLOOR, WALL = "#f6f5f1", "#364152"
START, GOAL, END, DESIGN = "#db7621", "#21834c", "#bd2678", "#397bb4"


def trial_table(ds):
    rows = []
    for tr in iter_trials(ds):
        hits = np.flatnonzero(tr.states == ds.goal)
        rows.append(
            dict(
                participant=tr.participant,
                maze=tr.maze,
                trial=tr.trial,
                success=int(tr.success),
                transitions=len(tr.states) - 1,
                start_state=tr.start + 1,
                design_start_state=tr.design_start + 1,
                terminal_state=int(tr.states[-1]) + 1,
                ever_reached_grid_goal=bool(len(hits)),
                continued_after_first_goal=bool(
                    len(hits) and hits[0] < len(tr.states) - 1
                ),
            )
        )
    return pd.DataFrame(rows)


def base_maze(ax, maze, coordinates=False):
    ax.imshow(
        maze < 0, cmap=ListedColormap([FLOOR, WALL]), vmin=0, vmax=1, origin="upper"
    )
    ax.set(xlim=(-0.5, 9.5), ylim=(9.5, -0.5), aspect="equal")
    ax.set_xticks(np.arange(10), labels=np.arange(1, 11))
    ax.set_yticks(np.arange(10), labels=np.arange(1, 11))
    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(
        which="major",
        length=0,
        labelsize=8,
        labelbottom=coordinates,
        labelleft=coordinates,
    )
    for spine in ax.spines.values():
        spine.set_visible(False)
    if coordinates:
        ax.set(xlabel="x (source coordinate)", ylabel="y (source coordinate)")


def draw_trajectory(ax, ds, key, title=None, coordinates=False, limit=None, scale=1.0):
    p, m, t = (int(x) - 1 for x in key)
    full = ds.trajectories[p, m, t]
    states = full if limit is None else full[: limit + 1]
    base_maze(ax, ds.mazes[m], coordinates)
    xy = np.column_stack((states % 10, states // 10))
    if len(states) > 1:
        segments = np.stack((xy[:-1], xy[1:]), axis=1)
        progress = np.arange(len(states) - 1) / max(len(full) - 2, 1)
        collection = LineCollection(
            segments,
            cmap="viridis",
            norm=Normalize(0, 1),
            linewidths=1.9 * scale,
            alpha=0.9,
            zorder=3,
        )
        collection.set_array(progress)
        ax.add_collection(collection)
        # Small direction arrows are illustrative; overlapping segments remain
        # overlapping. Color denotes recorded transition order, never time.
        stride = max(1, int(np.ceil((len(states) - 1) / 16)))
        for i in range(0, len(states) - 1, stride):
            delta = xy[i + 1] - xy[i]
            middle = 0.5 * (xy[i + 1] + xy[i])
            ax.annotate(
                "",
                xy=middle + 0.16 * delta,
                xytext=middle - 0.12 * delta,
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=plt.cm.viridis(progress[i]),
                    lw=0.65,
                    mutation_scale=7 * scale,
                ),
                zorder=4,
            )
    start, endpoint = states[0], states[-1]
    design_start = int(np.flatnonzero(ds.mazes[m].ravel() == t + 1)[0])
    if design_start != start:
        ax.scatter(
            design_start % 10,
            design_start // 10,
            s=90 * scale,
            marker="D",
            facecolors="none",
            edgecolors=DESIGN,
            linewidths=1.7,
            zorder=6,
        )
    ax.scatter(
        start % 10,
        start // 10,
        s=68 * scale,
        marker="o",
        color=START,
        edgecolors="white",
        linewidths=0.9,
        zorder=7,
    )
    ax.scatter(
        ds.goal % 10,
        ds.goal // 10,
        s=145 * scale,
        marker="*",
        color=GOAL,
        edgecolors="white",
        linewidths=0.7,
        zorder=8,
    )
    ax.scatter(
        endpoint % 10,
        endpoint // 10,
        s=104 * scale,
        marker="s",
        facecolors="none",
        edgecolors=END,
        linewidths=1.5,
        zorder=9,
    )
    if title is None:
        label = "Success" if ds.success[p, m, t] else "Failure"
        hit = "yes" if ds.goal in full else "no"
        title = f"P{p+1:02d} · Maze {m+1:02d} · Trial {t+1:02d}\n{label} | {len(full)-1} steps | grid goal: {hit}"
    ax.set_title(title, fontsize=9.2 if not coordinates else 11, pad=7)


def decorate(fig, title, subtitle, *, design=False, prefix=False, footer=None):
    fig.suptitle(title, fontsize=17, y=0.985, fontweight="semibold")
    fig.text(0.5, 0.945, subtitle, ha="center", fontsize=10, color="#475569")
    handles = [
        Line2D(
            [], [], marker="o", ls="", color=START, label="Actual start", markersize=7
        ),
        Line2D(
            [],
            [],
            marker="*",
            ls="",
            color=GOAL,
            label="Fixed grid goal",
            markersize=11,
        ),
        Line2D(
            [],
            [],
            marker="s",
            ls="",
            markerfacecolor="none",
            markeredgecolor=END,
            label="Current endpoint" if prefix else "Recorded endpoint",
            markersize=8,
        ),
    ]
    if design:
        handles.append(
            Line2D(
                [],
                [],
                marker="D",
                ls="",
                markerfacecolor="none",
                markeredgecolor=DESIGN,
                label="Design start (when different)",
                markersize=7,
            )
        )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.066),
        ncol=len(handles),
        frameon=False,
        fontsize=9,
    )
    cax = fig.add_axes([0.38, 0.044, 0.24, 0.011])
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap="viridis"),
        cax=cax,
        orientation="horizontal",
    )
    bar.set_ticks([0, 1], labels=["First transition", "Last transition"])
    bar.ax.tick_params(labelsize=8, length=0)
    fig.text(
        0.5,
        0.008,
        footer
        or "Full recorded paths; color indicates transition order, not elapsed time. Revisited segments can overlap.",
        ha="center",
        fontsize=9,
        color="#475569",
    )


def key_from(row):
    return (int(row.participant), int(row.maze), int(row.trial))


def select_length_examples(table, success):
    if success:
        candidates = table[
            (table.success == 1)
            & (table.terminal_state == 34)
            & ~table.continued_after_first_goal
            & (table.start_state == table.design_start_state)
        ]
        targets = [4, 10, 15, 25, 35, 45]
    else:
        candidates = table[(table.success == 0) & ~table.ever_reached_grid_goal]
        targets = [18, 26, 30, 35, 40, 49]
    selected, people, mazes = [], set(), set()
    for target in targets:
        options = candidates[
            ~candidates.participant.isin(people) & ~candidates.maze.isin(mazes)
        ].copy()
        if options.empty:
            raise ValueError("Cannot select distinct participant/maze examples")
        options["distance"] = abs(options.transitions - target)
        chosen = options.sort_values(["distance", "participant", "maze", "trial"]).iloc[
            0
        ]
        selected.append(key_from(chosen))
        people.add(chosen.participant)
        mazes.add(chosen.maze)
    return selected


def generate_examples(ds=None):
    ds = load_dataset() if ds is None else ds
    table = trial_table(ds).set_index(["participant", "maze", "trial"], drop=False)
    figures = ROOT / "phase_01_data/figures"
    examples = figures / "maze_examples"
    examples.mkdir(parents=True, exist_ok=True)
    manifest = []

    def record(filename, panel, key, selection, limit=None):
        row = table.loc[key]
        manifest.append(
            dict(
                figure=filename,
                panel=panel,
                participant=key[0],
                maze=key[1],
                trial=key[2],
                source_success=int(row.success),
                grid_goal_visited=bool(row.ever_reached_grid_goal),
                start_state=int(row.start_state),
                design_start_state=int(row.design_start_state),
                terminal_state=int(row.terminal_state),
                full_transitions=int(row.transitions),
                displayed_transitions=int(row.transitions) if limit is None else limit,
                selection=selection,
            )
        )

    def grid(
        filename, keys, shape, title, subtitle, selection, *, design=False, footer=None
    ):
        nr, nc = shape
        fig, axes = plt.subplots(
            nr, nc, figsize=(nc * 3.25, max(nr * 3.2 + 1.6, 6.8)), squeeze=False
        )
        fig.subplots_adjust(
            top=0.88, bottom=0.15, left=0.035, right=0.965, hspace=0.38, wspace=0.15
        )
        for i, (ax, key) in enumerate(zip(axes.flat, keys), 1):
            draw_trajectory(ax, ds, key)
            record(filename, i, key, selection)
        for ax in list(axes.flat)[len(keys) :]:
            ax.set_visible(False)
        decorate(fig, title, subtitle, design=design, footer=footer)
        fig.savefig(figures / filename, dpi=180, facecolor="white")
        plt.close(fig)

    # One fixed participant and trial across layouts avoids outcome-based choice.
    atlas_keys = [(15, m, 1) for m in range(1, 26)]
    grid(
        "trajectory_atlas_25_mazes.png",
        atlas_keys,
        (5, 5),
        "Human trajectory examples across all 25 mazes",
        "Participant 15 · trial 1 in every maze · includes successes and failures",
        "Fixed participant 15 and trial 1 across all 25 mazes; no outcome filtering",
    )

    for key in atlas_keys:
        filename = f"maze_examples/maze_{key[1]:02d}_p15_trial_01.png"
        fig, ax = plt.subplots(figsize=(7.4, 8.3))
        fig.subplots_adjust(top=0.80, bottom=0.21, left=0.14, right=0.90)
        draw_trajectory(ax, ds, key, coordinates=True, scale=1.55)
        decorate(
            fig,
            f"Maze {key[1]:02d}: a real human trajectory",
            "Participant 15 · full recorded first trial · source coordinates 1–10",
        )
        fig.savefig(figures / filename, dpi=180, facecolor="white")
        plt.close(fig)
        record(filename, 1, key, "Fixed participant 15 and trial 1 across all 25 mazes")

    # Layout-only atlas: start labels belong to the design, not inferred paths.
    fig, axes = plt.subplots(5, 5, figsize=(16.25, 17.8))
    fig.subplots_adjust(
        top=0.91, bottom=0.055, left=0.03, right=0.97, hspace=0.22, wspace=0.14
    )
    for m, ax in enumerate(axes.flat):
        base_maze(ax, ds.mazes[m])
        for t in range(1, 11):
            s = int(np.flatnonzero(ds.mazes[m].ravel() == t)[0])
            ax.text(
                s % 10,
                s // 10,
                str(t),
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="#9a4d0d",
            )
        ax.scatter(ds.goal % 10, ds.goal // 10, marker="*", s=105, color=GOAL, zorder=5)
        ax.set_title(f"Maze {m+1:02d}", fontsize=11, pad=6)
        manifest.append(
            dict(
                figure="maze_layouts_25.png",
                panel=m + 1,
                maze=m + 1,
                selection="All 25 original maze layouts; numbers are design trial-start labels",
            )
        )
    fig.suptitle(
        "All 25 original maze layouts", fontsize=19, y=0.975, fontweight="semibold"
    )
    fig.text(
        0.5,
        0.947,
        "Orange numbers: design starts for trials 1–10 · Green star: fixed goal · Dark cells: blocked",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.5,
        0.025,
        "Design starts are not always the observed human starts; see source_discrepancy_examples.png.",
        ha="center",
        fontsize=10,
    )
    fig.savefig(figures / "maze_layouts_25.png", dpi=180, facecolor="white")
    plt.close(fig)

    flat_table = table.reset_index(drop=True)
    for success, filename, title in [
        (
            True,
            "successful_trajectory_examples.png",
            "Successful trials: six real trajectory examples",
        ),
        (
            False,
            "failed_trajectory_examples.png",
            "Failed trials: six real trajectory examples",
        ),
    ]:
        keys = select_length_examples(flat_table, success)
        grid(
            filename,
            keys,
            (2, 3),
            title,
            "Illustrative range of recorded path lengths; different participants and mazes",
            "Nearest fixed path-length targets; distinct participants/mazes; ties sorted by IDs. "
            + (
                "Success, endpoint at goal, no post-goal movement, matching start"
                if success
                else "Failure label and no grid-goal visit"
            ),
        )

    for p, m in [(15, 11), (1, 1)]:
        grid(
            f"trials_01_to_10_p{p:02d}_maze_{m:02d}.png",
            [(p, m, t) for t in range(1, 11)],
            (2, 5),
            f"Ten successive trials · participant {p:02d}, maze {m:02d}",
            "Same participant and maze; start location varies between trials",
            f"All ten trials for fixed participant {p}, maze {m}",
            footer="Descriptive examples only: different starts mean raw trajectory lengths alone do not demonstrate learning.",
        )

    grid(
        "participants_01_to_18_maze_11_trial_01.png",
        [(p, 11, 1) for p in range(1, 19)],
        (3, 6),
        "Same maze and trial across all 18 participants",
        "Maze 11 · trial 1 · identical actual start (state 96) and goal (state 34)",
        "All participants at maze 11 trial 1; no outcome filtering",
    )

    anomalies = [(3, 9, 10), (1, 1, 2), (1, 2, 8), (1, 18, 7), (1, 11, 1), (15, 12, 1)]
    names = [
        "Success label; no grid-goal visit",
        "Failure label; grid goal visited",
        "Actual start 41; design start 96",
        "Actual start 92; design start 93",
        "Path continues after first goal",
        "Path continues after first goal",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 9.7))
    fig.subplots_adjust(
        top=0.85, bottom=0.15, left=0.035, right=0.965, hspace=0.36, wspace=0.18
    )
    for i, (ax, key, name) in enumerate(zip(axes.flat, anomalies, names), 1):
        row = table.loc[key]
        title = f'{name}\nP{key[0]:02d} · Maze {key[1]:02d} · Trial {key[2]:02d}\nSource label: {"success" if row.success else "failure"} | {int(row.transitions)} steps'
        draw_trajectory(ax, ds, key, title=title)
        record("source_discrepancy_examples.png", i, key, name)
    decorate(
        fig,
        "Source discrepancies: inspect labels and paths separately",
        "Examples of documented differences; source data and success labels are preserved",
        design=True,
    )
    fig.savefig(figures / "source_discrepancy_examples.png", dpi=180, facecolor="white")
    plt.close(fig)

    key = (10, 14, 2)
    total = int(table.loc[key].transitions)
    limits = [
        max(1, int(np.ceil(total * 0.25))),
        max(1, int(np.ceil(total * 0.5))),
        total,
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.8))
    fig.subplots_adjust(top=0.81, bottom=0.21, left=0.04, right=0.96, wspace=0.18)
    for i, (ax, limit, label) in enumerate(
        zip(axes, limits, ["First quarter", "First half", "Full path"]), 1
    ):
        draw_trajectory(
            ax,
            ds,
            key,
            title=f"{label}\n{limit} of {total} recorded transitions",
            limit=limit,
        )
        record(
            "trajectory_progression_p10_maze14_trial02.png",
            i,
            key,
            "Fixed successful 45-transition trajectory shown as ordered prefixes",
            limit=limit,
        )
    decorate(
        fig,
        "How one recorded trajectory unfolds",
        "Participant 10 · maze 14 · trial 2 · full-trial source label: success",
        prefix=True,
        footer="Panels are prefixes of the same recorded path; the color scale uses the full path, not elapsed time.",
    )
    fig.savefig(
        figures / "trajectory_progression_p10_maze14_trial02.png",
        dpi=180,
        facecolor="white",
    )
    plt.close(fig)

    manifest_frame = pd.DataFrame(manifest)
    for column in [
        "panel",
        "participant",
        "maze",
        "trial",
        "source_success",
        "start_state",
        "design_start_state",
        "terminal_state",
        "full_transitions",
        "displayed_transitions",
    ]:
        manifest_frame[column] = manifest_frame[column].astype("Int64")
    (ROOT / "phase_01_data/results").mkdir(parents=True, exist_ok=True)
    manifest_frame.to_csv(
        ROOT / "phase_01_data/results/example_figure_manifest.csv", index=False
    )
    count = manifest_frame.figure.nunique()
    if count != 34 or not all(
        (figures / f).exists() for f in manifest_frame.figure.unique()
    ):
        raise AssertionError("The expected 34 new example figures were not generated")
    print(
        f"Generated {count} additional example PNGs; source IDs and selection rules in example_figure_manifest.csv."
    )
    return manifest_frame


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    generate_examples()
