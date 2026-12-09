"""Print the saved original-behavior decay results without changing any files."""

import argparse
from pathlib import Path
import json

import pandas as pd

PHASE = Path(__file__).resolve().parents[1]


def print_summary(report, summary):
    """Report numerical validation separately from the exploratory study status."""
    if report.get("baseline_protocol") != "original_behavior_sr_td":
        raise ValueError("Expected original-behavior SR results")
    columns = ["delta", "mean_epl", "mean_learning_slope", "success_rate"]
    result = {
        "status": report["status"],
        "numerical_validation": report["numerical_validation"],
        "upstream_recovery_status": report["recovery_status"],
        "rows": report["simulation_rows"],
        "zero_decay_matches_phase35": report["zero_decay_trajectories_compared"],
        "results": summary.sort_values("delta")[columns].to_dict(orient="records"),
    }
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    results = PHASE / "results"
    print_summary(
        json.loads((results / "validation.json").read_text()),
        pd.read_csv(results / "learning_slope_summary.csv"),
    )
