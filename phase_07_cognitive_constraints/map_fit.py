"""Refit Hybrid without layout features, keeping Phase 6 SR anchors fixed.

The retained policy still knows its position and goal, has an informative SR
prior, and remembers its own experience. This is not an uninformed agent.
Functions return in-memory artifacts; the caller owns publication.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from phase_06_behavior.src.features import NAMES, build_examples
from phase_06_behavior.src.policy import fit_linear, predict
from phase_06_behavior.src.run import PROTOCOL, calibrate


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = ROOT / "phase_06_behavior/results/model.json"
REMOVED_INDICES = (1, 9, 10, 11, 14)
RETAINED_INDICES = tuple(i for i in range(len(NAMES)) if i not in REMOVED_INDICES)
INFORMATION = (
    "No full-layout shortest-distance or candidate-neighbor geometry features; "
    "current legal moves, known position and goal (Manhattan progress/goal entry), "
    "informative pretraining SR prior, heading, and causal visit/route memories remain. "
    "Full geometry is available to the environment and evaluator, not policy logits."
)


def _full_checkpoint(context):
    full = json.loads(CHECKPOINT_PATH.read_text())
    anchors = np.asarray(context["parameters"], dtype=float)
    if anchors.shape != (18, 3):
        raise ValueError("Expected the 18 Phase 6 alpha/gamma/beta anchors")
    np.testing.assert_array_equal(anchors, np.asarray(full["parameters"], dtype=float))
    for key, expected in (
        ("train_mazes", [1, 15]),
        ("validation_mazes", [16, 20]),
        ("test_mazes", [21, 25]),
    ):
        if full["protocol"][key] != expected:
            raise ValueError(f"Unexpected Phase 6 split: {key}")
    return full


def _check_local(checkpoint, anchors):
    np.testing.assert_array_equal(np.asarray(checkpoint["parameters"]), anchors)
    coefficients = np.asarray(checkpoint["coefficients"], dtype=float)
    if coefficients.shape != (len(NAMES),) or not np.all(np.isfinite(coefficients)):
        raise ValueError("Expected 16 finite Hybrid coefficients")
    np.testing.assert_array_equal(coefficients[list(REMOVED_INDICES)], np.zeros(5))


def fit_local(context):
    """Return a refitted checkpoint and causal examples, without writing files.

    Only 11 shared coefficients are fitted on human mazes 1--15. Original
    temperature calibration uses mazes 16--20. The zero-padded coefficients
    remove the five layout features from both conditional and rollout logits;
    the original feature builder may compute them, but they contribute zero.
    """
    started = perf_counter()
    full = _full_checkpoint(context)
    anchors = np.asarray(full["parameters"], dtype=float).copy()
    original_protocol = deepcopy(PROTOCOL)
    with threadpool_limits(limits=1):
        examples = build_examples(context["dataset"], anchors)
        built = perf_counter()
        train = examples["index"][:, 1] < 15
        retained, diagnostics = fit_linear(
            examples["x"][train][..., list(RETAINED_INDICES)],
            examples["mask"][train],
            examples["y"][train],
        )
        coefficients = np.zeros(len(NAMES))
        coefficients[list(RETAINED_INDICES)] = retained
        fitted = perf_counter()
        protocol = deepcopy(PROTOCOL)
        protocol.update(
            model="local_hybrid",
            information=INFORMATION,
            sr_parameters="fixed original Phase 6 training-only anchors",
            coefficient_fit="11 retained features; mean action NLL + 0.5e-4 * squared L2 norm",
            removed_indices=list(REMOVED_INDICES),
            retained_indices=list(RETAINED_INDICES),
        )
        checkpoint = dict(
            name="local_hybrid",
            parameters=anchors.tolist(),
            coefficients=coefficients.tolist(),
            temperature=dict(early=0.8, late=0.8, tau=1.0),
            protocol=protocol,
            information=INFORMATION,
            feature_names=list(NAMES),
            removed_indices=list(REMOVED_INDICES),
            removed_features=[NAMES[i] for i in REMOVED_INDICES],
            retained_indices=list(RETAINED_INDICES),
            fit_diagnostics=dict(
                diagnostics,
                train_actions=int(train.sum()),
                fitted_coefficients=len(RETAINED_INDICES),
                ridge=0.0001,
            ),
            source_checkpoint=str(CHECKPOINT_PATH.relative_to(ROOT)),
            source_checkpoint_sha256=hashlib.sha256(
                CHECKPOINT_PATH.read_bytes()
            ).hexdigest(),
        )
        _check_local(checkpoint, anchors)
        calibrate(context["dataset"], checkpoint, examples)
        calibrated = perf_counter()
    _check_local(checkpoint, anchors)
    np.testing.assert_array_equal(context["parameters"], anchors)
    if PROTOCOL != original_protocol:
        raise AssertionError("Phase 6 protocol was modified")
    checkpoint["runtime_seconds"] = dict(
        build_examples=built - started,
        fit_coefficients=fitted - built,
        calibrate_temperature=calibrated - fitted,
        total=perf_counter() - started,
    )
    return checkpoint, examples


def evaluate_choices(context, checkpoint, examples, include_participants=True):
    """Score full, frozen-ablation and refitted policies on identical human pasts.

    Returns JSON-ready summary and optional participant rows. Accuracy uses
    NumPy argmax (first action on ties), matching Phase 6. This conditional
    evaluation observes earlier human actions; autonomous rollouts do not.
    """
    full = _full_checkpoint(context)
    anchors = np.asarray(full["parameters"], dtype=float)
    _check_local(checkpoint, anchors)
    frozen = deepcopy(full)
    frozen["name"] = "frozen_no_layout"
    frozen_coefficients = np.asarray(frozen["coefficients"], dtype=float)
    frozen_coefficients[list(REMOVED_INDICES)] = 0.0
    frozen["coefficients"] = frozen_coefficients.tolist()
    _check_local(frozen, anchors)
    np.testing.assert_array_equal(
        frozen_coefficients[list(RETAINED_INDICES)],
        np.asarray(full["coefficients"])[list(RETAINED_INDICES)],
    )
    if frozen["temperature"] != full["temperature"]:
        raise AssertionError("Frozen ablation changed temperature")
    test = (examples["index"][:, 1] >= 20) & (examples["index"][:, 1] < 25)
    index, y = examples["index"][test], examples["y"][test]
    x, mask = examples["x"][test], examples["mask"][test]
    if not len(y):
        raise ValueError("No evaluation actions")
    rows, participants = [], []
    with threadpool_limits(limits=1):
        for variant, model in (
            ("full", full),
            ("frozen_no_layout", frozen),
            ("refit_no_layout", checkpoint),
        ):
            probabilities = predict(model, x, mask, index[:, 2])
            if not np.all(np.isfinite(probabilities)):
                raise ValueError(f"Nonfinite probabilities: {variant}")
            loss = -np.log(probabilities[np.arange(len(y)), y])
            correct = probabilities.argmax(axis=1) == y
            brier = np.sum((probabilities - np.eye(4)[y]) ** 2, axis=1)
            rows.append(
                dict(
                    variant=variant,
                    actions=len(y),
                    accuracy=float(correct.mean()),
                    nll=float(loss.mean()),
                    brier=float(brier.mean()),
                )
            )
            if include_participants:
                for p in range(18):
                    take = index[:, 0] == p
                    count = int(take.sum())
                    if not count:
                        raise ValueError(f"Participant {p+1} has no evaluation actions")
                    participants.append(
                        dict(
                            variant=variant,
                            participant=p + 1,
                            actions=count,
                            correct=int(correct[take].sum()),
                            nll_sum=float(loss[take].sum()),
                            brier_sum=float(brier[take].sum()),
                            accuracy=float(correct[take].mean()),
                            nll=float(loss[take].mean()),
                            brier=float(brier[take].mean()),
                        )
                    )
    expected = json.loads(
        (ROOT / "phase_06_behavior/results/test_metrics.json").read_text()
    )
    if rows[0]["actions"] != expected["actions"]:
        raise AssertionError("Full-model evaluation action count changed")
    for metric in ("accuracy", "nll", "brier"):
        np.testing.assert_allclose(
            rows[0][metric], expected[metric], rtol=0.0, atol=1e-12
        )
    return dict(
        summary=rows,
        participants=participants,
        protocol=dict(
            mazes=[21, 25],
            participants=list(range(1, 19)),
            history="same observed human past, scored before updating",
            accuracy_ties="first argmax in N,E,S,W order, as in Phase 6",
            brier="mean sum over all four actions of squared probability error",
            removed_indices=list(REMOVED_INDICES),
            interpretation="reused exploratory evaluation; frozen ablation is not refitted",
        ),
        validation=dict(
            full_metrics_reproduce_phase6=True,
            fixed_sr_anchors_identical=True,
            removed_coefficients_exact_zero=True,
            frozen_retained_coefficients_and_temperature_unchanged=True,
        ),
    )
