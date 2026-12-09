# Submission review — 9 December 2026

This cleanup changes presentation, documentation and file handling. It does not refit models, rerun simulation sweeps, change parameters, or revise scientific results. The baseline result-generating commit is `1d25503d0be65a8f8ea1c6792a4ba8184d2c0766`.

## What changed

- Rewrote all phase guides and the root README; added short data and shared-code guides. Total README text fell from 22,212 to 8,475 words.
- Expanded dense statements and added useful state/protocol comments. Core checkpoint-hashed numerical files remain byte-identical. Review of executable syntax separated formatting from changes to CLI, documentation, figure export and provenance checks.
- Removed eight duplicate PDFs, two redundant READMEs from figure folders, stale execution/test reports, and the obsolete task prompt. Figure directories now contain only PNGs; exporters preserve this convention.
- Removed the verified 81.6 MB download ZIP and 226.3 MB unpacked Phase 05 CSV. Original files remain extracted; the lossless gzip table remains verified. The Phase 05 audit reads the compressed table directly.
- Kept cohort summaries, pilot selections, recovery results and compressed trajectories where reproduction or auditing needs them. Old failed/partial recovery findings were not deleted.

Working files shrank from approximately **520 MB to 212 MB**, excluding Git history and temporary caches. Git history is retained locally; removing a tracked duplicate does not erase its historical Git object.

## Validation completed

| Check | Result |
|---|---|
| Full test suite | **183 passed** on Python 3.12.7 with pinned scientific dependencies |
| Public source verification | All 77 original release files retain their recorded bytes |
| Scientific artifact preservation | Retained source/result/PNG files checked against the pre-cleanup snapshot; no scientific values or images changed |
| Phase 05 saved-output audit | 2,250,000 paths and CSV rows checked; all 450,000 zero-decay paths equal Phase 03.5 |
| Phase 06 saved-output audit | 90,000 simulated paths, 900 human paths and 13,849 action scores checked |
| Phase 07 summary audit | 810 summary rows checked against 81,000 cohort rows; null aliases agree |
| Paper compatibility | All 19 inspected input dependencies remain; saved route, parameter and clinical-data guards pass |
| Packaging checks | Python syntax, README links, PNG-only folders, source/archive checks and recorded splits pass |

Run `python scripts/check_submission.py` for current structural checks and `python -m pytest -q` for behavioral checks. The structural report is saved separately as [submission_check.json](submission_check.json).

Historical result JSON files retain their original source hashes and may mention the former duplicate PDF exports. They describe the original run. `config/source_hash_compatibility.json` permits only exact reviewed old/current Python hashes; data/checkpoint changes and unlisted later edits remain rejected. The companion paper's route-redraw guard was updated to use the same rule. No paper text, figures or numerical tables changed.

## Leakage and interpretation

The reviewed Phase 06–07 code fits on mazes 1–15 and calibrates on 16–20. Autonomous agents learn only from training human paths before generating mazes 16–25 themselves. Conditional prediction scores an action before updating from it. Tests deliberately change future human paths and remote geometry to check that they cannot affect training, warmup or the restricted local policy.

This supports the absence of the tested implementation leaks. It does **not** establish an untouched holdout: mazes 21–25 were inspected during earlier development, and participants are shared across blocks. The paper and READMEs therefore describe the extensions as exploratory. Full-map Hybrid's extra information is explicit; local Hybrid still has coordinates, a known goal and an informative prior.

Other boundaries are preserved: historical replay-conditioned simulations are separate from autonomous evaluation; full-data-fit and success-selected galleries are descriptive; severity matching uses calibration results; all-memory recovery and clinical mechanism fitting remain unperformed. Increased success loss and nonmonotonic relative path cost are reported as different outcomes.

The current textual working files were scanned for common credential tokens, credential assignments and absolute user-directory paths; no matches remained. Public source data were preserved. This scan excludes Git history and is not a comprehensive security audit. A submitted folder copy should omit `.git/`, virtual environments and caches.
