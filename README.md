# Predictive Maps Under Constraint

Computational navigation project based on the public human data of **de Cothi et al. (2022)**. It reproduces the original MF, MB and successor-representation (SR) likelihoods, then tests memory decay, finite prediction and random lapses in fitted navigators.

**Start with [Phase 07](phase_07_cognitive_constraints/README.md)** for the paper's constraint experiments. The main agent is the local Hybrid, with pure SR as a comparison. The full-map Phase 06 Hybrid is a separate benchmark.

## Setup and quick checks

Run commands from this directory. Python 3.10–3.12 is supported; this submission was checked with Python 3.12.7. Dependencies are pinned.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_original.py --verify-only
python scripts/package_results.py verify
python scripts/check_submission.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q
```

The supplied raw files and saved outputs support offline checks. `fetch_original.py` without `--verify-only` downloads missing originals, verifies the release checksums, and never replaces changed source bytes. A complete checkout needs no download.

The full simulation sweeps and parameter fits are expensive. They are **not** required to inspect the submitted results. Each phase README separates saved-output checks, figure redraws and full reruns. `scripts/run_all.py --phase NUMBER` runs one historical stage from 1 through 6; Phases 07–08 have their own runners.

## Where to read

| Directory | Purpose and relation to the paper |
|---|---|
| [Phase 01](phase_01_data/README.md) | Human data, maze examples and source discrepancies |
| [Phase 02](phase_02_epl/README.md) | Shortest paths and human excess path length |
| [Phase 03](phase_03_replication/README.md) | Original MF/MB/SR likelihood replication; paper Table 1 |
| [Phase 03.5](phase_03_5_behavior_replication/README.md) | Historical human-conditioned behavior replication; a different simulator |
| [Phase 04](phase_04_recovery/README.md) | Original fixed-temperature parameter recovery; weak recovery retained |
| [Phase 04.5](phase_04_5_inverse_temperature/README.md) | Free-temperature fitting and recovery; separate chronological comparison |
| [Phase 05](phase_05_memory_decay/README.md) | Historical decay study using the Phase 03.5 simulator |
| [Phase 06](phase_06_behavior/README.md) | Full-map Hybrid; fitted anchors and navigation benchmark |
| [Phase 07](phase_07_cognitive_constraints/README.md) | Local Hybrid versus pure SR; constraint signatures and recovery |
| [All-memory forgetting](phase_07_cognitive_constraints/all_memory_forgetting/README.md) | Forget SR predictions plus route and maze-visit histories |
| [Phase 08](phase_08_mechanism_checks/README.md) | Separate route/visit forgetting, individual and joint recovery, and participant-bootstrap uncertainty |

The manuscript and its combined figures are maintained separately in `CCM_paper`. Its clinical comparison uses Seton et al. summaries; this repository contains no clinical participant dataset or fitted TBI model. Phase 07 cohort summaries provide the simulated side of that comparison.

## What the results support

- The original likelihood ordering **SR > MB > MF** reproduces within numerical tolerance. This is not bit-exact equality.
- Under the extended protocol, conditional choice prediction and autonomous navigation give different information. Success is **12.73%** for pure SR, **79.10%** for local Hybrid and **99.43%** for full-map Hybrid. Extra features and information prevent treating this as proof of human strategy mixing.
- At forgetting strength **delta=.5**, local-Hybrid success is **75.84%** with SR-only forgetting and **66.21%** when route and visit histories also decay. Fixed policy weights do not demonstrate adaptive switching.
- At approximately matched success, lapses produce more immediate reversals than all-memory forgetting. Phase 08 compares forgetting-only, lapse-only and joint candidates at fixed strengths; recovery of the severity-matched pair remains untested.
- Phase 07 recovery covers prior reversion, finite horizons and lapses with known baseline parameters. Strong lapse recovery coexists with frequent false positives for unconstrained agents. Phase 08 adds the two identity-forgetting variants; strength estimates are more accurate for all-memory than SR-only forgetting at the tested settings. These experiments do not validate clinical diagnosis.

At all-memory delta=.5, success losses grow across route-length groups, but relative path-cost ratios do **not** increase monotonically. Those are different outcomes and should not be combined into a general claim that impairment always grows with route complexity.

## Data splits and information access

For Phases 06–08, mazes **1–15** fit participant parameters and shared policy coefficients; **16–20** calibrate temperature and select comparison conditions; **21–25** evaluate the fixed settings in the **same 18 participants**. During autonomous evaluation, agents replay only training human paths and then learn from their own actions. Conditional prediction instead scores each human action before updating from the observed transition. Phase 08 keeps the Phase 07 local-Hybrid baseline parameters frozen; its recovery studies estimate only constraint strengths on generated calibration records.

**The evaluation mazes were inspected during earlier development.** These extensions are exploratory, not a fresh confirmatory holdout. Cleaning the repository cannot remove that history. The separate Phase 04.5 beta comparison fits mazes 1–20; full-data fits and success-selected trajectory galleries are supplementary and are not the Phase 06–07 fitting pipeline.

Full-map Hybrid has complete-layout features. Local Hybrid removes five such features but retains coordinates, the known goal, an informative SR prior and causal histories. Shortest paths also support evaluation; this does not give those distances to the local policy. Tests check that future human actions and remote-map features cannot affect its rollouts.

Failures remain in the results. Phase 07 uses a 45-move cap and assigns cost 46 to timeouts; this is a penalty, not an observed completed path. Monte Carlo intervals describe seed variability with participants, parameters and mazes held fixed. Phase 08 separately bootstraps participants for route-memory effects and joint recovery, retaining fixed fitted parameters, mazes and seed histories.

## Files retained for reproducibility

- `ccm/`: shared numerical models; [module guide](ccm/README.md).
- `data/raw/` and `original_code/`: unmodified public release files; [provenance](data/README.md).
- `data/processed/`: normalized human records used for inspection.
- Each phase's `results/`: fitted models, compact summaries, selection records and validation. Larger trajectory archives are retained where audits consume them.
- Each `figures/`: final **PNG files only**. Scripts export PNG by default.
- `tests/`: independent numerical, split-isolation, state-reset and stopping-rule checks.
- `reports/`: submission checks and the scope of the cleanup.

The large Phase 05 trial table is stored once as lossless `csv.gz`; its audit reads this directly. `python scripts/package_results.py restore` restores the exact CSV only when needed. Original hashes remain in saved protocols. `config/source_hash_compatibility.json` records exact reviewed source-cleanup pairs; it cannot authorize changes to datasets, fitted models or arbitrary future source edits.

Source: [Zenodo v1, DOI 10.5281/zenodo.6734981](https://doi.org/10.5281/zenodo.6734981), archive commit `0d1d4b3`. The release contains human and rat files, but this project analyzes humans only. Third-party files retain their provenance; no new license is assigned to them.
