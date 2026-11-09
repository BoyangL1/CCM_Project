"""Reproduce the release's separate human-conditioned SR behavior protocol."""
from pathlib import Path
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import t as student_t
from scipy.linalg import inv
from threadpoolctl import threadpool_limits
from ccm.data import GOAL, load_dataset, allowed_next
from ccm.astar import distance
from ccm.sr_behavior import prepare_sr_behavior, simulate_prepared_sr_behavior
from phase_03_5_behavior_replication.src.plot_results import make_figures

PHASE = ROOT / 'phase_03_5_behavior_replication'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    half = float(student_t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean-half, mean+half


def check_paths(paths, starts, adjacency, cap):
    """Audit all trajectories, using terminal goal arrival as simulation success."""
    lengths = np.empty(paths.shape, dtype=np.int16)
    success = np.empty(paths.shape, dtype=bool)
    for ix in np.ndindex(paths.shape):
        maze, trial = ix[-2:]
        raw = np.asarray(paths[ix]).ravel()
        if (len(raw) < 1 or not np.all(np.isfinite(raw)) or
                not np.all(raw == np.floor(raw)) or np.any(raw < 0) or np.any(raw >= 100)):
            raise AssertionError(f'Invalid state sequence: {ix}')
        path = raw.astype(np.int64)
        if path[0] != starts[maze, trial]:
            raise AssertionError(f'Wrong design start: {ix}')
        if not np.all(adjacency[maze, path[:-1], path[1:]]):
            raise AssertionError(f'Illegal transition: {ix}')
        n = len(path)-1
        reached = path[-1] == GOAL
        if n > cap or (not reached and n != cap) or np.any(path[:-1] == GOAL):
            raise AssertionError(f'Goal/timeout stopping mismatch: {ix}')
        lengths[ix] = n
        success[ix] = reached
    return lengths, success


def full_matrix_replay_check(ds, prepared_inputs):
    """Independent matrix replay verifies every participant's maze snapshots."""
    maximum_error = 0.
    transitions = 0
    for p, prepared in enumerate(prepared_inputs):
        alpha, gamma = ds.params['SR'][p]
        matrix = inv(np.eye(100)-gamma*ds.train_T)
        for maze in range(25):
            error = float(np.max(np.abs(matrix[:, GOAL]-prepared.maze_values[maze])))
            maximum_error = max(maximum_error, error)
            for trial in range(10):
                eligibility = np.zeros(100)
                trajectory = ds.trajectories[p, maze, trial]
                for state, nxt in zip(trajectory[:-1], trajectory[1:]):
                    eligibility[state] += 1.
                    onehot = np.zeros(100)
                    onehot[state] = 1.
                    residual = onehot + gamma*matrix[nxt] - matrix[state]
                    matrix += np.outer(alpha*eligibility, residual)
                    eligibility *= gamma*.5
                    transitions += 1
    if maximum_error > 1e-12:
        raise AssertionError(f'Full-matrix human replay mismatch: {maximum_error}')
    return {'status': 'PASS', 'human_transitions_checked': transitions,
            'participant_maze_snapshots_checked': 18*25,
            'maximum_goal_column_absolute_error': maximum_error, 'tolerance': 1e-12}


def summarize(label, lengths, success, optimal):
    # Axes are participant, independent replicate, maze, trial.
    epl = lengths-optimal[None, None]
    cohort_success = success.mean(axis=(0, 2))
    cohort_epl = epl.mean(axis=(0, 2))
    rows = []
    for trial in range(10):
        rate, slo, shi = ci(cohort_success[:, trial])
        mean, elo, ehi = ci(cohort_epl[:, trial])
        completed = epl[:, :, :, trial][success[:, :, :, trial]]
        rows.append(dict(protocol=label, trial=trial+1, success_rate=rate,
                         success_ci95_low=slo, success_ci95_high=shi,
                         mean_epl=mean, epl_ci95_low=elo, epl_ci95_high=ehi,
                         completed_mean_epl=float(completed.mean()),
                         mean_optimal_path_length=float(optimal[:, trial].mean()),
                         cap_only_epl=float(45-optimal[:, trial].mean())))
    overall_success = ci(cohort_success.mean(axis=1))
    overall_epl = ci(cohort_epl.mean(axis=1))
    overall = dict(success_rate=overall_success[0], success_mc_ci95=list(overall_success[1:]),
                   mean_observed_epl=overall_epl[0], epl_mc_ci95=list(overall_epl[1:]),
                   completed_mean_epl=float(epl[success].mean()),
                   mean_path_length=float(lengths.mean()), censored_rate=float(1-success.mean()),
                   trial_1_success=rows[0]['success_rate'], trial_10_success=rows[-1]['success_rate'])
    cohorts = pd.DataFrame(dict(protocol=label, replicate=np.repeat(np.arange(100), 10),
                               trial=np.tile(np.arange(1, 11), 100),
                               success_rate=cohort_success.ravel(), mean_epl=cohort_epl.ravel()))
    return pd.DataFrame(rows), overall, cohorts


def write_readme(report):
    archive, current = report['archived_original'], report['python_replication']
    checks = '\n'.join(f"| {k} | {v['absolute_gap']:.6f} | {v['tolerance']:.3f} | {v['status']} |"
                       for k, v in report['agreement_checks'].items())
    text = f'''# Phase 3.5 — Original behavior simulation replication

## Purpose

Separate original **behavior generation** from Phase 3's **likelihood evaluation**. This phase holds the 18 published human alpha/gamma estimates fixed and reproduces the human configuration of `original_code/Modelling/SR/SR_TD.m` at delta=0. Its result is **{report['status']}** against the predeclared engineering agreement criteria. The memory-decay extension is evaluated separately in [Phase 5](../phase_05_memory_decay/README.md).

## Inputs and method

All original input files are unchanged and checked against `data/raw/manifest.json`. The saved reference contains 18 participant blocks of 100 simulations, supported by the original human analysis code; the released simulator defaults to 10 samples and activates rat inputs. This port explicitly selects the human branch and 100 replicates to match the saved human artifact. It generates 450,000 trials: 18 participants × 100 seeds × 25 mazes × 10 trials.

The policy is epsilon-greedy, with epsilon 0.10, 0.09, ..., 0.01 within each maze. Exploration samples legal actions uniformly, including maximizing actions; exploitation samples uniformly among **exactly equal** maxima. The SR update uses accumulating eligibility traces with lambda=0.5. Initialization is the full inverse `(I - gamma*T)^-1`, with fixed reward at zero-based goal33 (MATLAB34). All trials use the original design starts and stop at the goal or after45 transitions.

There are two separate representations. Simulated `M` carries across the ten trials within one maze. After each trial, the complete original human trajectory updates a separate `old_M`, including human transitions after goal arrival. At the next maze, simulated `M` is reset to this human-replayed `old_M`; previous simulated mazes do not carry over. Eligibility traces reset each trial. Preparing deterministic human snapshots in advance is equivalent to this ordering and does not expose current or future maze experience to the simulated agent.

Thus this is a **human-history-conditioned behavioral simulation**, not autonomous learning from an empty map. Trial progression also changes epsilon and start location. This comparison does not by itself isolate the contribution of learning from these factors.

See [source audit](source_audit.md), [declared configuration](../config/behavior_replication_protocol.json) and [exact run protocol/hashes](results/protocol.json). The fixed-reward goal-column optimization is closed under the full matrix update; an independent full-matrix replay checks all450 participant/maze snapshots and all{report['full_matrix_replay']['human_transitions_checked']:,} human transitions, including post-goal transitions.

## Results

| Measure | Original saved simulation | Python replication |
|---|---:|---:|
| Overall success | {archive['success_rate']:.4%} | {current['success_rate']:.4%} |
| Trial1 success | {archive['trial_1_success']:.4%} | {current['trial_1_success']:.4%} |
| Trial10 success | {archive['trial_10_success']:.4%} | {current['trial_10_success']:.4%} |
| Observed EPL, all trials | {archive['mean_observed_epl']:.5f} | {current['mean_observed_epl']:.5f} |
| EPL, successful trials only | {archive['completed_mean_epl']:.5f} | {current['completed_mean_epl']:.5f} |

- [Success vs trial](figures/success_by_trial.png), [PDF](figures/success_by_trial.pdf).
- [EPL vs trial](figures/epl_by_trial.png), [PDF](figures/epl_by_trial.pdf).
- [Success by participant](figures/participant_success.png), [PDF](figures/participant_success.pdf).
- [Trial comparison](results/learning_curves.csv), [participant comparison](results/participant_comparison.csv), [maze comparison](results/maze_comparison.csv).
- [All simulated trial measurements](results/simulation_trials.csv), [replayable padded trajectories](results/simulated_trajectories.npz), [validation](results/validation.json).

EPL is observed transition count minus shortest-route transition count from the design start. Failed trials are censored at45 steps: their arithmetic EPL is not a completed route's extra cost. Success-only EPL is descriptive and conditions on a changing subset. The cap-only reference is arithmetic, not an additional simulated agent. Error bands are95% t Monte Carlo intervals over100 independent full cohorts, conditional on the fixed18 participants and maze design; they are not population confidence intervals. Archived RNG seeds are unavailable, so matching replicate indices across archives and Python does not imply paired random streams.

## Validation

| Predeclared metric | Absolute gap | Tolerance | Result |
|---|---:|---:|---|
{checks}

These are pragmatic distribution-agreement tolerances chosen before the Python run, not formal statistical equivalence tests. The archive and Python use different random streams. Numerical inverse differences near machine precision can change exact greedy tie sets; MATLAB was not executed and exact saved trajectory reproduction is not claimed. Agreement is assessed at overall, trial and participant levels; detailed maze comparisons are also saved. Full-matrix replay maximum error: {report['full_matrix_replay']['maximum_goal_column_absolute_error']:.3g}.

Residual differences remain: the Python mean observed EPL differs by {report['agreement_checks']['mean_observed_epl_absolute_gap_edges']['absolute_gap']:.5f} transitions. The overall success intervals overlap: **{report['monte_carlo_interval_overlap']['overall_success']}**; the mean EPL intervals overlap: **{report['monte_carlo_interval_overlap']['mean_observed_epl']}**. Passing the engineering tolerances does not establish identical distributions or explain these residuals as ordinary Monte Carlo noise. Initialization/tie sensitivity and unknown archival runtime settings are possible contributors, not established causes.

All450,000 archived paths and450,000 Python paths are checked for valid states, legal transitions, design starts, goal stopping and the45-step cap. Archive goal-derived success matches the saved `SR_succ` labels. Original-source hashes, fixed parameters, deterministic seeds and kernel hashes are recorded. Independent kernel tests in `tests/test_sr_behavior.py` also check full-matrix simulated paths, exact ties, eligibility ordering, no future-human leakage and seed replay.

## Reproduce and next step

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ccm-matplotlib python scripts/run_all.py --phase 3.5
```

Likelihood replication, behavior replication and parameter recovery remain separate validations. Phase 4's existing softmax-generator recovery status is **{report['phase_04_recovery_status']}**; it is not changed or reinterpreted by this result. [Phase 5](../phase_05_memory_decay/README.md) extends this original behavior protocol with post-trial decay toward the pretrained representation, applied to both simulated `M` and human-replayed `old_M`. Its delta=0 simulations must reproduce this phase's seeded trajectories exactly. Phase 5 records its own extension rules, validation status and decay results; those results are not part of this baseline replication.
'''
    (PHASE/'README.md').write_text(text)


def main():
    started = time.perf_counter()
    likelihood = json.loads((ROOT/'phase_03_replication/results/validation.json').read_text())
    if any(likelihood.get(k, {}).get('status') != 'PASS' for k in ('SR', 'MB', 'MF')):
        raise RuntimeError('All likelihood replications must pass before Phase3.5')
    config = json.loads((ROOT/'config/behavior_replication_protocol.json').read_text())
    if (config['baseline_protocol'] != 'original_behavior_sr_td' or
            config['replicates_per_participant'] != 100 or config['max_steps'] != 45 or
            config['epsilon_initial'] != .11 or config['epsilon_decrement_before_each_trial'] != .01 or
            config['trace_lambda'] != .5):
        raise ValueError('Configuration differs from the source protocol implemented here')
    for folder in ('results', 'figures'):
        (PHASE/folder).mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT/'data/raw/manifest.json').read_text())
    hashes = {}
    for item in manifest['files']:
        name = item['path']
        digest = hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if digest != item['sha256']:
            raise AssertionError(f'Original file changed: {name}')
        hashes[name] = digest
    protocol = {**config, 'original_file_sha256': hashes,
                'implementation_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                    for p in ('ccm/sr_behavior.py', 'phase_03_5_behavior_replication/src/run.py',
                              'phase_03_5_behavior_replication/src/plot_results.py')},
                'config_sha256': hashlib.sha256((ROOT/'config/behavior_replication_protocol.json').read_bytes()).hexdigest()}
    write_json(PHASE/'results/protocol.json', protocol)
    ds = load_dataset()
    allowed = allowed_next(ds.mazes)
    starts = np.array([[np.flatnonzero(maze.ravel() == t+1)[0] for t in range(10)] for maze in ds.mazes])
    optimal = np.array([[distance(maze, int(starts[m, t])) for t in range(10)] for m, maze in enumerate(ds.mazes)], dtype=np.int16)
    adjacency = np.zeros((25, 100, 100), dtype=bool)
    for maze, state, action in np.ndindex(allowed.shape):
        nxt = allowed[maze, state, action]
        if nxt >= 0:
            adjacency[maze, state, nxt] = True
    reference = loadmat(ROOT/'data/raw/Modelling/SR/human_SR.mat')
    if reference['SR'].shape != (1800, 25, 10):
        raise AssertionError('Unexpected original human simulation shape')
    for ix in np.ndindex(reference['SR'].shape):
        reference['SR'][ix] = np.asarray(reference['SR'][ix]).ravel()-1
    original_lengths, original_success = check_paths(reference['SR'], starts, adjacency, 45)
    if not np.array_equal(original_success, reference['SR_succ']):
        raise AssertionError('Saved SR_succ disagrees with reference goal arrival')
    original_lengths = original_lengths.reshape(18, 100, 25, 10)
    original_success = original_success.reshape(18, 100, 25, 10)
    del reference
    print('Original archive audited:450,000 valid paths; preparing human replay.', flush=True)
    prepared = [prepare_sr_behavior(ds.mazes, ds.trajectories[p], *params, ds.train_T, allowed=allowed)
                for p, params in enumerate(ds.params['SR'])]
    numerical = full_matrix_replay_check(ds, prepared)
    padded = np.full((18, 100, 25, 10, 46), -1, dtype=np.int16)
    lengths = np.empty((18, 100, 25, 10), dtype=np.int16)
    success = np.empty(lengths.shape, dtype=bool)
    for p in range(18):
        for replicate in range(100):
            paths = simulate_prepared_sr_behavior(prepared[p], (p+1)*100000+replicate)
            lengths[p, replicate], success[p, replicate] = check_paths(paths, starts, adjacency, 45)
            for ix in np.ndindex(paths.shape):
                padded[(p, replicate)+ix][:len(paths[ix])] = paths[ix]
        print(f'Participant{p+1:02d}/18 complete.', flush=True)
    np.savez_compressed(PHASE/'results/simulated_trajectories.npz', states=padded,
                        node_counts=lengths+1, participant=np.arange(1, 19), replicate=np.arange(100),
                        rng_seed=np.arange(1, 19)[:, None]*100000+np.arange(100)[None],
                        alpha=ds.params['SR'][:, 0], gamma=ds.params['SR'][:, 1],
                        state_index_base=np.int8(0), padding=np.int8(-1))
    p, r, m, t = np.indices(lengths.shape)
    opt = np.broadcast_to(optimal, lengths.shape)
    frame = pd.DataFrame(dict(participant=(p+1).ravel(), replicate=r.ravel(), rng_seed=((p+1)*100000+r).ravel(),
                              maze=(m+1).ravel(), trial=(t+1).ravel(), alpha=ds.params['SR'][p, 0].ravel(),
                              gamma=ds.params['SR'][p, 1].ravel(), path_length=lengths.ravel(),
                              optimal_path_length=opt.ravel(), EPL=(lengths-opt).ravel(),
                              success=success.ravel(), route_censored=(~success).ravel()))
    frame.to_csv(PHASE/'results/simulation_trials.csv', index=False)
    old_curves, old_summary, old_cohorts = summarize('archived_original', original_lengths, original_success, optimal)
    curves, summary, cohorts = summarize('python_replication', lengths, success, optimal)
    pd.concat([old_curves, curves], ignore_index=True).to_csv(PHASE/'results/learning_curves.csv', index=False)
    pd.concat([old_cohorts, cohorts], ignore_index=True).to_csv(PHASE/'results/seed_cohort_learning_curves.csv', index=False)
    people = pd.DataFrame(dict(participant=np.arange(1, 19),
                               archived_success_rate=original_success.mean(axis=(1, 2, 3)),
                               python_success_rate=success.mean(axis=(1, 2, 3)),
                               archived_mean_epl=(original_lengths-optimal).mean(axis=(1, 2, 3)),
                               python_mean_epl=(lengths-optimal).mean(axis=(1, 2, 3))))
    people.to_csv(PHASE/'results/participant_comparison.csv', index=False)
    pd.DataFrame(dict(maze=np.arange(1, 26), archived_success_rate=original_success.mean(axis=(0, 1, 3)),
                      python_success_rate=success.mean(axis=(0, 1, 3)),
                      archived_mean_epl=(original_lengths-optimal).mean(axis=(0, 1, 3)),
                      python_mean_epl=(lengths-optimal).mean(axis=(0, 1, 3)))).to_csv(PHASE/'results/maze_comparison.csv', index=False)
    gaps = dict(overall_success_absolute_gap=abs(summary['success_rate']-old_summary['success_rate']),
                maximum_trial_success_absolute_gap=float(np.max(np.abs(curves.success_rate-old_curves.success_rate))),
                mean_observed_epl_absolute_gap_edges=abs(summary['mean_observed_epl']-old_summary['mean_observed_epl']),
                maximum_participant_success_absolute_gap=float(np.max(np.abs(people.python_success_rate-people.archived_success_rate))))
    checks = {k: dict(absolute_gap=v, tolerance=config['comparison_thresholds'][k],
                      status='PASS' if v <= config['comparison_thresholds'][k] else 'FAIL') for k, v in gaps.items()}
    passed = all(v['status'] == 'PASS' for v in checks.values())
    overlaps = {name: bool(max(old_summary[key][0], summary[key][0]) <=
                           min(old_summary[key][1], summary[key][1]))
                for name, key in [('overall_success', 'success_mc_ci95'),
                                  ('mean_observed_epl', 'epl_mc_ci95')]}
    report = dict(status='PASS' if passed else 'FAIL', baseline_protocol=config['baseline_protocol'],
                  validation_scope='Source-protocol numerical checks and stochastic aggregate agreement; not MATLAB bitwise trajectory replication',
                  participants=18, replicates_per_participant=100, simulated_trials=int(lengths.size),
                  original_files_verified=len(hashes), original_paths_audited=int(original_lengths.size),
                  simulated_paths_audited=int(lengths.size), all_paths_legal=True,
                  archived_success_labels_match_goal_arrival=True, fixed_published_parameters=True,
                  full_matrix_replay=numerical, archived_original=old_summary, python_replication=summary,
                  agreement_checks=checks, monte_carlo_interval_overlap=overlaps,
                  elapsed_seconds=time.perf_counter()-started,
                  phase_04_recovery_status=(json.loads((ROOT/'phase_04_recovery/results/validation.json').read_text()).get('status')
                                            if (ROOT/'phase_04_recovery/results/validation.json').exists() else 'MISSING'),
                  new_memory_decay_simulation_executed=False)
    write_json(PHASE/'results/validation.json', report)
    make_figures(PHASE)
    write_readme(report)
    print(json.dumps({'status': report['status'], 'archived_original': old_summary,
                      'python_replication': summary, 'agreement_checks': checks}, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
