"""Per-participant human/hybrid/SR/MB/MF occupancy comparison on mazes21–25.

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
os.environ.setdefault('MPLCONFIGDIR','/tmp/ccm-matplotlib')
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ccm.data import GOAL, load_dataset
from ccm.navigation_baselines import fit_baselines, simulate_baseline
from phase_06_behavior.src.features import distances
from ccm.data import allowed_next
from phase_06_behavior.src.simulation import human_paths, path_statistics
from phase_06_behavior.src.plot_heatmaps import make_figures

PHASE = ROOT/'phase_06_behavior'
DESTINATION = PHASE/'heatmap_comparison'
MODELS = ['human','hybrid','sr','mb','mf']
SEEDS = np.arange(1000,1100)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def occupancy(paths):
    """Counts (participant,maze,state), including starts, repeats and goal samples."""
    counts = np.zeros((paths.shape[0],paths.shape[2],100),dtype=np.int64)
    for p in range(paths.shape[0]):
        for m in range(paths.shape[2]):
            cells=paths[p,:,m].ravel()
            counts[p,m]=np.bincount(cells[cells>=0],minlength=100)
    return counts


def check_paths(paths,dataset):
    """Independent coordinate-based legality, starts, padding and stop checks."""
    assert paths.shape[0]==18 and paths.shape[2:]==(5,10,46)
    assert np.all((paths>=-1)&(paths<100))
    lengths=(paths>=0).sum(axis=-1)
    np.testing.assert_array_equal(paths>=0,np.arange(46)<lengths[...,None])
    for m in range(5):
        block=paths[:,:,m]
        starts=np.array([[dataset.trajectories[p,m+20,t][0] for t in range(10)] for p in range(18)])
        np.testing.assert_array_equal(block[...,0],np.broadcast_to(starts[:,None],block[...,0].shape))
        current,nxt=block[...,:-1],block[...,1:]
        valid=nxt>=0
        assert np.all(current[valid]!=GOAL)
        assert np.all(abs(current[valid]//10-nxt[valid]//10)+abs(current[valid]%10-nxt[valid]%10)==1)
        assert np.all(dataset.mazes[m+20].ravel()[nxt[valid]]>=0)
    return lengths


def summarize(paths_by_model,dataset,output):
    distance=distances(allowed_next(dataset.mazes))
    counts=np.stack([occupancy(paths_by_model[name]) for name in MODELS],axis=1)
    probabilities=counts/counts.sum(axis=-1,keepdims=True)
    np.testing.assert_allclose(probabilities.sum(axis=-1),1,atol=1e-14)
    rows=[]
    for i,name in enumerate(MODELS):
        paths=paths_by_model[name]
        lengths=check_paths(paths,dataset)
        if name!='human':
            assert np.all((lengths==46)|np.any(paths==GOAL,axis=-1))
        steps,success,epl=path_statistics(paths,distance,20)
        for p in range(18):
            for m in range(5):
                assert np.all(counts[p,i,m][dataset.mazes[m+20].ravel()<0]==0)
                assert counts[p,i,m].sum()==lengths[p,:,m].sum()
                rows.append(dict(participant=p+1,maze=m+21,model=name,
                    occupancy_tv=float(.5*np.abs(probabilities[p,i,m]-probabilities[p,0,m]).sum()),
                    success=float(success[p,:,m].mean()),mean_epl=float(epl[p,:,m].mean()),
                    mean_steps=float(steps[p,:,m].mean()),trajectories=int(paths.shape[1]*10)))
    np.savez_compressed(output/'occupancy.npz',counts=counts,probabilities=probabilities,
                       participants=np.arange(1,19),mazes=np.arange(21,26),models=np.array(MODELS))
    metrics=pd.DataFrame(rows);metrics.to_csv(output/'metrics.csv',index=False)
    return metrics


def write_readme(folder,metrics):
    summary=metrics.groupby('model',sort=False).agg(occupancy_tv=('occupancy_tv','mean'),
                success=('success','mean'),mean_epl=('mean_epl','mean'),mean_steps=('mean_steps','mean'))
    table='\n'.join(f'| {name} | {r.occupancy_tv:.3f} | {r.success:.2%} | {r.mean_epl:.3f} | {r.mean_steps:.3f} |'
                    for name,r in summary.iterrows())
    links='\n'.join(f'- [Participant {p:02d}](figures/participant_{p:02d}_heatmaps.png)' for p in range(1,19))
    (folder/'README.md').write_text(f'''# Human and model trajectory heatmaps

18 participant PNGs compare **Human | Hybrid | Pure SR | Model-based | Model-free**. Each row is a separate maze (21–25); each heatmap pools all ten trials in that maze. The trained hybrid remains the only retained primary Phase06 model. The other models are diagnostics in this separate comparison, with fitted baseline parameters and seeds retained for reproducibility.

## Reading the figures

Heat is the **fraction of recorded grid-state visits**, including the start, revisits and first goal arrival. Each participant/model/maze panel sums to one over traversable cells. It is not elapsed dwell time, probability of reaching a cell at least once, or per-trial averaged density: longer paths contribute more visits. Human panels pool 10 observed paths; model panels pool 1,000 paths (100 seeds × ten trials). Model maps consequently average more sampling variation.

Within a maze, all five columns and all 18 participants use the same linear color scale. Different maze rows have separately labelled scales. Walls are masked; the star marks the fixed goal. Success rates and occupancy total variation (TV) are recorded in `results/metrics.csv`: goal-cell intensity depends on both success and path length. TV is half the sum of absolute cell-probability differences from the matched human panel; zero means identical empirical visitation distributions. It is not next-action accuracy or whole-trajectory exact match. With only ten human paths per maze, noisy human sampling limits how closely model distributions can match.

| Model | Mean occupancy TV ↓ | Goal reaching | Mean EPL | Mean steps |
|---|---:|---:|---:|---:|
{table}

The TV summary averages the 90 participant/maze pairs equally. All unsuccessful trials are retained. EPL is observed transitions minus shortest distance, so failed-path EPL is not completed-route inefficiency.

## Matched protocol and model differences

- Human paths come directly from the raw dataset; hybrid paths are the saved Phase06 evaluation paths: maze21–25, first grid goal or45 transitions, recorded initial cell, 18 participants. The hybrid checkpoint and path hashes are verified against `results/validation.json` in the parent Phase06 directory before analysis.
- **Pure SR** uses each participant's existing training-only alpha/gamma/beta, TD(0), and pretrained goal-value column, without hybrid map/history features or its temperature0.8 scaling.
- **Model-based** fits gamma and beta using human maze1–15 only. Its binary wall beliefs start open and update from the current cell and four neighboring cells. It plans on this learned belief map, preserving source path-node discount and unreachable-path conventions.
- **Model-free** fits alpha/gamma/beta using human maze1–15 only. It retains the source PreQ initialization and source policy that values candidate successor states by maxQ, plus the original Q-learning update.
- All three baselines use a **fitted-beta softmax likelihood policy**, not the release's distinct epsilon-greedy behavioral simulator. Adding beta to MB/MF avoids comparing their fixed-beta1 variants with an adjustable-temperature SR by default; it remains an explicitly documented extension.
- Before free simulation, each baseline replays only human training mazes1–15 to warm its memory. It then generates its own actions and memories through mazes16–25; simulated16–20 experiences precede the evaluated block. No human validation/test path is replayed. All models use seeds1000–1099 and the same externally supplied starting cells; different paths consume different random draws.

**Information assumptions differ:** hybrid can use exact shortest distances from the complete testing map; MB uses locally observed beliefs; SR/MF retain strong source initial priors. The open-maze initialization and known goal do not reproduce an agent learning these from scratch through finite training trials. This comparison matches trial conditions, not model knowledge or parameter counts. Mazes21–25 were previously examined, so this is reused exploratory evaluation, not a new untouched benchmark. The saved figures describe occupancy fidelity, not identification of human cognitive mechanisms.

## Participant figures

{links}

[Summary of participant occupancy differences](figures/occupancy_similarity_summary.png).

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/compare_heatmaps.py
# Replot saved probabilities without fitting or simulating:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python phase_06_behavior/src/compare_heatmaps.py --figures-only
```

Only four files are retained in `results/`:

- `occupancy.npz`: raw visit counts and normalized probabilities.
- `metrics.csv`: every participant/maze/model comparison.
- `baseline_parameters.csv`: training-only parameters and fit diagnostics.
- `validation.json`: checks, test summary, protocol, seeds and source hashes. Original fit provenance is preserved separately from the current rendering provenance.

Baseline paths are checked in memory and can be regenerated with `simulate_baseline` from the saved parameters and seeds; no duplicate trajectory archive is retained. `--figures-only` uses the saved occupancy and metrics without fitting or simulating. All figures are PNG.
''')


def render_outputs(folder,data):
    figures=make_figures(folder,data)
    assert len(figures)==19 and all(p.suffix=='.png' for p in (folder/'figures').iterdir())
    write_readme(folder,pd.read_csv(folder/'results/metrics.csv'))
    return dict(figure_sha256={p.name:digest(p) for p in figures},
                rendering_provenance={str(p.relative_to(ROOT)):digest(p) for p in
                    [Path(__file__).resolve(),PHASE/'src/plot_heatmaps.py']})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures-only',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        data=load_dataset()
        if args.figures_only:
            validation_path=DESTINATION/'results/validation.json'
            validation=json.loads(validation_path.read_text())
            validation.update(render_outputs(DESTINATION,data))
            save_json(validation_path,validation)
            return
        started=time.perf_counter()
        audit=json.loads((PHASE/'results/validation.json').read_text())['audit']
        assert audit['status']=='PASS'
        for name in ['model.json','paths_hybrid.npz']:
            assert digest(PHASE/'results'/name)==audit['sha256'][name],f'Changed hybrid artifact: {name}'
        model=json.loads((PHASE/'results/model.json').read_text())
        with np.load(PHASE/'results/paths_hybrid.npz') as saved:
            hybrid=saved['paths'];np.testing.assert_array_equal(saved['seeds'],SEEDS)
        human=human_paths(data,20,25)
        with tempfile.TemporaryDirectory(prefix='ccm_heatmaps_') as temporary:
            stage=Path(temporary);out=stage/'results';out.mkdir()
            parameters=fit_baselines(data)
            sr=pd.read_csv(PHASE/'results/sr_parameters.csv').sort_values('participant')
            np.testing.assert_allclose(sr[['alpha','gamma','beta']],model['parameters'],atol=1e-12)
            sr=sr.rename(columns={'nll':'train_nll'})
            sr.insert(0,'model','sr')
            parameters=pd.concat([sr,parameters],ignore_index=True)
            parameters.to_csv(out/'baseline_parameters.csv',index=False)
            paths_by_model={'human':human,'hybrid':hybrid}
            for name in MODELS[2:]:
                values=parameters[parameters.model==name].sort_values('participant')
                np.testing.assert_array_equal(values.participant,np.arange(1,19))
                paths=simulate_baseline(data,name,values[['alpha','gamma','beta']].to_numpy(),SEEDS)
                assert paths.shape==(18,100,10,10,46)
                paths_by_model[name]=paths[:,:,5:]
                print(f'Simulated {name}: 90,000 evaluated paths',flush=True)
            summarize(paths_by_model,data,out)
            source_paths=[PHASE/'results'/name for name in ['model.json','paths_hybrid.npz']]
            source_paths += [ROOT/'ccm/navigation_baselines.py',Path(__file__).resolve(),PHASE/'src/plot_heatmaps.py',
                             ROOT/'data/raw/manifest.json']
            protocol=dict(models=MODELS,participants=list(range(1,19)),training_mazes=[1,15],
                simulated_mazes=[16,25],evaluated_mazes=[21,25],seeds=SEEDS.tolist(),max_steps=45,
                occupancy='state-visit fraction including starts,revisits,first goal; pooled trials/seeds',
                color_scale='linear shared across all participants/models for each maze separately',
                baselines='likelihood-policy forms with fitted beta; known goal and source initial priors',
                provenance={str(p.relative_to(ROOT)):digest(p) for p in source_paths})
            rendering=render_outputs(stage,data)
            save_json(out/'validation.json',dict(status='PASS',baseline_paths_checked=270000,
                hybrid_paths_checked=90000,human_paths_checked=900,occupancy_panels=450,
                normalized=True,coordinate_legality_checked=True,hybrid_artifacts_unchanged=True,
                baseline_fits_converged=bool(parameters.converged.all()),
                elapsed_seconds=time.perf_counter()-started,
                protocol=protocol,**rendering,
                artifact_sha256={p.name:digest(p) for p in out.iterdir() if p.is_file()}))
            for name in ['model.json','paths_hybrid.npz']:
                assert digest(PHASE/'results'/name)==audit['sha256'][name]
            if DESTINATION.exists(): shutil.rmtree(DESTINATION)
            shutil.copytree(stage,DESTINATION)
            print(f'Created 18 participant comparisons: {DESTINATION}',flush=True)


if __name__=='__main__':
    main()
