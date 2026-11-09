"""Plot published SR estimates from observed human behavior, not recovery data.

Source: v1 Modelling/SR/human_params.mat, variable ppt_params. Original
SR_lik_individuals.m maps row i to humans(i,:,:); SR_lik.m orders alpha, gamma.
This script reads published estimates. It does not refit or simulate any data.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.io import loadmat
from ccm.data import ROOT

PHASE=ROOT/'phase_04_recovery'
SOURCE=Path('data/raw/Modelling/SR/human_params.mat')
BOUND_TOLERANCE=1e-5
ALPHA_COLOR='#26747c'
GAMMA_COLOR='#5379a6'
BOUND_COLOR='#bf642f'


def generate_human_fitted_parameter_plots():
    source_path=ROOT/SOURCE
    digest=hashlib.sha256(source_path.read_bytes()).hexdigest()
    manifest=json.loads((ROOT/'data/raw/manifest.json').read_text())
    original=next(item for item in manifest['files'] if item['path']==SOURCE.as_posix())
    if digest!=original['sha256']:
        raise ValueError('Published parameter file no longer matches the verified original')
    values=loadmat(source_path)['ppt_params']
    if values.shape!=(18,2) or not np.isfinite(values).all():
        raise ValueError('Expected 18 original alpha/gamma estimate pairs')
    if not ((values>=0)&(values<=1)).all():
        raise ValueError('Original fitted values exceed the fitting bounds')
    ids=np.arange(1,19)
    near_bound=values[:,0]>=1-BOUND_TOLERANCE
    frame=pd.DataFrame(dict(participant=ids,alpha_hat=values[:,0],gamma_hat=values[:,1],
                            alpha_near_upper_bound=near_bound,model='SR',
                            parameter_role='estimate_from_observed_human_behavior',
                            source_file=SOURCE.as_posix(),source_variable='ppt_params',source_version='v1'))
    figures=PHASE/'figures'
    individual=figures/'human_participant_fits'
    results=PHASE/'results'
    for folder in (figures,individual,results):folder.mkdir(parents=True,exist_ok=True)
    csv_path=results/'human_sr_fitted_parameters.csv'
    frame.to_csv(csv_path,index=False,float_format='%.17g')
    saved=pd.read_csv(csv_path,float_precision='round_trip')
    if not np.array_equal(saved[['alpha_hat','gamma_hat']].to_numpy(),values):
        raise AssertionError('CSV did not preserve the original parameter values')

    fig,axes=plt.subplots(2,1,figsize=(14,8.6),sharex=True)
    fig.subplots_adjust(top=.84,bottom=.16,left=.065,right=.985,hspace=.30)
    for j,(ax,symbol,label,color) in enumerate(zip(axes,[r'\hat{\alpha}_i',r'\hat{\gamma}_i'],
                                                ['Learning rate','Discount factor'],[ALPHA_COLOR,GAMMA_COLOR])):
        colors=[BOUND_COLOR if j==0 and flag else color for flag in near_bound]
        ax.bar(ids,values[:,j],width=.62,color=colors,zorder=3)
        ax.set(ylim=(0,1.12),xlim=(.3,18.7),yticks=np.arange(0,1.01,.2),ylabel=f'{label}  ${symbol}$')
        ax.axhline(1,color='#6b7280',ls='--',lw=.9,zorder=2)
        ax.grid(axis='y',alpha=.18,zorder=0)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelbottom=True)
        for participant,value,flag in zip(ids,values[:,j],near_bound):
            text=('≈1.0000*' if j==0 and flag else f'{value:.4f}')
            ax.text(participant,value+.025,text,ha='center',va='bottom',fontsize=9)
        ax.set_xticks(ids,labels=[f'P{p:02d}' for p in ids])
    axes[-1].set_xlabel('Participant in the original human dataset')
    fig.suptitle('Original SR fitted estimates from real human behavior',fontsize=19,y=.97,fontweight='semibold')
    fig.text(.5,.911,r'Each participant contributes one estimated pair $(\hat{\alpha}_i,\hat{\gamma}_i)$ from the published v1 fit.',
             ha='center',fontsize=12,color='#475569')
    fig.legend(handles=[Patch(facecolor=ALPHA_COLOR,label=r'Fitted learning rate $\hat{\alpha}_i$'),
                        Patch(facecolor=GAMMA_COLOR,label=r'Fitted discount $\hat{\gamma}_i$'),
                        Patch(facecolor=BOUND_COLOR,label=r'Learning rate within $10^{-5}$ of upper bound 1')],
               loc='lower center',bbox_to_anchor=(.5,.065),ncol=3,frameon=False,fontsize=10)
    fig.text(.5,.017,'Source: Modelling/SR/human_params.mat · ppt_params (18 × 2). These are estimates, not known human ground truth.\n'
             '* Six near-bound estimates are highlighted; full precision is retained in the CSV. No uncertainty intervals are supplied in the source.',
             ha='center',fontsize=9,color='#475569')
    overview=figures/'human_sr_fitted_parameters_by_participant.png'
    fig.savefig(overview,dpi=180,facecolor='white')
    fig.savefig(overview.with_suffix('.pdf'),facecolor='white')
    plt.close(fig)

    for row in frame.itertuples():
        fig,ax=plt.subplots(figsize=(6.5,6.2))
        fig.subplots_adjust(top=.78,bottom=.23,left=.14,right=.95)
        fitted=[row.alpha_hat,row.gamma_hat]
        colors=[BOUND_COLOR if row.alpha_near_upper_bound else ALPHA_COLOR,GAMMA_COLOR]
        ax.bar([0,1],fitted,width=.48,color=colors,zorder=3)
        ax.set(ylim=(0,1.12),xlim=(-.65,1.65),ylabel='Published fitted estimate',yticks=np.arange(0,1.01,.2))
        ax.set_xticks([0,1],labels=[r'Learning rate $\hat{\alpha}_i$',r'Discount $\hat{\gamma}_i$'])
        ax.axhline(1,color='#6b7280',ls='--',lw=.9)
        ax.grid(axis='y',alpha=.18,zorder=0);ax.spines[['top','right']].set_visible(False)
        for x,value in enumerate(fitted):
            formatted='≈1.0000*' if x==0 and row.alpha_near_upper_bound else f'{value:.6f}'
            ax.text(x,value+.03,formatted,ha='center',va='bottom',fontsize=14,fontweight='semibold')
        fig.suptitle(f'Participant {row.participant:02d} · fitted SR parameters',fontsize=17,y=.96,fontweight='semibold')
        fig.text(.5,.865,'Original estimates from this participant’s recorded human behavior',ha='center',fontsize=10,color='#475569')
        note=('* Learning rate is within 0.00001 of the fitted upper bound.\n' if row.alpha_near_upper_bound else '')
        fig.text(.5,.06,note+'Published v1 human fit; these are estimated parameters.\n'
                 'They are not the manually chosen parameters in recovery simulations.',ha='center',fontsize=9,color='#475569')
        fig.savefig(individual/f'participant_{row.participant:02d}_sr_fitted_parameters.png',dpi=180,facecolor='white')
        plt.close(fig)

    write_index(frame)
    report=dict(status='PASS',scope='Faithful plotting/export of published human fitted estimates only',
                source_file=SOURCE.as_posix(),source_variable='ppt_params',source_sha256=digest,
                participants=18,parameter_columns=['alpha_hat','gamma_hat'],
                csv_exactly_matches_source=True,source_checksum_verified=True,
                new_human_refit_performed=False,synthetic_recovery_parameters_used=False,
                known_human_ground_truth=False,uncertainty_intervals_provided=False,
                alpha_bound_tolerance=BOUND_TOLERANCE,
                alpha_near_upper_bound_participants=ids[near_bound].tolist(),
                alpha_hat_min=float(values[:,0].min()),alpha_hat_max=float(values[:,0].max()),
                gamma_hat_min=float(values[:,1].min()),gamma_hat_max=float(values[:,1].max()),
                outputs={'overview_png':overview.relative_to(PHASE).as_posix(),
                         'overview_pdf':overview.with_suffix('.pdf').relative_to(PHASE).as_posix(),
                         'individual_pngs':18,'table':csv_path.relative_to(PHASE).as_posix()})
    (results/'human_fitted_parameters_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Human fitted estimates: 18 participants; original values verified; 19 PNGs, 1 PDF, and source-precision CSV saved.')
    return frame


def write_index(frame):
    folder=PHASE/'figures/human_participant_fits'
    text='# Original human SR fitted parameters\n\n'
    text+='These are published estimates fitted to the real human trajectories: alpha_hat and gamma_hat. They are not known ground-truth human parameters or the manually chosen values used in synthetic parameter recovery. No new human refitting occurs in this plotting script.\n\n'
    text+='[All-participant overview](../human_sr_fitted_parameters_by_participant.png) · [Vector PDF](../human_sr_fitted_parameters_by_participant.pdf) · [Full-precision CSV](../../results/human_sr_fitted_parameters.csv)\n\n'
    text+='| Participant | Fitted alpha | Fitted gamma | Alpha within 1e-5 of upper bound |\n|---|---:|---:|---|\n'
    for r in frame.itertuples():
        text+=f'| [P{r.participant:02d}](participant_{r.participant:02d}_sr_fitted_parameters.png) | {r.alpha_hat:.9f} | {r.gamma_hat:.9f} | {"Yes" if r.alpha_near_upper_bound else "No"} |\n'
    text+='\nSource: `data/raw/Modelling/SR/human_params.mat`, variable `ppt_params`, columns alpha then gamma. Rows map directly to participant indices in `humans`. Source checksums and CSV equality are verified in `results/human_fitted_parameters_validation.json`. No parameter uncertainty intervals are provided in the source file.\n'
    (folder/'README.md').write_text(text)


if __name__=='__main__':
    generate_human_fitted_parameter_plots()
