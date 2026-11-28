"""Run-level and matched-seed analysis of the saved rendering intervention scores."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import os
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.score_rendering_sensitivity import (COHORTS, FOLLOWUP, VARIANTS, read_csv,
    read_json, save_json, sha256, write_csv, require)
from scripts.analyze_food_movement_followup import tree_digest


def stats(values):
    values=list(values)
    return {'n':len(values),'mean':statistics.mean(values),'sd':statistics.stdev(values) if len(values)>1 else 0.,
            'min':min(values),'median':statistics.median(values),'max':max(values)}


def classification(a,b,tolerance):
    if abs(a)<=tolerance or abs(b)<=tolerance: return 'near_tie'
    return 'reversal' if a*b<0 else 'same_order'


def load_execution(source, protocol, model):
    """Validate saved inference provenance, independently of later source edits."""
    execution = read_json(source/f'{model}_execution.json')
    for name in ('protocol', 'mappings', 'frames'):
        require(execution[f'{name}_sha256'] == sha256(source/f'{name}.json'), f'Frozen {name} fingerprint changed')
    require(execution['script_sha256'] == protocol['source_sha256']['scripts/score_rendering_sensitivity.py'],
            'Execution source differs from frozen scoring protocol')
    return execution


def analyze(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    require(not output.is_relative_to(source), "Analysis output must be outside scoring evidence")
    output.mkdir(parents=True, exist_ok=False)
    protocol=read_json(source/'protocol.json')
    runs=[]; pairs=[]; rank_changes=[]; seeds=[]; summaries={}; rankings=[]
    for model in ('clip','siglip'):
        frames=read_csv(source/f'{model}_per_frame.csv')
        require(len(frames)==4200,'Incomplete model scoring')
        for row in frames:
            for key in ('score','delta','abs_delta','baseline_score','historical_minus_previous'):
                row[key]=float(row[key])
            row['seed']=int(row['seed']); row['completed_update']=int(row['completed_update'])
        execution=load_execution(source, protocol, model)
        tol=max(protocol['near_ties'][model],2*execution['repeat_max_abs_difference'])
        grouped=defaultdict(list)
        for row in frames: grouped[(row['cohort'],row['run_id'],row['variant'])].append(row)
        model_runs=[]
        for (cohort,rid,variant), rows in grouped.items():
            rows.sort(key=lambda r:r['completed_update'])
            require([r['completed_update'] for r in rows]==protocol['completed_updates'],'Frame/measurement alignment failure')
            # Retain the prior float32 run-mean convention for CLIP.
            mean=lambda vals: float(np.mean(np.array(list(vals),dtype=np.float32))) if model=='clip' else statistics.mean(vals)
            mean_score=mean(r['score'] for r in rows)
            baseline=mean(r['baseline_score'] for r in rows)
            item={'model':model,'cohort':cohort,'run_id':rid,'condition':rows[0]['condition'],
                'seed':rows[0]['seed'],'variant':variant,'n_snapshots':20,
                'mean_score':mean_score,'baseline_mean_score':baseline,'delta_mean_score':mean_score-baseline,
                'mean_absolute_frame_delta':statistics.mean(r['abs_delta'] for r in rows),
                'max_absolute_frame_delta':max(r['abs_delta'] for r in rows),
                'sd_frame_delta':statistics.stdev(r['delta'] for r in rows)}
            runs.append(item); model_runs.append(item)
        lookup={(r['cohort'],r['seed'],r['condition'],r['variant']):r['mean_score'] for r in model_runs}
        saved_means={(cohort,int(r['seed']),r['condition']):float(r[f'{model}_mean20'])
            for cohort,(_,scoring) in COHORTS.items() for r in read_csv(scoring/f'{model}_per_run.csv')}
        for cohort in COHORTS:
            cohort_runs=[r for r in model_runs if r['cohort']==cohort]
            simulation_seeds=sorted(set(r['seed'] for r in cohort_runs))
            conditions=sorted(set(r['condition'] for r in cohort_runs))
            per_cohort_pairs=[]
            for seed in simulation_seeds:
                gaps={v:lookup[cohort,seed,'faster',v]-lookup[cohort,seed,'fixed',v] for v in VARIANTS}
                for variant,gap in gaps.items():
                    original=saved_means[cohort,seed,'faster']-saved_means[cohort,seed,'fixed']
                    baseline=gaps['screenshot_baseline']
                    row={'model':model,'cohort':cohort,'seed':seed,'variant':variant,
                        'faster_minus_fixed':gap,'screenshot_baseline_gap':baseline,
                        'previous_saved_historical_gap':original,'reproduced_historical_gap':gaps['historical_rotation'],
                        'change_from_screenshot_gap':gap-baseline,'change_from_historical_gap':gap-original,
                        'numerical_tolerance':tol,'ranking_vs_screenshot':classification(baseline,gap,tol),
                        'ranking_vs_historical':classification(original,gap,tol),
                        'absolute_change_over_historical_gap':abs(gap-baseline)/abs(original) if abs(original)>tol else ''}
                    pairs.append(row); per_cohort_pairs.append(row)
                for p in range(5):
                    variant=f'permutation_{p}'
                    selected=[r for r in cohort_runs if r['seed']==seed and r['variant']==variant]
                    seeds.append({'model':model,'cohort':cohort,'seed':seed,'variant':variant,
                        'conditions':len(selected),'mean_run_delta':statistics.mean(r['delta_mean_score'] for r in selected),
                        'mean_absolute_run_delta':statistics.mean(abs(r['delta_mean_score']) for r in selected),
                        'mean_absolute_frame_delta':statistics.mean(r['mean_absolute_frame_delta'] for r in selected)})
                    for a,b in combinations(conditions,2):
                        base=lookup[cohort,seed,a,'screenshot_baseline']-lookup[cohort,seed,b,'screenshot_baseline']
                        new=lookup[cohort,seed,a,variant]-lookup[cohort,seed,b,variant]
                        historic=lookup[cohort,seed,a,'historical_rotation']-lookup[cohort,seed,b,'historical_rotation']
                        rank_changes.append({'model':model,'cohort':cohort,'seed':seed,'variant':variant,
                            'condition_a':a,'condition_b':b,'baseline_gap_a_minus_b':base,'variant_gap_a_minus_b':new,
                            'historical_gap_a_minus_b':historic,'gap_change':new-base,
                            'classification_vs_screenshot':classification(base,new,tol),
                            'classification_vs_historical':classification(historic,new,tol),
                            'numerical_tolerance':tol})
            permutation_runs=[r for r in cohort_runs if r['variant'].startswith('permutation')]
            permutation_pairs=[r for r in per_cohort_pairs if r['variant'].startswith('permutation')]
            variability=[]
            for seed in simulation_seeds:
                for condition in conditions:
                    values=[lookup[cohort,seed,condition,f'permutation_{p}'] for p in range(5)]
                    variability.append({'seed':seed,'condition':condition,**stats(values),
                        'range':max(values)-min(values)})
            for variant in VARIANTS:
                condition_means={c:statistics.mean(lookup[cohort,s,c,variant] for s in simulation_seeds) for c in conditions}
                for rank,c in enumerate(sorted(conditions,key=lambda c:condition_means[c],reverse=True),1):
                    rankings.append({'model':model,'cohort':cohort,'variant':variant,'condition':c,
                        'rank_descending':rank,'mean_of_five_run_means':condition_means[c]})
            summary={'runs':len(conditions)*5,'simulation_seeds':simulation_seeds,'mappings_per_seed':5,'numerical_tolerance':tol,
                'run_mean_signed_delta':stats(r['delta_mean_score'] for r in permutation_runs),
                'absolute_run_mean_delta':stats(abs(r['delta_mean_score']) for r in permutation_runs),
                'mean_absolute_frame_delta_per_run_mapping':stats(r['mean_absolute_frame_delta'] for r in permutation_runs),
                'maximum_absolute_frame_delta':max(r['max_absolute_frame_delta'] for r in permutation_runs),
                'permutation_sd_of_run_mean':stats(v['sd'] for v in variability),
                'permutation_range_of_run_mean':stats(v['range'] for v in variability),
                'run_permutation_variability':variability,
                'faster_fixed_rendering_comparisons':len(permutation_pairs),
                'faster_fixed_reversals_vs_screenshot':sum(r['ranking_vs_screenshot']=='reversal' for r in permutation_pairs),
                'faster_fixed_reversals_vs_historical':sum(r['ranking_vs_historical']=='reversal' for r in permutation_pairs),
                'faster_fixed_near_ties_vs_screenshot':sum(r['ranking_vs_screenshot']=='near_tie' for r in permutation_pairs),
                'maximum_faster_fixed_gap_change':max(abs(r['change_from_screenshot_gap']) for r in permutation_pairs),
                'absolute_gap_change_over_historical_gap':stats(r['absolute_change_over_historical_gap'] for r in permutation_pairs if r['absolute_change_over_historical_gap']!=''),
                'faster_fixed_cohort_mean_gaps':{v:statistics.mean(r['faster_minus_fixed'] for r in per_cohort_pairs if r['variant']==v) for v in VARIANTS}}
            all_ranks=[r for r in rank_changes if r['model']==model and r['cohort']==cohort]
            flipped=[r for r in all_ranks if r['classification_vs_screenshot']=='reversal']
            summary.update(condition_pair_comparisons=len(all_ranks),
                condition_pair_reversals_vs_screenshot=len(flipped),
                condition_pair_near_ties_vs_screenshot=sum(r['classification_vs_screenshot']=='near_tie' for r in all_ranks),
                reversal_smaller_absolute_gap=stats(min(abs(r['baseline_gap_a_minus_b']),abs(r['variant_gap_a_minus_b'])) for r in flipped) if flipped else None,
                reversal_absolute_gap_change=stats(abs(r['gap_change']) for r in flipped) if flipped else None)
            summaries[f'{model}_{cohort}']=summary
        historic=[r for r in frames if r['variant']=='historical_rotation']
        summaries[f'{model}_controls']={'historical_frames':len(historic),
            'max_absolute_difference_from_previous_scores':max(abs(r['historical_minus_previous']) for r in historic),
            'mean_absolute_difference_from_previous_scores':statistics.mean(abs(r['historical_minus_previous']) for r in historic),
            'unchanged_repeat_max_absolute_difference':execution['repeat_max_abs_difference'],
            'historical_run_mean_max_reproduction_difference':max(abs(r['mean_score']-saved_means[r['cohort'],r['seed'],r['condition']]) for r in model_runs if r['variant']=='historical_rotation'),
            'unchanged_repeat_scores':execution['repeat_scores']}
    for filename, rows in [('per_run.csv',runs),('faster_fixed_pairs.csv',pairs),('condition_rank_changes.csv',rank_changes),
                            ('per_seed_mapping.csv',seeds),('condition_rankings.csv',rankings)]:
        write_csv(output/filename,rows,list(rows[0]))
    frames=read_json(source/'frames.json')
    summaries['rendering']={'permutation_images':3000,'unchanged_permutation_images':sum(
        f['pixels_sha256'][f'permutation_{p}']==f['pixels_sha256']['screenshot_baseline'] for f in frames for p in range(5))}
    preflight=read_json(source/'preflight.json')
    after={c:tree_digest(paths[0]) for c,paths in COHORTS.items()}; after['followup']=tree_digest(FOLLOWUP)
    require(after==preflight['protected_trees_before'],'Historical input tree changed')
    changed = [p for p, digest in protocol['source_sha256'].items()
               if not (ROOT/p).is_file() or sha256(ROOT/p) != digest]
    summaries['protection'] = {'historical_trees_unchanged': True, 'trees_after': after,
        'execution_matches_frozen_protocol': True, 'current_sources_differ_from_scoring': changed,
        'note': 'Post-hoc analysis reads frozen scores; later source edits are recorded, not treated as rescoring.'}
    summaries['analysis_source_sha256']=sha256(Path(__file__))
    save_json(output/'summary.json',summaries)
    figure(output,runs,pairs)
    print(json.dumps({k:{a:b for a,b in v.items() if a in ('absolute_run_mean_delta','maximum_absolute_frame_delta',
        'faster_fixed_reversals_vs_screenshot','max_absolute_difference_from_previous_scores')} for k,v in summaries.items() if isinstance(v,dict)},indent=2))


def figure(output,runs,pairs):
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    colors={'exploratory':'#2171b5','confirmation':'#c65f13'}
    for i,model in enumerate(('clip','siglip')):
        ax=axes[i,0]
        unit='cosine' if model=='clip' else 'logit'
        for offset,cohort in enumerate(COHORTS):
            points=[r for r in runs if r['model']==model and r['cohort']==cohort and r['variant'].startswith('permutation')]
            for p in range(5):
                vals=[abs(r['delta_mean_score']) for r in points if r['variant']==f'permutation_{p}']
                ax.scatter(np.full(len(vals),p+(offset-.5)*.16),vals,s=13,alpha=.65,color=colors[cohort],label=cohort if p==0 else None)
        ax.set(xlabel='Permutation seed',ylabel=f'Absolute change in run-mean {unit}',title=f'{model.upper()}: rendering sensitivity')
        ax.legend(fontsize=8)
        for col,cohort in enumerate(COHORTS,1):
            ax=axes[i,col]
            sub=[r for r in pairs if r['model']==model and r['cohort']==cohort]
            variants=['screenshot_baseline',*[f'permutation_{p}' for p in range(5)]]
            for seed in sorted(set(r['seed'] for r in sub)):
                by={r['variant']:r['faster_minus_fixed'] for r in sub if r['seed']==seed}
                ax.plot(range(6),[by[v] for v in variants],'.-',label=str(seed),alpha=.8)
            ax.axhline(0,color='gray',linewidth=.8)
            ax.set(xticks=range(6),xticklabels=['Base','P0','P1','P2','P3','P4'],
                title=f'{model.upper()} | {cohort}',ylabel=f'Faster minus fixed run-mean {unit}')
            ax.legend(fontsize=7,ncol=2)
    fig.suptitle('Fixed saved states: only genome-derived blue display values change\nEach run has 20 repeated snapshots; model score scales are separate',fontsize=12)
    fig.savefig(output/'sensitivity.png',dpi=150); plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--input-dir', type=Path, default=ROOT/'results/week14/rendering_sensitivity', help='Read-only scoring evidence')
    args = parser.parse_args()
    analyze(args.input_dir, args.output_dir)
