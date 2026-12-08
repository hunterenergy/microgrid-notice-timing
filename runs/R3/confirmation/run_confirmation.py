"""Single-bus information-timing comparison using the included inputs."""
from pathlib import Path
import sys,json,time,argparse,gzip
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
BASE_OUT=Path(__file__).resolve().parent
OUT=BASE_OUT
sys.path.insert(0,str(ROOT))
from shared.dispatch_v3 import plan_tree,evaluate_tree_path
from shared.dispatch_v2 import plan_policy,evaluate_policy_v2


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(name,x):
    data=json.dumps(x,ensure_ascii=False,indent=2).encode('utf-8')
    if name=='policy_traces.json':
        (OUT/(name+'.gz')).write_bytes(gzip.compress(data,mtime=0))
    else:
        (OUT/name).write_bytes(data)


def load_parser_sets(path, notices, directory):
    """Validate one nonempty, public-catalog interpretation set per notice."""
    rows=pd.read_csv(path)
    required={'notice_id','information_set','chosen'}
    if not required.issubset(rows.columns):
        raise ValueError('Parser status requires: '+', '.join(sorted(required)))
    rows=rows[rows.information_set.eq('llm_set')]
    if rows.notice_id.duplicated().any() or set(rows.notice_id)!={n['id'] for n in notices}:
        raise ValueError('Parser status must contain one llm_set row per notice ID')
    allowed={n['id']:set(n['candidates']) & set(directory) for n in notices}
    result={}
    for row in rows.itertuples():
        ids=row.chosen.split('|') if isinstance(row.chosen,str) else []
        if not ids or len(ids)!=len(set(ids)) or not set(ids)<=allowed[row.notice_id]:
            raise ValueError('Empty, duplicate, or invalid candidates for '+row.notice_id)
        result[row.notice_id]=ids
    return result


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/R3')
    parser.add_argument('--parser-status',type=Path,help='Evaluate new LLM sets instead of the frozen parser CSV')
    args=parser.parse_args()
    OUT=args.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
    begin=time.monotonic();settings=read(BASE_OUT/'config.json')
    profiles=read(BASE_OUT/'profiles.json')
    allscenes=read(ROOT/'shared/scenes.json');scenes={s['id']:s for s in allscenes};directory=list(scenes)
    notices=read(ROOT/'runs/R2/independent_text/notices.json')
    modelsets=load_parser_sets(args.parser_status or ROOT/'runs/R2/confirmation/parser_status.csv',notices,directory)
    assert sorted(n['id'] for n in notices)==sorted(settings['notice_ids'])
    assert [p['date'] for p in profiles]==settings['dates']
    if args.parser_status is None:
        assert modelsets['X07']==directory,'Original schema fallback must remain full set'
    rows=[];plans=[];traces={};coverage=[];repro=[];monotonic=[]
    for notice in notices:
        nid=notice['id'];gold=sorted(notice['gold_plausible'],key=directory.index);pred=modelsets[nid]
        coverage.append({'notice_id':nid,'predicted_ids':'|'.join(pred),'gold_ids':'|'.join(gold),
                         'all_gold_covered':set(gold)<=set(pred),'original_schema_fallback':args.parser_status is None and nid=='X07'})
        for p in profiles:
            for initial in settings['initial_mwh']:
                episode=f"{p['id']}|E{initial}|{nid}"
                for scope,ids in [('llm_set',pred),('full_envelope',directory)]:
                    candidates=[scenes[s] for s in ids]
                    for method,reliable in [('absolute',False),('reliability_matched_absolute',True)]:
                        both={}
                        for filtration in ['full_reveal','history']:
                            key=f'{episode}|{scope}|{method}|{filtration}'
                            plan=plan_tree(p,candidates,initial,filtration,reliable,config=settings['config'])
                            both[filtration]=plan;traces[key]=plan
                            identity={'episode_id':episode,'notice_id':nid,'date':p['date'],'profile_id':p['id'],
                                      'initial_mwh':initial,'information_set':scope,'method':method,'filtration':filtration,
                                      'candidate_ids':'|'.join(ids),'plan_key':key}
                            plans.append({**identity,'success':plan['success'],'objective':plan.get('objective'),
                                          'reason':plan.get('message',''),'status':plan.get('status')})
                            old=None
                            if filtration=='full_reveal':
                                old=plan_policy(p,candidates,initial,objective='absolute',reliability=reliable,config=settings['config'])
                                repro.append({**identity,'true_scene':'__objective__','both_success_agree':old['success']==plan['success'],
                                    'objective_difference':abs(old['objective']-plan['objective']) if old['success'] and plan['success'] else np.nan,
                                    'policy_path_vs_v2_recourse_cost_difference':np.nan})
                            for i,trueid in enumerate(gold):
                                actual=evaluate_tree_path(p,plan,trueid)
                                row={**identity,'true_scene':trueid,'gold_count':len(gold),
                                     'stratum':'normal_or_grid_late' if trueid in ['normal','grid_late'] else 'other_paths',
                                     'policy_defined':actual['success'],'failure_reason':actual.get('reason','')}
                                for wname,wsets in settings['weights'].items():row['weight_'+wname]=wsets[str(len(gold))][i]
                                if actual['success']:
                                    row.update({k:v for k,v in actual.items() if k not in ['actions','success']})
                                    row['reliability_cap_mwh']=plan['eens_caps'][trueid] if reliable else np.nan
                                    if reliable and actual['eens_mwh']>plan['eens_caps'][trueid]+1e-8:
                                        raise AssertionError('Matched contract exceeded on stored path')
                                    if filtration=='full_reveal' and old['success']:
                                        oldactual=evaluate_policy_v2(p,old,scenes[trueid])
                                        repro.append({**identity,'true_scene':trueid,'both_success_agree':True,
                                          'objective_difference':abs(old['objective']-plan['objective']),
                                          'policy_path_vs_v2_recourse_cost_difference':abs(actual['total_cost']-oldactual['total_cost'])})
                                rows.append(row)
                        if both['full_reveal']['success'] and both['history']['success']:
                            delta=both['history']['objective']-both['full_reveal']['objective']
                            monotonic.append({'episode_id':episode,'information_set':scope,'method':method,
                                              'objective_increase_under_history':delta})
    df=pd.DataFrame(rows);pf=pd.DataFrame(plans);good=df[df.policy_defined].copy()
    df.to_csv(OUT/'per_true_scene.csv',index=False);pf.to_csv(OUT/'plans.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    pd.DataFrame(repro).to_csv(OUT/'v2_reproduction.csv',index=False)
    pd.DataFrame(monotonic).to_csv(OUT/'filtration_objective_check.csv',index=False)
    metrics=['total_cost','operating_cost','critical_eens_mwh','noncritical_eens_mwh','eens_mwh','precharge_mwh','prefix_end_energy_mwh']
    ep_rows=[]
    ep_keys=['episode_id','notice_id','date','initial_mwh','information_set','method','filtration']
    for keys,g in good.groupby(ep_keys,sort=False):
        for wname in settings['weights']:
            weights=g['weight_'+wname].to_numpy()
            if len(g)!=int(g.gold_count.iloc[0]):continue
            assert np.isclose(weights.sum(),1)
            ep_rows.append({**dict(zip(ep_keys,keys)),'weight_scheme':wname,
                           **{m:float(np.sum(g[m]*weights)) for m in metrics},
                           'worst_cost':float(g.total_cost.max()),'worst_eens_mwh':float(g.eens_mwh.max())})
    ep=pd.DataFrame(ep_rows);ep.to_csv(OUT/'episode_weighted.csv',index=False)
    summary=ep.groupby(['weight_scheme','information_set','method','filtration'],sort=False).agg(
        episodes=('episode_id','size'),**{m:(m,'mean') for m in metrics+['worst_cost','worst_eens_mwh']}).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)
    feasibility=pf.groupby(['information_set','method','filtration'],sort=False).agg(plans=('success','size'),feasible=('success','sum')).reset_index()
    feasibility['feasible_rate']=feasibility.feasible/feasibility.plans
    feasibility.to_csv(OUT/'feasibility.csv',index=False)
    pairs=[];undefined=[]
    for (episode,method,trueid),g in df.groupby(['episode_id','method','true_scene'],sort=False):
        cells={(r.information_set,r.filtration):r for r in g.itertuples() if r.policy_defined}
        identity={'episode_id':episode,'notice_id':g.notice_id.iloc[0],'date':g.date.iloc[0],
                  'initial_mwh':float(g.initial_mwh.iloc[0]),'method':method,'true_scene':trueid,
                  'stratum':g.stratum.iloc[0],**{f'weight_{k}':float(g[f'weight_{k}'].iloc[0]) for k in settings['weights']}}
        if len(cells)!=4:
            undefined.append({**identity,'defined_cells':len(cells),'reasons':'|'.join(sorted(set(g.failure_reason.dropna())))})
            continue
        row=dict(identity)
        for metric in metrics:
            reveal=getattr(cells[('full_envelope','full_reveal')],metric)-getattr(cells[('llm_set','full_reveal')],metric)
            history=getattr(cells[('full_envelope','history')],metric)-getattr(cells[('llm_set','history')],metric)
            row[metric+'_llm_benefit_full_reveal']=reveal;row[metric+'_llm_benefit_history']=history
            row[metric+'_benefit_increase']=history-reveal
        row['same_reliability_full_reveal']=abs(row['eens_mwh_llm_benefit_full_reveal'])<=1e-6 and row['critical_eens_mwh_llm_benefit_full_reveal']>=-1e-6
        row['same_reliability_history']=abs(row['eens_mwh_llm_benefit_history'])<=1e-6 and row['critical_eens_mwh_llm_benefit_history']>=-1e-6
        pairs.append(row)
    pair=pd.DataFrame(pairs);pair.to_csv(OUT/'paired_paths.csv',index=False)
    pd.DataFrame(undefined).to_csv(OUT/'undefined_four_cell_pairs.csv',index=False)
    contrast_columns=[c for c in pair.columns if c.endswith(('_full_reveal','_history','_increase')) and not c.startswith('same_reliability')]
    differences=[];strata=[];episode_pairs=[]
    for method,g in (pair.groupby('method',sort=False) if not pair.empty else []):
        for wname in settings['weights']:
            weights=g['weight_'+wname].to_numpy();denom=weights.sum()
            differences.append({'method':method,'weight_scheme':wname,'comparable_paths':len(g),'comparable_episodes':g.episode_id.nunique(),
                                **{m:float(np.average(g[m],weights=weights)) for m in contrast_columns}})
            for stratum,z in g.groupby('stratum',sort=False):
                w=z['weight_'+wname].to_numpy()
                row={'method':method,'weight_scheme':wname,'stratum':stratum,'paths':len(z),'episodes':z.episode_id.nunique(),
                     'weight_mass_fraction':float(w.sum()/denom)}
                for metric in contrast_columns:
                    row[metric]=float(np.average(z[metric],weights=w))
                    row[metric+'_whole_sample_contribution']=float(np.sum(z[metric]*w)/denom)
                strata.append(row)
    for (episode,method),g in (pair.groupby(['episode_id','method'],sort=False) if not pair.empty else []):
        for wname in settings['weights']:
            weights=g['weight_'+wname].to_numpy()
            if not np.isclose(weights.sum(),1):continue
            episode_pairs.append({'episode_id':episode,'notice_id':g.notice_id.iloc[0],'date':g.date.iloc[0],
                                  'initial_mwh':g.initial_mwh.iloc[0],'method':method,'weight_scheme':wname,
                                  **{m:float(np.sum(g[m]*weights)) for m in contrast_columns}})
    pd.DataFrame(differences).to_csv(OUT/'difference_in_differences.csv',index=False)
    pd.DataFrame(strata).to_csv(OUT/'stratified_differences.csv',index=False)
    pd.DataFrame(episode_pairs).to_csv(OUT/'paired_episode.csv',index=False)
    maxzero=None
    if args.parser_status is None:
        zero=pair[pair.notice_id=='X07']
        maxzero=float(np.max(np.abs(zero[contrast_columns].to_numpy())))
    successful=[p for p in traces.values() if p['success']]
    r=pd.DataFrame(repro)
    validation={'attempted_plans':len(pf),'infeasible_plans':int((~pf.success).sum()),'evaluated_paths':len(good),
                'undefined_paths':int((~df.policy_defined).sum()),'undefined_four_cell_pairs':len(undefined),
                'max_history_nonanticipativity_error':max(p['audit']['max_history_nonanticipativity_error'] for p in successful),
                'all_physical_audits_passed':all(p['audit']['passed'] for p in successful),
                'max_physical_residual':max(max(p['audit']['max_equality_residual'],p['audit']['max_inequality_violation']) for p in successful),
                'max_v2_reproduction_cost_error':float(r.policy_path_vs_v2_recourse_cost_difference.max()),
                'max_v2_objective_error':float(r.objective_difference.max()),
                'v2_feasibility_agrees':bool(r.both_success_agree.all()),
                'X07_llm_equals_full_max_difference':maxzero,'X07_control_passed':maxzero<1e-7 if maxzero is not None else None,
                'objective_monotonicity_passed':all(r['objective_increase_under_history']>=-2e-5 for r in monotonic),
                'gold_fallback_used':False,'evaluation_reoptimized_future':False,'api_calls':0,'seconds':time.monotonic()-begin}
    validation['v2_reproduction_passed']=validation['max_v2_reproduction_cost_error']<2e-5 and validation['max_v2_objective_error']<2e-5 and validation['v2_feasibility_agrees']
    write('policy_traces.json',traces)
    print(json.dumps(validation,ensure_ascii=False))


if __name__=='__main__':main()
