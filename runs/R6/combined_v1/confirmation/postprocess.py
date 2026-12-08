"""Read-only C confirmation aggregation. Standard library only; never optimize.

accepted is the caller's complete source+deployment gate. In particular, the
old source model_audit_passed is NOT a deployment acceptance filter.
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
INFOS=('llm_set','full_envelope')
FILTRATIONS=('full_reveal','history')
METRICS=[('actual_cost_yuan','cost'),('charge_02_18_mwh','charge02'),
    ('discharge_02_18_mwh','discharge02'),('charge_06_18_mwh','day_charge'),
    ('discharge_06_18_mwh','day_discharge'),('E17_end18_mwh','E17')]
PATH_FIELDS=['actual_cost_yuan','planned_cost_yuan','source_planned_cost_yuan','eens_mwh',
    'critical_eens_mwh','charge_02_18_mwh','discharge_02_18_mwh','charge_06_18_mwh',
    'discharge_06_18_mwh','charge_08_18_mwh','E17_end18_mwh','E_at17_mwh']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csvwrite(p,rows,extra=()):
    fields=list(dict.fromkeys([k for r in rows for k in r]+list(extra)))
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
def mean(values):return sum(values)/len(values) if values else None
def direction(value,tol=1.):return 'positive' if value>tol else 'negative' if value< -tol else 'small_or_zero'
def group_name(task):return task['profile_id']+'__E'+str(task['initial_mwh']).replace('.','p')
def plan_key(r):return (r['profile_id'],float(r['initial_mwh']),r['notice_id'],r['information_set'],r['filtration'])
def path_key(r):return (r['group'],r['notice_id'],r['information_set'],r['filtration'],r['scene_id'])
def state_reasons(cells):
    return '|'.join(sorted({c.get('failure_reason') or 'unaccepted_plan' if c else 'missing_plan' for c in cells if c is None or not c['accepted']}))

def compute(protocol,inventory,plans,paths):
    """Pure aggregation for reproducible, solver-free regression checks."""
    expected=protocol.get('expected_episodes',96);expected_plans=protocol.get('expected_logical_main_plans',384)
    assert len(inventory)==expected
    assert len(plans)==expected_plans,'Every logical request must have a terminal record'
    assert len({(r['profile_id'],r['initial_mwh'],r['notice_id']) for r in inventory})==expected
    pi={plan_key(r):r for r in plans};idx={path_key(r):r for r in paths}
    assert len(pi)==len(plans) and len(idx)==len(paths),'Duplicate plan/path keys'
    for r in plans:
        if r['accepted'] and 'deployment_accepted' in r:
            assert r['deployment_accepted'] and r['source_qualified']
        # Source cone/model-audit failures can legitimately coexist with a new
        # accepted deployment. They remain in the exported logical plan table.
    pairs=[];episodes=[];hpairs=[];hepisodes=[]
    for task in inventory:
        pid,e,nid=task['profile_id'],float(task['initial_mwh']),task['notice_id'];group=group_name(task)
        gold=task['gold_offline_only'];assert gold and len(set(gold))==len(gold)
        contains=bool(task.get('llm_contains_gen_late','gen_late' in task.get('llm_candidates',[])))
        cells={(i,f):pi.get((pid,e,nid,i,f)) for i in INFOS for f in FILTRATIONS}
        accepted=all(c and c['accepted'] for c in cells.values())
        haccepted=all(cells[i,'history'] and cells[i,'history']['accepted'] for i in INFOS)
        allrepresented=all((group,nid,i,f,sid) in idx for sid in gold for i in INFOS for f in FILTRATIONS)
        hrepresented=all((group,nid,i,'history',sid) in idx for sid in gold for i in INFOS)
        task_defined=bool(accepted and allrepresented)
        history_defined=bool(haccepted and hrepresented)
        selected=[];hselected=[]
        base={'group':group,'date':task['date'],'initial_mwh':e,'notice_id':nid,
            'contains_gen_late':contains,'llm_contains_gen_late':contains}
        for position,sid in enumerate(gold):
            weights={w:float(ws[str(len(gold))][position]) for w,ws in protocol['weights'].items()}
            row={**base,'scene_id':sid,'stratum':'normal_or_grid_late' if sid in ('normal','grid_late') else 'other_paths',
                'defined':task_defined,'failure_reason':'' if task_defined else state_reasons(list(cells.values())) or 'unrepresented_gold_no_fallback'}
            hrow={**base,'scene_id':sid,'history_pair_defined':history_defined,
                'failure_reason':'' if history_defined else state_reasons([cells[i,'history'] for i in INFOS]) or 'unrepresented_gold_no_fallback'}
            for w,value in weights.items():row['weight_'+w]=value;hrow['weight_'+w]=value
            if task_defined:
                x={(i,f):idx[group,nid,i,f,sid] for i in INFOS for f in FILTRATIONS}
                assert all(a.get('plan_accepted',True) and a.get('ac_passed',True) for a in x.values())
                for (i,f),a in x.items():
                    for name in PATH_FIELDS:
                        if name in a:
                            assert math.isfinite(float(a[name]))
                            row[name+'__'+i+'__'+f]=float(a[name])
                for metric,label in METRICS:
                    reveal=float(x['full_envelope','full_reveal'][metric])-float(x['llm_set','full_reveal'][metric])
                    history=float(x['full_envelope','history'][metric])-float(x['llm_set','history'][metric])
                    row[label+'_V_reveal']=reveal;row[label+'_V_history']=history;row[label+'_delta_V']=history-reveal
                row['operational_direction']=direction(row['cost_delta_V']);row['numerical_direction']=direction(row['cost_delta_V'],1e-4)
            if history_defined:
                l=idx[group,nid,'llm_set','history',sid];f=idx[group,nid,'full_envelope','history',sid]
                assert l.get('plan_accepted',True) and f.get('plan_accepted',True) and l.get('ac_passed',True) and f.get('ac_passed',True)
                hrow.update(C_llm_history_yuan=float(l['actual_cost_yuan']),C_full_history_yuan=float(f['actual_cost_yuan']))
                hrow['V_history_yuan']=hrow['C_full_history_yuan']-hrow['C_llm_history_yuan']
                for name in ('charge_02_18_mwh','charge_06_18_mwh','discharge_02_18_mwh','E17_end18_mwh'):
                    hrow[name+'_full_minus_llm']=float(f[name])-float(l[name])
                for info,a in [('llm',l),('full',f)]:
                    if 'source_planned_cost_yuan' in a:hrow['source_planned_'+info+'_history_yuan']=a['source_planned_cost_yuan']
                    hrow['deployed_saved_'+info+'_history_yuan']=a['planned_cost_yuan']
            pairs.append(row);selected.append(row);hpairs.append(hrow);hselected.append(hrow)
        for w in protocol['weights']:
            assert abs(sum(r['weight_'+w] for r in selected)-1)<1e-12
            row={k:task[k] for k in ('date','profile_id','initial_mwh','notice_id')}
            row.update(weight=w,defined=task_defined,all_four_plans_accepted=bool(accepted),contains_gen_late=contains,llm_contains_gen_late=contains,
                failure_reason='' if task_defined else selected[0]['failure_reason'])
            hrow={k:row[k] for k in ('date','profile_id','initial_mwh','notice_id','weight','contains_gen_late','llm_contains_gen_late')}
            hrow.update(history_pair_defined=history_defined,failure_reason='' if history_defined else hselected[0]['failure_reason'])
            if task_defined:
                for name in [k for k in selected[0] if k.endswith(('_V_reveal','_V_history','_delta_V'))]:row[name]=sum(r['weight_'+w]*r[name] for r in selected)
                row['operational_direction']=direction(row['cost_delta_V']);row['numerical_direction']=direction(row['cost_delta_V'],1e-4)
            if history_defined:
                hrow['V_history_yuan']=sum(r['weight_'+w]*r['V_history_yuan'] for r in hselected)
                hrow['operational_direction']=direction(hrow['V_history_yuan']);hrow['numerical_direction']=direction(hrow['V_history_yuan'],1e-4)
            episodes.append(row);hepisodes.append(hrow)
    summaries=[];strata=[];hsummaries=[];hstratified=[]
    filters=[('all','all',lambda r:True)]
    filters += [('date',d,lambda r,d=d:r['date']==d) for d in protocol['dates']]
    filters += [('initial_mwh',str(e),lambda r,e=e:r['initial_mwh']==e) for e in protocol['initial_mwh']]
    filters += [('llm_contains_gen_late',str(v),lambda r,v=v:r['llm_contains_gen_late']==v) for v in (False,True)]
    for w in protocol['weights']:
        for dimension,value,select in filters:
            rows=[r for r in episodes if r['weight']==w and select(r)];valid=[r for r in rows if r['defined']]
            out={'weight':w,'dimension':dimension,'value':value,'total_tasks':len(rows),'defined_tasks':len(valid),
                'failed_or_undefined_tasks':len(rows)-len(valid),'mean_delta_V':mean([r['cost_delta_V'] for r in valid]),
                'mean_V_history':mean([r['cost_V_history'] for r in valid]),
                'positive_over1':sum(r.get('operational_direction')=='positive' for r in valid),
                'negative_below_minus1':sum(r.get('operational_direction')=='negative' for r in valid),
                'small_or_zero':sum(r.get('operational_direction')=='small_or_zero' for r in valid)}
            summaries.append(out)
            hrows=[r for r in hepisodes if r['weight']==w and select(r)];hv=[r for r in hrows if r['history_pair_defined']]
            hout={'weight':w,'dimension':dimension,'value':value,'total_tasks':len(hrows),'history_pair_defined_tasks':len(hv),
                'undefined_tasks':len(hrows)-len(hv),'mean_V_history_yuan':mean([r['V_history_yuan'] for r in hv]),
                'positive_over1':sum(r.get('operational_direction')=='positive' for r in hv),
                'negative_below_minus1':sum(r.get('operational_direction')=='negative' for r in hv),
                'small_or_zero':sum(r.get('operational_direction')=='small_or_zero' for r in hv)}
            hstratified.append(hout)
            if dimension=='all':hsummaries.append({k:v for k,v in hout.items() if k not in ('dimension','value')})
            for stratum in ('normal_or_grid_late','other_paths'):
                rs=[r for r in pairs if select(r) and r['stratum']==stratum];vs=[r for r in rs if r['defined']]
                den=sum(r['weight_'+w] for r in vs);weight=sum(r['weight_'+w] for r in rs)
                sout={'weight':w,'dimension':dimension,'value':value,'stratum':stratum,'total_gold_paths':len(rs),'defined_gold_paths':len(vs),
                    'total_weight':weight,'defined_weight':den,'defined_overlapping_tasks':len({(r['group'],r['notice_id']) for r in vs}),
                    'weight_share_of_all_declared_tasks':weight/len(rows) if rows else None,
                    'weight_share_of_comparable_tasks':den/len(valid) if valid else None,
                    'contribution_to_comparable_task_mean_delta_V':sum(r['weight_'+w]*r['cost_delta_V'] for r in vs)/len(valid) if valid else None}
                for metric in ('cost_delta_V','cost_V_history','day_charge_V_history','E17_V_history'):
                    sout['weighted_mean_'+metric]=sum(r['weight_'+w]*r[metric] for r in vs)/den if den else None
                strata.append(sout)
    return {'paired_gold_paths':pairs,'episodes':episodes,'summary':summaries,'strata':strata,
        'history_pairs':hpairs,'history_episodes':hepisodes,'history_summary':hsummaries,'history_stratified_summary':hstratified}

def failure_record(result):
    source=result.get('source_policy',{});dep=result.get('deployment') or {};audit=dep.get('deployment_audit',{})
    checks=[]
    if not result.get('accepted',False):
        checks.append(result.get('acceptance',{}).get('failure_stage') or 'unaccepted')
        checks.extend(v for h in dep.get('hourly_evaluations',[]) for v in h.get('violations',[]))
        if audit and audit.get('cost_locks_required') and not audit.get('cost_locks_passed'):checks.append('deployment_cost_locks')
    return {'accepted':bool(result.get('accepted',False)),'failure_checks':sorted(set(checks)),
        'source_qualified':bool(result.get('source_qualification',{}).get('passed',False)),
        'source_raw_statuses':[s.get('status') for s in source.get('solver_stats',[])],
        'source_cone_gap_pu2':source.get('audit',{}).get('cone_max_absolute_gap_pu2'),
        'source_model_audit_passed':source.get('audit',{}).get('passed'),
        'deployment_accepted':audit.get('accepted',False),'max_path_cost_error':audit.get('max_abs_path_cost_error_yuan'),
        'raw_eens':audit.get('max_raw_eens_mwh'),'numerical_eens_interval':audit.get('minimum_eens_interval_mwh')}

def aggregate(here=None,protocol=None):
    here=Path(here) if here else HERE
    if protocol is None:
        protocol=read(ROOT/'runs/R6/config.json')['experiment']
    folders=sorted((here/'groups').iterdir());groups=[read(p/'summary.json') for p in folders]
    assert len(groups)==8,'All eight terminal group summaries are required'
    plans=[r for p in folders for r in read(p/'logical_plans.json')]
    paths=[r for p in folders for r in read(p/'candidate_paths.json')]
    inventory=read(here/'inventory.json');tables=compute(protocol,inventory,plans,paths)
    csvwrite(here/'logical_plans.csv',plans);csvwrite(here/'candidate_paths.csv',paths)
    for name,rows in tables.items():
        required=['V_history_yuan'] if name.startswith('history') and 'summary' not in name else ['cost_delta_V','cost_V_history'] if name in ('episodes','paired_gold_paths') else []
        csvwrite(here/(name+'.csv'),rows,required)
    hourly=[r for p in folders if (p/'hourly_actions.csv').exists() for r in csv.DictReader((p/'hourly_actions.csv').open(encoding='utf-8'))]
    csvwrite(here/'hourly_actions.csv',hourly)
    certs=[];unique=[]
    for folder in folders:
        for sid,item in read(folder/'certificates.json').items():
            result=item.get('result',{});rec=failure_record(result)
            rec.update(group=folder.name,scene=sid,accepted=bool(item.get('zero_eens_certified',False)),
                analytically_infeasible=bool(item.get('necessary_energy_check',{}).get('zero_contract_analytically_infeasible',False)))
            if not result:rec['failure_checks']=[item.get('stage','missing_result')]
            certs.append(rec)
        for p in sorted((folder/'unique_plans').glob('*.json')):
            item=read(p);rec=failure_record(item.get('result',{}));rec.update(group=folder.name,path=str(p.relative_to(here)))
            unique.append(rec)
    fa={'no_new_optimization':True,'certificates':certs,'unique_requests':unique,
        'failed_certificate_checks':dict(Counter(c for r in certs if not r['accepted'] for c in r['failure_checks'])),
        'failed_unique_plan_checks':dict(Counter(c for r in unique if not r['accepted'] for c in r['failure_checks'])),
        'logical_failure_reasons':dict(Counter(r.get('failure_reason') or 'unknown' for r in plans if not r['accepted']))}
    save(here/'failure_audit.json',fa)
    uniform=[r for r in tables['episodes'] if r['weight']=='uniform']
    hu=[r for r in tables['history_episodes'] if r['weight']=='uniform']
    validation={'tasks':len(inventory),'logical_plans':len(plans),'expected_tasks':96,'expected_logical_plans':384,
        'accepted_logical_plans':sum(r['accepted'] for r in plans),'unique_plans':sum(g['unique_plans'] for g in groups),
        'certificates':len(certs),'accepted_certificates':sum(r['accepted'] for r in certs),
        'analytically_infeasible_certificates':sum(r['analytically_infeasible'] for r in certs),
        'candidate_logical_paths':len(paths),'candidate_logical_hours':24*len(paths),'gold_paired_paths':len(tables['paired_gold_paths']),
        'all_four_accepted_tasks':sum(r['defined'] for r in uniform),'history_pair_defined_tasks':sum(r['history_pair_defined'] for r in hu),
        'all_candidate_ac_passed':all(r['ac_passed'] for r in paths) if paths else False,
        'maximum_abs_path_cost_error_yuan':max((abs(r['plan_ac_cost_error_yuan']) for r in paths),default=None),
        'max_eens_mwh':max((r['eens_mwh'] for r in paths),default=None),
        'weight_summaries':[r for r in tables['summary'] if r['dimension']=='all'],'history_summaries':tables['history_summary'],
        'failure_denominator_retained':len(inventory)==96 and len(plans)==384,'api_calls':0,
        'configuration_sha256':sha(ROOT/'runs/R6/config.json'),
        'cost_namespace':'planned_cost_yuan=deployment_saved; actual_cost_yuan=deployment_actual; source_planned_cost_yuan=source_relaxation',
        'task_contains_gen_late':'membership in predicted LLM candidate set; full-envelope always contains gen_late',
        'acceptance_filter':'logical accepted; source qualification plus deployment gate; NOT source model_audit_passed'}
    save(here/'result_counts.json',validation)
    print(json.dumps({k:validation[k] for k in ('tasks','accepted_logical_plans','accepted_certificates','all_four_accepted_tasks','history_pair_defined_tasks')},ensure_ascii=False),flush=True)
    return validation

if __name__=='__main__':aggregate()
