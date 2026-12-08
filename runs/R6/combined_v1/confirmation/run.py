"""Network experiment workers; use reproduce.py for command-line execution."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,csv,hashlib,importlib.util,json,math,sys,time,traceback
ROOT=Path(__file__).resolve().parents[4];HERE=Path(__file__).resolve().parent
COMBINED=HERE.parent;SOURCE=ROOT/'runs/R6/confirmation'
SEMANTIC_CACHE=ROOT/'shared/semantic_cache_independent.json'
sys.path.insert(0,str(COMBINED));sys.path.insert(0,str(ROOT))
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def safe(x):
    if isinstance(x,float) and not math.isfinite(x):return str(x)
    if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
    if isinstance(x,list):return [safe(v) for v in x]
    return x
def save(p,x):p.write_text(json.dumps(safe(x),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:20]
def csvwrite(p,rows):
    if not rows:return
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def inputs():
    protocol=read(ROOT/'runs/R6/config.json')['experiment']
    profiles=read(SOURCE/'profiles.json');scenes=read(ROOT/'shared/scenes.json')
    semantic=read(SEMANTIC_CACHE);notices=read(ROOT/'runs/R2/independent_text/notices.json')
    if not isinstance(semantic,dict) or set(semantic)!={n['id'] for n in notices}:
        raise ValueError('Semantic cache must contain one result per notice ID')
    directory={s['id'] for s in scenes}
    for notice in notices:
        item=semantic[notice['id']]
        ids=item.get('plausible') if isinstance(item,dict) else None
        allowed=set(notice['candidates']) & directory
        if (not isinstance(ids,list) or not ids or not all(isinstance(x,str) for x in ids)
                or len(ids)!=len(set(ids)) or not set(ids)<=allowed or item.get('id')!=notice['id']):
            raise ValueError('Empty, duplicate, or invalid candidates for '+notice['id'])
    return protocol,profiles,scenes,semantic,notices

def analytic_checks(profile,scene,e0,cfg):
    p=ROOT/'runs/R6/combined_v1/energy_check.py'
    spec=importlib.util.spec_from_file_location('r6_energy_necessary_audit',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    checks=[]
    for event in scene['events']:
        if event['asset']=='grid' and event['cap_mw']==0:
            checks.append(mod.check_island_window(profile,e0,event['start'],event['end'],cfg))
    return {'checks':checks,'zero_contract_analytically_infeasible':any(c['necessary_condition_failed'] for c in checks),
            'optimistic_necessary_bound_only':True,'does_not_change_optimizer_or_contract':True}

def worker(profile,e0):
    import engine
    from recovery import core
    nd=engine.nd
    for cache in [engine._CACHE,nd._CACHE,nd._ORACLES,nd._CHECKED_CACHE]:cache.clear()
    for k in nd.COUNTS:nd.COUNTS[k]=0
    for k in core.COUNTS:core.COUNTS[k]=0
    protocol,_,scenes,sem,_=inputs();cfg=protocol['config'];byid={s['id']:s for s in scenes}
    group=profile['id']+'__E'+str(e0).replace('.','p');out=HERE/'groups'/group;out.mkdir(parents=True,exist_ok=False)
    plans_dir=out/'unique_plans';plans_dir.mkdir();certs={};rows=[];paths=[];hours=[];cache={};start=time.perf_counter()
    for s in scenes:
        evidence=analytic_checks(profile,s,e0,cfg)
        try:
            result=engine.solve(profile,[s],e0,'full_reveal',cfg,True,group+'|cert|'+s['id'])
            if result['accepted'] and evidence['zero_contract_analytically_infeasible']:
                raise AssertionError('Accepted deployment conflicts with independent necessary energy bound')
            certs[s['id']]={'success':result['source_qualification']['passed'],'zero_eens_certified':result['accepted'],
                'stage':result['acceptance']['failure_stage'],'result':result,'necessary_energy_check':evidence}
        except Exception as error:
            certs[s['id']]={'success':False,'zero_eens_certified':False,'stage':'implementation_exception','error':repr(error),
                'traceback':traceback.format_exc(),'necessary_energy_check':evidence}
        save(out/'certificates.json',certs)
    for nid in protocol['notice_ids']:
        for info in protocol['information_sets']:
            ids=sem[nid]['plausible'] if info=='llm_set' else [s['id'] for s in scenes]
            candidates=[byid[s] for s in ids]
            for filt in protocol['filtrations']:
                key=digest([ids,filt]);pid=group+'|'+nid+'|'+info+'|'+filt
                if key not in cache:
                    blocked=[sid for sid in ids if not certs[sid]['zero_eens_certified']]
                    if blocked:
                        analytic=[sid for sid in blocked if certs[sid]['necessary_energy_check']['zero_contract_analytically_infeasible']]
                        result={'accepted':False,'source_qualification':{'passed':False},'deployment':None,
                            'acceptance':{'failure_stage':'analytic_zero_contract_infeasible' if analytic else 'uncertified_zero_eens'},
                            'blocked_certificates':blocked,'analytically_infeasible_candidates':analytic}
                    else:
                        try:result=engine.solve(profile,candidates,e0,filt,cfg,False,pid)
                        except Exception as error:result={'accepted':False,'deployment':None,'error':repr(error),'traceback':traceback.format_exc(),
                            'source_qualification':{'passed':False},'acceptance':{'failure_stage':'implementation_exception'}}
                    save(plans_dir/(key+'.json'),{'profile':profile,'initial_mwh':e0,'candidate_ids':ids,'filtration':filt,
                        'result':result,'accepted':result['accepted'],'failure_reason':result['acceptance']['failure_stage']})
                    cache[key]=result
                result=cache[key];dep=result.get('deployment') or {};source=result.get('source_policy',{});valid=result['accepted']
                qualification=result.get('source_qualification',{});reason=result['acceptance']['failure_stage'] or ''
                rows.append({'plan_id':pid,'group':group,'date':profile['date'],'profile_id':profile['id'],'initial_mwh':e0,'notice_id':nid,
                    'information_set':info,'filtration':filt,'candidate_count':len(ids),'contains_gen_late':'gen_late' in ids,
                    'accepted':valid,'source_qualified':qualification.get('passed',False),'solver_success':qualification.get('passed',False),
                    'raw_statuses':'|'.join(s['status'] for s in source.get('solver_stats',[])),
                    'model_audit_passed':source.get('audit',{}).get('passed',False),'source_cone_gap_pu2':source.get('audit',{}).get('cone_max_absolute_gap_pu2'),
                    'deployment_accepted':dep.get('deployment_audit',{}).get('accepted',False),
                    'all_candidate_ac_passed':dep.get('deployment_audit',{}).get('all_candidate_paths_accepted',False),
                    'failure_reason':reason,'unique_plan_file':str((plans_dir/(key+'.json')).relative_to(HERE)),
                    'refinement_attempted':source.get('numerical_refinement',{}).get('attempted',False)})
                for evaluation in dep.get('path_evaluations',[]):
                    sid=evaluation['scene_id'];action=dep['deployed_controls'][sid]
                    hs=[h for h in dep['hourly_evaluations'] if h['scene_id']==sid];assert len(hs)==24
                    network=dep['deployment_network'][sid]
                    imax=max(max(r) for r in network['ell_pu'])**.5*nd.BASE/(3**.5*12.66)*1000
                    path={'plan_id':pid,'group':group,'date':profile['date'],'initial_mwh':e0,'notice_id':nid,'information_set':info,
                        'filtration':filt,'scene_id':sid,'contains_gen_late':'gen_late' in ids,'plan_accepted':valid,'ac_passed':evaluation['accepted'],
                        'planned_cost_yuan':evaluation['deployed_saved_cost_yuan'],'actual_cost_yuan':evaluation['actual_cost_yuan'],
                        'source_planned_cost_yuan':evaluation['source_planned_cost_yuan'],'plan_ac_cost_error_yuan':evaluation['closure_error_yuan'],
                        'eens_mwh':evaluation['eens_mwh'],'critical_eens_mwh':sum(action['shed_critical']),
                        'active_loss_mwh':sum(h['actual_loss_mw'] for h in hs),'reactive_loss_mvarh':sum(h['actual_loss_mvar'] for h in hs),
                        'vmin_pu':min(h['vmin'] for h in hs),'vmax_pu':max(h['vmax'] for h in hs),'max_current_a':imax,
                        'charge_02_18_mwh':sum(action['charge'][2:18]),'discharge_02_18_mwh':sum(action['discharge'][2:18]),
                        'charge_06_18_mwh':sum(action['charge'][6:18]),'discharge_06_18_mwh':sum(action['discharge'][6:18]),
                        'charge_08_18_mwh':sum(action['charge'][8:18]),'E17_end18_mwh':action['energy'][17],'E_at17_mwh':action['energy'][16]}
                    paths.append(path)
                    for h in hs:
                        t=h['hour'];node=dep['information_nodes'][h['node']]
                        hours.append({'plan_id':pid,'date':profile['date'],'initial_mwh':e0,'notice_id':nid,'information_set':info,
                            'filtration':filt,'scene_id':sid,'hour':t,'plan_accepted':valid,'contains_gen_late':'gen_late' in ids,
                            **{name:values[t] for name,values in action.items()},'reference_bus':node['reference_bus'],
                            'actual_reference_p_mw':h['actual_ref_p_mw'],'actual_reference_q_mvar':h['actual_ref_q_mvar'],
                            'actual_active_loss_mw':h['actual_loss_mw'],'actual_reactive_loss_mvar':h['actual_loss_mvar'],
                            'vmin_pu':h['vmin'],'vmax_pu':h['vmax'],'curtail_delta_mw':h['curtail_delta_mw']})
                save(out/'logical_plans.json',rows);save(out/'candidate_paths.json',paths)
    csvwrite(out/'hourly_actions.csv',hours)
    summary={'group':group,'date':profile['date'],'initial_mwh':e0,'logical_plans':len(rows),'unique_plans':len(cache),
        'accepted_logical_plans':sum(r['accepted'] for r in rows),'certificates':len(certs),
        'accepted_certificates':sum(c['zero_eens_certified'] for c in certs.values()),
        'analytically_infeasible_certificates':sum(c['necessary_energy_check']['zero_contract_analytically_infeasible'] for c in certs.values()),
        'counts':nd.COUNTS.copy(),'deployment_counts':core.COUNTS.copy(),'wall_seconds':time.perf_counter()-start}
    save(out/'summary.json',summary);return summary

def record_group_exception(profile,e0,error):
    protocol,_,scenes,sem,_=inputs();group=profile['id']+'__E'+str(e0).replace('.','p');out=HERE/'groups'/group;out.mkdir(parents=True,exist_ok=True)
    certs=read(out/'certificates.json') if (out/'certificates.json').exists() else {}
    for s in scenes:certs.setdefault(s['id'],{'success':False,'zero_eens_certified':False,'stage':'group_exception','error':error})
    rows=read(out/'logical_plans.json') if (out/'logical_plans.json').exists() else [];known={r['plan_id'] for r in rows}
    for nid in protocol['notice_ids']:
        for info in protocol['information_sets']:
            for filt in protocol['filtrations']:
                pid=group+'|'+nid+'|'+info+'|'+filt
                if pid not in known:rows.append({'plan_id':pid,'group':group,'date':profile['date'],'profile_id':profile['id'],'initial_mwh':e0,
                    'notice_id':nid,'information_set':info,'filtration':filt,'accepted':False,'failure_reason':'group_exception: '+error,
                    'solver_success':False,'model_audit_passed':False,'all_candidate_ac_passed':False,'unique_plan_file':None})
    save(out/'certificates.json',certs);save(out/'logical_plans.json',rows)
    if not (out/'candidate_paths.json').exists():save(out/'candidate_paths.json',[])
    summary={'group':group,'date':profile['date'],'initial_mwh':e0,'logical_plans':48,'unique_plans':len(list((out/'unique_plans').glob('*.json'))),
        'accepted_logical_plans':sum(r['accepted'] for r in rows),'certificates':8,
        'accepted_certificates':sum(c['zero_eens_certified'] for c in certs.values()),'group_exception':error}
    save(out/'summary.json',summary);return summary
