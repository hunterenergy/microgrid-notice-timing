"""Reusable, audited R6-2B recovery; no optimizer or implicit source acceptance.

recover_policy(profile, scenes, source_policy, *, source_id='') -> deployment

The caller must apply its frozen native-solver eligibility gate first. This
helper does NOT promote a finite/inaccurate source to an optimal source.
Construction uses current-hour PV curtailment only; audit_deployment performs
independent Ybus equation solves and never searches or changes controls.
Calls are process-safe, not designed for concurrent threads in one process.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import ast
import types
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from shared.dispatch_v3 import capacity_histories,observation_groups

_SOURCE=ROOT/'runs/R6/2B/run.py'
RECOVERY_CONFIG=json.loads((ROOT/'runs/R6/config.json').read_text(encoding='utf-8'))['recovery']
if hashlib.sha256(_SOURCE.read_bytes()).hexdigest()!=RECOVERY_CONFIG['source_sha256']:
    raise RuntimeError('Recovery source checksum mismatch')
# Preserve the verified numerical function bodies exactly, but do not import
# pandas or load the unused file-writing/batch entry points from the old runner.
# This is dependency isolation only; no equation or tolerance is transformed.
_pure_functions={'json_ready','injections','circuit','physics','recover_node','cost'}
_tree=ast.parse(_SOURCE.read_text(encoding='utf-8'),filename=str(_SOURCE))
_kept=[]
for _node in _tree.body:
    if isinstance(_node,ast.Import):
        _node.names=[a for a in _node.names if a.name!='pandas']
        if not _node.names:continue
    if isinstance(_node,(ast.FunctionDef,ast.AsyncFunctionDef)) and _node.name not in _pure_functions:continue
    if isinstance(_node,ast.If):continue  # old __main__ batch entry guard only
    _kept.append(_node)
_tree.body=_kept
core=types.ModuleType('_r6_audited_recovery_core')
core.__file__=str(_SOURCE)
exec(compile(ast.fix_missing_locations(_tree),str(_SOURCE),'exec'),core.__dict__)
TOL=deepcopy(core.TOL)
IMMUTABLE=('charge','discharge','energy','generator','q_generator','q_battery',
           'shed_critical','shed_noncritical')
SOURCE_ONLY=('success','audit','solver_stats','primary_objective','secondary_sum_cost_yuan',
    'scenario_costs','scenario_eens','objective_policy','certificate_only_cost_search',
    'certificate_finite_iterate_without_cost_optimality','numerical_refinement','cache_key',
    'internal_base_mva','saved_network_base_mva','optimization_shedding_contract')

def _digest(value):
    return hashlib.sha256(json.dumps(core.json_ready(value),sort_keys=True,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()

def _normalize(source):
    source=deepcopy(source)
    for action in source['actions'].values():
        for asset in ('grid','generator','battery'):
            action.setdefault('abs_q_'+asset,[abs(x) for x in action['q_'+asset]])
    return source

def _validate(profile,scenes,source):
    horizon=len(profile['load_mw']);ids=source['candidate_ids'];cfg=source['config']
    if not 1<=horizon<=24:raise ValueError('Expected horizon in 1..24')
    if [s['id'] for s in scenes]!=ids:raise ValueError('Candidate order must match saved policy')
    for key in ('load_mw','pv_mw','buy_price'):
        a=np.asarray(profile[key],float)
        if a.shape!=(horizon,) or not np.isfinite(a).all():raise ValueError('Invalid profile '+key)
    if set(source['actions'])!=set(ids):raise ValueError('Incomplete saved candidate actions')
    for sid in ids:
        for name in core.VARS:
            a=np.asarray(source['actions'][sid][name],float)
            if a.shape!=(horizon,) or not np.isfinite(a).all():raise ValueError('Incomplete/nonfinite controls')
    mapping=np.asarray(source['scenario_node_mapping'],int)
    if mapping.shape!=(len(ids),horizon):raise ValueError('Invalid information-node mapping')
    filtration=source['filtration']
    if filtration=='history':groups=observation_groups(scenes,cfg)[:horizon]
    elif filtration=='full_reveal':groups=[[list(range(len(ids)))] if t<2 else [[s] for s in range(len(ids))] for t in range(horizon)]
    else:raise ValueError('Unknown filtration')
    capacities=capacity_histories(scenes,cfg);nodes=source['information_nodes']
    used=set()
    for t,partition in enumerate(groups):
        for group in partition:
            node_ids={int(mapping[s,t]) for s in group}
            if len(node_ids)!=1:raise ValueError('Same available history has multiple source nodes')
            k=node_ids.pop();used.add(k);node=nodes[k]
            if node['hour']!=t or sorted(node['scenario_indices'])!=group:raise ValueError('Source node partition mismatch')
            cap=capacities[group[0]][t]
            if any(capacities[s][t]!=cap for s in group):raise ValueError('Current capacities differ in shared node')
            if (node['grid_cap'],node['generator_cap'])!=cap:raise ValueError('Node current capacities mismatch')
            reference=1 if cap[0]>0 else 6 if cap[1]>0 else None
            if node['reference_bus']!=reference or reference is None:raise ValueError('Unavailable reference source')
            expected_parent=int(mapping[group[0],t-1]) if t else -1
            if node['parent']!=expected_parent:raise ValueError('Invalid history parent')
            for s in group:
                if t and mapping[s,t-1]!=expected_parent:raise ValueError('History merge detected')
                err=max(abs(source['actions'][ids[s]][v][t]-source['actions'][ids[group[0]]][v][t]) for v in core.VARS)
                if err>1e-8:raise ValueError('Source controls violate nonanticipativity')
    if used!=set(range(len(nodes))):raise ValueError('Unused or duplicated information nodes')
    return horizon,mapping

def construct_deployment(profile,scenes,source_policy,*,source_id=''):
    """Build a new current-information policy; never mutates the source."""
    source=_normalize(source_policy);horizon,mapping=_validate(profile,scenes,source)
    cfg=source['config'];ids=source['candidate_ids'];nodes=source['information_nodes']
    controls=deepcopy(source['actions'])
    network={sid:{'P_pu':np.zeros((32,horizon)).tolist(),'Q_pu':np.zeros((32,horizon)).tolist(),
        'ell_pu':np.zeros((32,horizon)).tolist(),'v_pu2':np.zeros((33,horizon)).tolist(),
        'cone_gap_pu2':np.zeros((32,horizon)).tolist()} for sid in ids}
    records=[];before=dict(core.COUNTS)
    for k,node in enumerate(nodes):
        sid=ids[node['scenario_indices'][0]];t=node['hour']
        old={v:source['actions'][sid][v][t] for v in core.VARS}
        action,flow,record=core.recover_node(profile,node,old,cfg)
        record.update({'node':k,'hour':t,'scenario_indices':node['scenario_indices'],
            'reference_bus':node['reference_bus'],'selected_reference_p_mw':flow['reference_p'],
            'selected_reference_q_mvar':flow['reference_q'],
            'original_planned_reference_p_mw':old['grid' if node['reference_bus']==1 else 'generator']})
        records.append(record)
        for s in node['scenario_indices']:
            sid=ids[s]
            for name in core.VARS:controls[sid][name][t]=float(action[name])
            for key,value in [('P_pu',flow['P_pu']),('Q_pu',flow['Q_pu']),('ell_pu',flow['ell']),('v_pu2',flow['v']**2)]:
                for i,v in enumerate(value):network[sid][key][i][t]=float(v)
            for i in range(32):network[sid]['cone_gap_pu2'][i][t]=float(flow['ell'][i]*flow['v'][core.FROM[i]]**2-flow['P_pu'][i]**2-flow['Q_pu'][i]**2)
    metadata={k:deepcopy(source.get(k)) for k in SOURCE_ONLY}
    metadata.update({'source_id':source_id,'source_policy_sha256':_digest(source_policy),
        'source_actions_sha256':_digest(source['actions']),'source_network_sha256':_digest(source.get('network',{})),
        'original_relaxation_is_not_relabelled_exact':True,'source_native_gate_is_callers_responsibility':True})
    return {'schema_version':'R6-combined-deployment-v1','source_relaxation_metadata':metadata,
        'deployed_controls':controls,'deployment_network':network,'candidate_ids':ids,
        'information_nodes':deepcopy(nodes),'scenario_node_mapping':mapping.tolist(),
        'config':deepcopy(cfg),'initial_mwh':source['initial_mwh'],'filtration':source['filtration'],
        'node_recovery':records,'construction_all_nodes_accepted':all(r['status'] in ('unchanged','recovered') for r in records),
        'counts':{k:core.COUNTS[k]-before[k] for k in core.COUNTS},
        'helper_dependency_sha256':RECOVERY_CONFIG['source_sha256'],'global_optimality_claim':False}

def audit_deployment(profile,scenes,deployment,source_policy):
    """Evaluate saved controls only. No curtailment/optimization/search call."""
    source=_normalize(source_policy);horizon,mapping=_validate(profile,scenes,source)
    cfg=deployment['config'];ids=deployment['candidate_ids'];nodes=deployment['information_nodes']
    before=dict(core.COUNTS);paths=[];hourly=[];na_error=0.;network_na=0.;immutable_error=0.
    max_p=max_q=max_v=max_balance=max_soc=max_terminal=0.
    for s,sid in enumerate(ids):
        a=deployment['deployed_controls'][sid];prior=deployment['initial_mwh'];socerr=0.;correction=0.;passed=True
        for t in range(horizon):
            k=int(mapping[s,t]);node=nodes[k];aa={v:a[v][t] for v in core.VARS}
            flow=core.circuit(profile,node,aa,independent=True)
            violations,margins=core.physics(profile,node,aa,flow,cfg)
            ref='grid' if node['reference_bus']==1 else 'generator'
            pe=flow['reference_p']-aa[ref];qe=flow['reference_q']-aa['q_'+ref]
            savedv=np.sqrt(np.asarray(deployment['deployment_network'][sid]['v_pu2'])[:,t])
            ve=float(np.max(np.abs(flow['v']-savedv)))
            if max(abs(pe),abs(qe))>TOL['planned_ac_reference_pq_mw_mvar']:violations.append('saved_AC_reference_PQ')
            if ve>TOL['planned_ac_voltage_pu']:violations.append('saved_AC_voltage')
            rate=profile['buy_price'][t] if ref=='grid' else cfg['generator_cost'];correction+=pe*rate
            socerr=max(socerr,abs(aa['energy']-(prior+cfg['eta']*aa['charge']-aa['discharge']/cfg['eta'])));prior=aa['energy']
            immutable_error=max(immutable_error,max(abs(aa[v]-source['actions'][sid][v][t]) for v in IMMUTABLE))
            shared_id=ids[node['scenario_indices'][0]]
            na_error=max(na_error,max(abs(aa[v]-deployment['deployed_controls'][shared_id][v][t]) for v in core.VARS))
            for name in deployment['deployment_network'][sid]:
                network_na=max(network_na,float(np.max(np.abs(np.asarray(deployment['deployment_network'][sid][name])[:,t]-np.asarray(deployment['deployment_network'][shared_id][name])[:,t]))))
            max_p=max(max_p,abs(pe));max_q=max(max_q,abs(qe));max_v=max(max_v,ve);max_balance=max(max_balance,flow['residual'])
            passed=passed and not violations
            hourly.append({'scene_id':sid,'hour':t,'node':k,'accepted':not violations,'violations':violations,
                'curtail_delta_mw':aa['curtail']-source['actions'][sid]['curtail'][t],
                'actual_ref_p_mw':flow['reference_p'],'actual_ref_q_mvar':flow['reference_q'],
                'saved_ref_p_error_mw':pe,'saved_ref_q_error_mvar':qe,'saved_v_error_pu':ve,
                'balance_mva':flow['residual'],'vmin':float(flow['v'].min()),'vmax':float(flow['v'].max()),
                'actual_loss_mw':flow['loss_p'],'actual_loss_mvar':flow['loss_q'],'margins':margins})
        planned=core.cost(profile,a,cfg);original=core.cost(profile,source['actions'][sid],cfg)
        eens=float(sum(a['shed_critical'])+sum(a['shed_noncritical']))
        terminal=abs(a['energy'][-1]-deployment['initial_mwh']);max_soc=max(max_soc,socerr);max_terminal=max(max_terminal,terminal)
        passed=bool(passed and abs(correction)<=TOL['path_total_cost_error_yuan'] and
            socerr<=TOL['network_balance_mw_mvar'] and terminal<=TOL['network_balance_mw_mvar'] and eens<=TOL['eens_contract_mwh'])
        paths.append({'scene_id':sid,'accepted':passed,'source_planned_cost_yuan':original,
            'deployed_saved_cost_yuan':planned,'actual_cost_yuan':planned+correction,
            'closure_error_yuan':correction,'change_from_source_planned_yuan':planned+correction-original,
            'eens_mwh':eens,'soc_residual_mwh':socerr,'terminal_energy_error_mwh':terminal,
            'added_curtailment_mwh':float(sum(a['curtail'])-sum(source['actions'][sid]['curtail']))})
    actuals={p['scene_id']:p['actual_cost_yuan'] for p in paths};worst=max(actuals.values());total=sum(actuals.values())
    first=source.get('primary_objective');second=source.get('secondary_sum_cost_yuan')
    first_change=worst-float(first) if first is not None and np.isfinite(first) else None
    second_change=total-float(second) if second is not None and np.isfinite(second) else None
    locks_passed=bool(first_change is not None and second_change is not None and
        first_change<=TOL['cost_lock_yuan'] and second_change<=TOL['cost_lock_yuan'])
    certificate=bool(source.get('certificate_only_cost_search',False))
    physical=bool(deployment['construction_all_nodes_accepted'] and all(p['accepted'] for p in paths)
        and na_error<=1e-8 and network_na<=1e-8 and immutable_error==0.)
    actual_costs={'by_scenario':actuals,'worst':worst,'sum':total,
        'first_source_primal_reference_yuan':first,'second_source_primal_reference_yuan':second,
        'first_reference_change':first_change,'second_reference_change':second_change,
        'external_lock_yuan':TOL['cost_lock_yuan'],'locks_passed':locks_passed,
        'locks_required_for_acceptance':not certificate,'reference_comparison_is_not_optimality_proof':True}
    audit={'accepted':bool(physical and (certificate or locks_passed)),
        'physical_accepted':physical,'all_candidate_paths_accepted':all(p['accepted'] for p in paths),
        'construction_all_nodes_accepted':deployment['construction_all_nodes_accepted'],
        'source_eligibility_not_checked_here':True,'certificate_only':certificate,
        'cost_locks_passed':locks_passed,'cost_locks_required':not certificate,
        'nonanticipativity_error':na_error,'network_nonanticipativity_error':network_na,
        'immutable_controls_max_change':immutable_error,'max_source_p_error_mw':max_p,
        'max_source_q_error_mvar':max_q,'max_voltage_error_pu':max_v,'max_balance_mva':max_balance,
        'max_soc_error_mwh':max_soc,'max_terminal_energy_error_mwh':max_terminal,
        'max_abs_path_cost_error_yuan':max(abs(p['closure_error_yuan']) for p in paths),
        'max_raw_eens_mwh':max(p['eens_mwh'] for p in paths),
        'minimum_eens_interval_mwh':[0,TOL['eens_contract_mwh']] if certificate and physical else None,
        'tolerances':deepcopy(TOL),'evaluation':'saved_controls_only; rectangular_Ybus; no recovery/optimization'}
    return {'deployment_audit':audit,'actual_costs':actual_costs,'path_evaluations':paths,
        'hourly_evaluations':hourly,'evaluation_counts':{k:core.COUNTS[k]-before[k] for k in core.COUNTS}}

def recover_policy(profile,scenes,source_policy,*,source_id=''):
    before=dict(core.COUNTS)
    result=construct_deployment(profile,scenes,source_policy,source_id=source_id)
    # Reparse the serialized representation: audit consumes the exact persistable
    # deployment and cannot depend on private construction objects.
    result=json.loads(json.dumps(core.json_ready(result),allow_nan=False))
    audit=audit_deployment(profile,scenes,result,source_policy)
    result.update(audit)
    result['counts']={k:core.COUNTS[k]-before[k] for k in core.COUNTS}
    forbidden={'audit','actions','network','scenario_costs','primary_objective','secondary_sum_cost_yuan'}
    assert not forbidden.intersection(result), 'Source metadata leaked into deployment namespace'
    return core.json_ready(result)
