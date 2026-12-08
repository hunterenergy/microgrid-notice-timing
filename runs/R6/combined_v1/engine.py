"""C wrapper: original A model, numerical filter, separately audited deployment.

The old shared module is loaded into an isolated module object. No historical
file is edited and original solver statuses/audits are never relabelled.
"""
from pathlib import Path
from copy import deepcopy
import hashlib, importlib.util, json, sys, traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('r6_combined_source_model',ROOT/'shared/network_dispatch_regularized.py')
nd=importlib.util.module_from_spec(spec);spec.loader.exec_module(nd)
PROTOCOL=json.loads((ROOT/'runs/R6/config.json').read_text(encoding='utf-8'))['method']
assert hashlib.sha256((ROOT/'shared/network_dispatch_regularized.py').read_bytes()).hexdigest()==PROTOCOL['source_solver_sha256']
_original_stage=nd._solve_stage

def native_gate(stats):
    reasons=[]
    if stats.get('status') not in ['optimal','optimal_inaccurate']:reasons.append('unsupported_solver_status')
    for key in ['res_primal','res_dual']:
        value=stats.get(key)
        if not isinstance(value,(int,float)) or not np.isfinite(value) or value<0 or value>1e-8:reasons.append(key)
    gap=stats.get('gap_abs_original_units')
    if not isinstance(gap,(int,float)) or not np.isfinite(gap) or gap<0 or gap>.01:reasons.append('gap_original_yuan')
    return {'passed':not reasons,'reasons':reasons,'strict_status':stats.get('status')=='optimal'}

def combined_stage(objective,constraints,label,feasibility_override=None):
    strict,stats=_original_stage(objective,constraints,label,feasibility_override)
    if label=='certificate_cost_search':
        stats['combined_numerical_filter']='certificate finite existence only; physical acceptance required'
        return strict,stats  # old implementation independently extracts finite inaccurate certificates
    gate=native_gate(stats);stats['combined_numerical_filter']=gate
    # Extract finite accepted-status iterates first, so the unchanged strict
    # status + physical-failure refinement trigger can inspect the whole point.
    # The FINAL source is then filtered on every layer's native values below;
    # this extraction flag is never a deployment acceptance decision.
    objective=stats.get('objective_solver_units')
    extract=bool(stats.get('status') in ['optimal','optimal_inaccurate'] and
                 isinstance(objective,(int,float)) and np.isfinite(objective))
    stats['combined_finite_extraction_only']=extract
    return extract,stats

nd._solve_stage=combined_stage
_CACHE={}

def finite_source(point):
    try:
        return bool(point['success'] and all(np.isfinite(v).all() for a in point['actions'].values() for v in a.values()) and
                    all(np.isfinite(v).all() for a in point['network'].values() for v in a.values()))
    except (KeyError,TypeError,ValueError):return False

def source_qualification(point,certificate):
    finite=finite_source(point)
    stats=point.get('solver_stats',[])
    gates=[native_gate(s) for s in stats]
    if certificate:
        passed=finite and bool(stats) and all(s.get('status') in ['optimal','optimal_inaccurate'] for s in stats)
    else:passed=finite and bool(stats) and all(g['passed'] for g in gates)
    return {'passed':bool(passed),'finite_actions_and_network':finite,'certificate_only':certificate,
            'layer_gates':gates,'statuses':[s.get('status') for s in stats],
            'numerical_filter_not_dual_certificate':True}

def solve(profile,scenes,initial=.5,filtration='history',config=None,certificate=False,source_id=''):
    from recovery import recover_policy
    cfg=dict(nd.DEFAULT_CONFIG);cfg.update(config or {});cfg['R6_variant']='A'
    key=nd._hash([profile,scenes,initial,filtration,cfg,certificate,PROTOCOL])
    if key in _CACHE:
        result=deepcopy(_CACHE[key]);result['cache_reused']=True;return result
    point=nd._audited_optimize(profile,scenes,initial,filtration,cfg,
        eens_caps={s['id']:0.0 for s in scenes},certificate_only=certificate)
    qualification=source_qualification(point,certificate)
    result={'accepted':False,'source_id':source_id,'cache_key':key,'cache_reused':False,
        'source_policy':point,'source_qualification':qualification,'deployment':None,
        'acceptance':{'passed':False,'failure_stage':'source_numerical_filter'},
        'certificate_only':certificate,'contains_gen_late':any(s['id']=='gen_late' for s in scenes),
        'global_AC_or_strict_optimality_claim':False}
    if qualification['passed']:
        try:deployed=recover_policy(profile,scenes,point,source_id=source_id)
        except Exception as error:
            result['acceptance']={'passed':False,'failure_stage':'deployment_implementation_exception'}
            result['error']=repr(error);result['traceback']=traceback.format_exc()
            _CACHE[key]=deepcopy(result)
            return result
        result['deployment']=deployed
        result['accepted']=bool(deployed['deployment_audit']['accepted'])
        result['acceptance']={'passed':result['accepted'],'failure_stage':None if result['accepted'] else 'deployment_audit',
            'source_relaxation_reclassified_exact':False,'certificate_only':certificate}
        if certificate:
            raw=[x['eens_mwh'] for x in deployed['path_evaluations']]
            result['certificate_eens_raw_mwh']=raw
            result['minimum_eens_numerical_interval_mwh']=[0.0,1e-7] if result['accepted'] else None
    _CACHE[key]=deepcopy(result)
    return result
