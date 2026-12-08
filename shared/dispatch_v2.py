"""R2 objectives on unchanged R1 physical constraints; no API calls.

Classical minimax regret and lexicographic reliability, not novel algorithms.
See ICPS 2017 doi:10.1109/ICPS.2017.7945103 and Energy 2022
doi:10.1016/j.energy.2021.121840 for prior microgrid regret formulations.
"""
from copy import deepcopy
import hashlib,json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix,vstack
from shared.dispatch import DEFAULT_CONFIG,VARS

EENS_TOL=1e-7
COST_TOL=1e-6
HIGHS_OPTIONS={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}
_CACHE={}

def _hash(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def _lp(profile,scenes,initial=1.,reveal=2,fixed_prefix=None,config=None,
        normalized_baselines=None,eens_caps=None,offsets=None,minimize_eens=False):
    cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    offsets=offsets or {};normalized_baselines=normalized_baselines or {}
    key=_hash([profile,scenes,initial,reveal,fixed_prefix,cfg,normalized_baselines,eens_caps,offsets,minimize_eens])
    if key in _CACHE:return deepcopy(_CACHE[key])
    if minimize_eens and len(scenes)!=1:raise ValueError('Minimum-EENS oracle requires exactly one scene')
    if not scenes or len({s['id'] for s in scenes})!=len(scenes):raise ValueError('Empty or duplicate scenes')
    load=np.asarray(profile['load_mw']);pv=np.asarray(profile['pv_mw']);price=np.asarray(profile['buy_price'])
    assert all(x.shape==(24,) and np.all(np.isfinite(x)) and min(x)>=0 for x in [load,pv,price])
    assert cfg['energy_min']<=initial<=cfg['energy_max']
    block=24*len(VARS);z=len(scenes)*block;n=z+1
    def ix(s,v,t):return s*block+VARS.index(v)*24+t
    bounds=[None]*n;er=[];ec=[];ev=[];eb=[];ur=[];uc=[];uv=[];ub=[];costs=[];eens=[]
    def eq(items,b):
        for k,v in items:er.append(len(eb));ec.append(k);ev.append(v)
        eb.append(b)
    def le(items,b):
        for k,v in items:ur.append(len(ub));uc.append(k);uv.append(v)
        ub.append(b)
    for s,scene in enumerate(scenes):
        cap={'grid':np.full(24,cfg['grid_cap']),'generator':np.full(24,cfg['generator_cap'])}
        for e in scene['events']:
            assert e['asset'] in cap and reveal<=e['start']<e['end']<=24 and e['cap_mw']>=0
            cap[e['asset']][e['start']:e['end']]=np.minimum(cap[e['asset']][e['start']:e['end']],e['cap_mw'])
        cost=np.zeros(n);shedding=np.zeros(n)
        for t in range(24):
            bd={'grid':(0,cap['grid'][t]),'generator':(0,cap['generator'][t]),
                'charge':(0,cfg['battery_power']),'discharge':(0,cfg['battery_power']),
                'energy':(cfg['energy_min'],cfg['energy_max']),'curtail':(0,pv[t]),
                'shed_critical':(0,load[t]*cfg['critical_fraction']),
                'shed_noncritical':(0,load[t]*(1-cfg['critical_fraction']))}
            for v in VARS:
                bounds[ix(s,v,t)]=bd[v]
                if fixed_prefix is not None and t<reveal:
                    value=float(fixed_prefix[v][t]);lo,hi=bd[v]
                    if value<lo-1e-6 or value>hi+1e-6:raise ValueError('Bad executed prefix')
                    bounds[ix(s,v,t)]=(max(lo,min(hi,value)),)*2
            eq([(ix(s,'grid',t),1),(ix(s,'generator',t),1),(ix(s,'discharge',t),1),
                (ix(s,'charge',t),-1),(ix(s,'curtail',t),-1),
                (ix(s,'shed_critical',t),1),(ix(s,'shed_noncritical',t),1)],float(load[t]-pv[t]))
            item=[(ix(s,'energy',t),1),(ix(s,'charge',t),-cfg['eta']),(ix(s,'discharge',t),1/cfg['eta'])]
            if t:item.append((ix(s,'energy',t-1),-1))
            eq(item,initial if t==0 else 0)
            for v,val in [('grid',price[t]),('generator',cfg['generator_cost']),
                          ('charge',cfg['battery_cost']*cfg['eta']),('discharge',cfg['battery_cost']/cfg['eta']),
                          ('shed_critical',cfg['critical_voll']),('shed_noncritical',cfg['noncritical_voll'])]:
                cost[ix(s,v,t)]=val
            for v in ['shed_critical','shed_noncritical']:shedding[ix(s,v,t)]=1
        eq([(ix(s,'energy',23),1)],initial)
        if s:
            for v in VARS:
                for t in range(reveal):eq([(ix(s,v,t),1),(ix(0,v,t),-1)],0)
        # For regret, normalized_baselines are the native (no offset) oracle costs.
        # Scene constants cancel *algebraically*, avoiding floating cancellation
        # that might choose another member of a degenerate optimal-prefix face.
        rhs=normalized_baselines[scene['id']] if scene['id'] in normalized_baselines else -offsets.get(scene['id'],0.)
        le([(int(i),float(cost[i])) for i in np.flatnonzero(cost)]+[(z,-1)],rhs)
        if eens_caps is not None:
            le([(int(i),1.) for i in np.flatnonzero(shedding)],eens_caps[scene['id']])
        costs.append(cost);eens.append(shedding)
    bounds[z]=(0,None)
    ae=coo_matrix((ev,(er,ec)),shape=(len(eb),n)).tocsr()
    au=coo_matrix((uv,(ur,uc)),shape=(len(ub),n)).tocsr()
    first_obj=eens[0] if minimize_eens else np.eye(1,n,z)[0]
    one=linprog(first_obj,A_ub=au,b_ub=ub,A_eq=ae,b_eq=eb,bounds=bounds,method='highs',options=HIGHS_OPTIONS)
    if not one.success:
        return {'success':False,'status':one.status,'message':one.message,'cache_key':key}
    if minimize_eens:
        au2=vstack([au,coo_matrix(eens[0][None,:])]).tocsr();ub2=ub+[float(one.fun)+EENS_TOL]
    else:
        au2=au;ub2=ub;bounds[z]=(0,float(one.fun)+COST_TOL)
    two=linprog(np.sum(costs,axis=0),A_ub=au2,b_ub=ub2,A_eq=ae,b_eq=eb,bounds=bounds,method='highs',options=HIGHS_OPTIONS)
    if not two.success:return {'success':False,'status':two.status,'message':two.message,'stage':'tie_break','cache_key':key}
    x=two.x
    actions={scene['id']:{v:x[[ix(s,v,t) for t in range(24)]].tolist() for v in VARS} for s,scene in enumerate(scenes)}
    prefix={v:actions[scenes[0]['id']][v][:reveal] for v in VARS}
    residual=float(max(abs(ae@x-np.asarray(eb))))
    ineq=float(max(0,max(au2@x-np.asarray(ub2))))
    sim=max(float(max(np.minimum(a['charge'],a['discharge']))) for a in actions.values())
    pdiff=max(abs(actions[s['id']][v][t]-prefix[v][t]) for s in scenes for v in VARS for t in range(reveal)) if reveal else 0.
    terminal=max(abs(a['energy'][-1]-initial) for a in actions.values())
    audit={'max_equality_residual':residual,'max_inequality_violation':ineq,
           'max_simultaneous_charge_discharge_mw':sim,'max_prefix_difference':pdiff,'terminal_soc_error':terminal}
    audit['passed']=max(audit.values())<1e-5
    if not audit['passed']:raise RuntimeError('R2 audit failure '+str(audit))
    native={s['id']:float(cc@x) for s,cc in zip(scenes,costs)}
    result={'success':True,'objective':float(one.fun),'actions':actions,'prefix':prefix,'audit':audit,
            'scenario_costs_native':native,'scenario_costs':{k:v+offsets.get(k,0.) for k,v in native.items()},
            'scenario_eens':{s['id']:float(ee@x) for s,ee in zip(scenes,eens)},
            'initial_mwh':initial,'reveal_hour':reveal,'config':cfg,'offsets':offsets,'cache_key':key}
    if minimize_eens:result['minimum_eens']=float(one.fun)
    _CACHE[key]=result
    return deepcopy(result)

def cost_oracle(profile,scene,initial_mwh,reveal_hour=2,config=None):
    return _lp(profile,[scene],initial_mwh,reveal_hour,config=config)

def reliability_oracle(profile,scene,initial_mwh,reveal_hour=2,config=None,fixed_prefix=None,eens_cap=None):
    caps=None if eens_cap is None else {scene['id']:eens_cap}
    return _lp(profile,[scene],initial_mwh,reveal_hour,fixed_prefix=fixed_prefix,config=config,minimize_eens=True,eens_caps=caps)

def plan_policy(profile,scenes,initial_mwh=1.,reveal_hour=2,objective='absolute',reliability=False,offsets=None,config=None):
    if objective not in ['absolute','regret']:raise ValueError('Unknown objective')
    oracles={s['id']:(reliability_oracle(profile,s,initial_mwh,reveal_hour,config) if reliability else
                      cost_oracle(profile,s,initial_mwh,reveal_hour,config)) for s in scenes}
    if not all(o['success'] for o in oracles.values()):raise RuntimeError('Single scene oracle infeasible')
    bases={k:v['scenario_costs_native'][k] for k,v in oracles.items()} if objective=='regret' else None
    caps={k:v['minimum_eens']+EENS_TOL for k,v in oracles.items()} if reliability else None
    plan=_lp(profile,scenes,initial_mwh,reveal_hour,config=config,normalized_baselines=bases,eens_caps=caps,offsets=offsets)
    plan.update(objective_kind=objective,reliability=reliability,eens_caps=caps,
                oracle_native_costs={k:v['scenario_costs_native'][k] for k,v in oracles.items()},
                oracle_eens={k:v['scenario_eens'][k] for k,v in oracles.items()})
    return plan

def evaluate_policy_v2(profile,plan,true_scene):
    if not plan['success']:return {'success':False,'message':plan['message']}
    initial=plan['initial_mwh'];reveal=plan['reveal_hour'];cfg=plan['config'];sid=true_scene['id']
    cap=(plan['eens_caps'].get(sid) if plan['reliability'] else None)
    recourse_reliable=reliability_oracle(profile,true_scene,initial,reveal,cfg,plan['prefix'],cap)
    actual=(recourse_reliable if plan['reliability'] else
            _lp(profile,[true_scene],initial,reveal,plan['prefix'],cfg))
    if not actual['success']:
        raise RuntimeError('Fixed-prefix recourse failed: '+actual['message'])
    a=actual['actions'][sid];cost=actual['scenario_costs_native'][sid]
    full_cost=cost_oracle(profile,true_scene,initial,reveal,cfg)
    full_reliable=reliability_oracle(profile,true_scene,initial,reveal,cfg)
    crit=sum(a['shed_critical']);non=sum(a['shed_noncritical'])
    return {'success':True,'total_cost':cost,'constant_offset':plan['offsets'].get(sid,0.),
            'cost_with_offset':cost+plan['offsets'].get(sid,0.),
            'operating_cost':cost-crit*cfg['critical_voll']-non*cfg['noncritical_voll'],
            'regret_vs_cost_oracle':cost-full_cost['scenario_costs_native'][sid],
            'regret_vs_reliable_oracle':cost-full_reliable['scenario_costs_native'][sid],
            'critical_eens_mwh':crit,'noncritical_eens_mwh':non,'eens_mwh':crit+non,
            'minimum_eens_after_prefix':recourse_reliable['minimum_eens'],
            'independent_minimum_eens':full_reliable['minimum_eens'],
            'precharge_mwh':sum(plan['prefix']['charge']),
            'prefix_end_energy_mwh':plan['prefix']['energy'][-1] if reveal else initial,
            'execution_contract':'minimum_eens_then_cost' if plan['reliability'] else 'minimum_cost',
            'audit':actual['audit'],'actions':a}
