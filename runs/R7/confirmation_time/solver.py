"""R7 local fork: hourly observation plus externally confirmed scene identity.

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
from shared import dispatch_v2 as v2

EENS_TOL=1e-7
COST_TOL=1e-6
HIGHS_OPTIONS={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}
_CACHE={}

def capacity_histories(scenes,config):
    paths=[]
    for scene in scenes:
        grid=[config['grid_cap']]*24;gen=[config['generator_cap']]*24
        for event in scene['events']:
            target=grid if event['asset']=='grid' else gen
            for t in range(event['start'],event['end']):target[t]=min(target[t],event['cap_mw'])
        paths.append(tuple(zip(grid,gen)))
    return paths

def observation_groups(scenes,config):
    """Index partitions from complete observed histories, including current t."""
    paths=capacity_histories(scenes,config);out=[]
    for t in range(24):
        by_history={}
        for s,path in enumerate(paths):by_history.setdefault(path[:t+1],[]).append(s)
        out.append(list(by_history.values()))
    assert all(len(out[t])<=len(out[t+1]) for t in range(23)), 'History branches must not merge'
    return out

def _hash(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def _lp(profile,scenes,initial=1.,reveal=2,fixed_prefix=None,config=None,
        normalized_baselines=None,eens_caps=None,offsets=None,minimize_eens=False,filtration='history',confirmation_hour=None):
    cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    offsets=offsets or {};normalized_baselines=normalized_baselines or {}
    key=_hash(['R7',confirmation_hour,filtration,profile,scenes,initial,reveal,fixed_prefix,cfg,normalized_baselines,eens_caps,offsets,minimize_eens])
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
    groups=(observation_groups(scenes,cfg) if filtration=='history' else
            [[list(range(len(scenes)))] if t<reveal else [[s] for s in range(len(scenes))] for t in range(24)])
    if confirmation_hour is not None:
        assert 2 <= confirmation_hour <= 24 and filtration == 'history'
        groups = [g if t < confirmation_hour else [[s] for s in range(len(scenes))]
                  for t, g in enumerate(groups)]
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
        for v in VARS:
            for t,hour_groups in enumerate(groups):
                anchor=next(g[0] for g in hour_groups if s in g)
                if s!=anchor:eq([(ix(s,v,t),1),(ix(anchor,v,t),-1)],0)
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
    audit['max_history_nonanticipativity_error']=max(
        (abs(actions[scenes[ss]['id']][v][t]-actions[scenes[group[0]]['id']][v][t])
         for t,hour_groups in enumerate(groups) for group in hour_groups for ss in group[1:] for v in VARS),default=0.)
    audit['passed']=max(audit.values())<1e-5
    if not audit['passed']:raise RuntimeError('R3 audit failure '+str(audit))
    native={s['id']:float(cc@x) for s,cc in zip(scenes,costs)}
    result={'success':True,'objective':float(one.fun),'actions':actions,'prefix':prefix,'audit':audit,
            'scenario_costs_native':native,'scenario_costs':{k:v+offsets.get(k,0.) for k,v in native.items()},
            'scenario_eens':{s['id']:float(ee@x) for s,ee in zip(scenes,eens)},
            'initial_mwh':initial,'reveal_hour':reveal,'config':cfg,'offsets':offsets,'cache_key':key,
            'information_groups':[[[scenes[i]['id'] for i in g] for g in hour] for hour in groups]}
    if minimize_eens:result['minimum_eens']=float(one.fun)
    _CACHE[key]=result
    return deepcopy(result)

def plan_tree(profile,scenes,initial_mwh=1.,filtration='history',reliability=False,config=None):
    """absolute min-max with either 02:00 full reveal or history-only observation.

    There is no gold-coverage fallback here. Candidate sets are frozen parser
    outputs (including original schema-failure fallback) supplied by the caller.
    """
    if filtration not in ['full_reveal','history']:raise ValueError('Unknown information filtration')
    oracles={s['id']:v2.reliability_oracle(profile,s,initial_mwh,config=config) for s in scenes} if reliability else {}
    caps={sid:o['minimum_eens']+EENS_TOL for sid,o in oracles.items()} if reliability else None
    plan=_lp(profile,scenes,initial=initial_mwh,config=config,eens_caps=caps,filtration=filtration)
    plan['eens_caps']=caps
    plan.update(filtration=filtration,reliability=reliability,candidate_ids=[s['id'] for s in scenes])
    return plan

def evaluate_tree_path(profile,plan,true_scene_id):
    """Read a precomputed contingent-policy path. This function NEVER solves."""
    if not plan['success']:return {'success':False,'reason':'infeasible_policy'}
    if true_scene_id not in plan['actions']:return {'success':False,'reason':'unrepresented_true_scene'}
    a=plan['actions'][true_scene_id];c=plan['config']
    critical=float(sum(a['shed_critical']));noncritical=float(sum(a['shed_noncritical']))
    operating=float(np.dot(profile['buy_price'],a['grid'])+c['generator_cost']*sum(a['generator'])+
                    c['battery_cost']*(c['eta']*sum(a['charge'])+sum(a['discharge'])/c['eta']))
    total=operating+c['critical_voll']*critical+c['noncritical_voll']*noncritical
    assert abs(total-plan['scenario_costs_native'][true_scene_id])<1e-5
    return {'success':True,'total_cost':total,'operating_cost':operating,
            'critical_eens_mwh':critical,'noncritical_eens_mwh':noncritical,'eens_mwh':critical+noncritical,
            'precharge_mwh':float(sum(a['charge'][:2])),'prefix_end_energy_mwh':a['energy'][1],
            'actions':deepcopy(a),'evaluation':'stored_policy_path_no_optimization'}


def plan_confirmed(profile, scenes, initial_mwh, confirmation_hour, config):
    # Legacy reveal=2 remains solely for unchanged prefix/early-event checks.
    oracles={s['id']:v2.reliability_oracle(profile,s,initial_mwh,config=config) for s in scenes}
    caps={sid:o['minimum_eens']+EENS_TOL for sid,o in oracles.items()}
    plan=_lp(profile,scenes,initial=initial_mwh,config=config,eens_caps=caps,
             filtration='history',confirmation_hour=confirmation_hour)
    plan.update(eens_caps=caps,confirmation_hour=confirmation_hour,
                filtration='history_then_confirmation',candidate_ids=[s['id'] for s in scenes])
    return plan
