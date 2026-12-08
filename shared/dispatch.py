"""Two-stage microgrid LP with a shared, executed prefix and explicit audits.

Research model, not a reproduction of the 2018 paper. Units: MW, MWh, yuan.
The true event and complete numeric trajectory become known at reveal_hour.
No forecast robustness or rolling closed-loop claim follows from this model.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

DEFAULT_CONFIG = dict(eta=.95, energy_min=.4, energy_max=1.8, battery_power=.5,
                      generator_cap=.8, grid_cap=1.5, generator_cost=670.,
                      battery_cost=380., critical_fraction=.4,
                      critical_voll=20000., noncritical_voll=2000.)
VARS = ('grid','generator','charge','discharge','energy','curtail','shed_critical','shed_noncritical')
_CACHE = {}

def _config(config):
    c = dict(DEFAULT_CONFIG)
    if config: c.update(config)
    return c

def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',',':')).encode()).hexdigest()

def solve_dispatch(profile, scenes, initial_mwh=1., reveal_hour=2, fixed_prefix=None, config=None):
    """Minimize worst scenario cost; tie break by summed scenario cost.

    Each scene must have id/events. fixed_prefix is a dict of all eight variable
    names, each containing exactly reveal_hour entries. It is the *executed*
    prefix, not merely the initial SOC. Results are safe to mutate by callers.
    """
    c = _config(config)
    key = _digest([profile, scenes, initial_mwh, reveal_hour, fixed_prefix, c])
    if key in _CACHE: return deepcopy(_CACHE[key])
    if not scenes: raise ValueError('At least one scenario is required')
    if not (0 <= reveal_hour <= 24): raise ValueError('Bad reveal_hour')
    load = np.asarray(profile['load_mw'], float)
    pv = np.asarray(profile['pv_mw'], float)
    price = np.asarray(profile['buy_price'], float)
    if any(x.shape != (24,) or not np.isfinite(x).all() for x in (load,pv,price)):
        raise ValueError('All numeric profiles must be finite 24-vectors')
    if np.min(load)<0 or np.min(pv)<0 or np.min(price)<0: raise ValueError('Negative profile not supported')
    if not c['energy_min'] <= initial_mwh <= c['energy_max']: raise ValueError('Initial energy outside bounds')
    nscene = len(scenes); block = len(VARS)*24; z = nscene*block; nvar=z+1
    def idx(s,v,t): return s*block + VARS.index(v)*24+t
    bounds=[None]*nvar; costs=[]; capacities=[]
    er=[]; ec=[]; ev=[]; eb=[]
    ur=[]; uc=[]; uv=[]; ub=[]
    def eq(items,b):
        row=len(eb)
        for col,val in items:
            er.append(row);ec.append(col);ev.append(val)
        eb.append(b)
    def le(items,b):
        row=len(ub)
        for col,val in items:
            ur.append(row);uc.append(col);uv.append(val)
        ub.append(b)
    for s,scene in enumerate(scenes):
        caps={'grid':np.full(24,c['grid_cap']), 'generator':np.full(24,c['generator_cap'])}
        for event in scene.get('events',[]):
            asset=event['asset']; start=event['start'];end=event['end'];cap=float(event['cap_mw'])
            if asset not in caps or not (isinstance(start,int) and isinstance(end,int) and 0<=start<end<=24):
                raise ValueError('Invalid event schema')
            if start<reveal_hour: raise ValueError('Event starts before full revelation; prefix contract violated')
            if cap<0: raise ValueError('Negative capacity')
            caps[asset][start:end]=np.minimum(caps[asset][start:end],cap)
        capacities.append(caps)
        cost=np.zeros(nvar)
        for t in range(24):
            b={'grid':(0,caps['grid'][t]),'generator':(0,caps['generator'][t]),
               'charge':(0,c['battery_power']),'discharge':(0,c['battery_power']),
               'energy':(c['energy_min'],c['energy_max']),'curtail':(0,pv[t]),
               'shed_critical':(0,load[t]*c['critical_fraction']),
               'shed_noncritical':(0,load[t]*(1-c['critical_fraction']))}
            for v in VARS:
                bounds[idx(s,v,t)]=b[v]
                if fixed_prefix is not None and t<reveal_hour:
                    val=float(fixed_prefix[v][t]); low,high=b[v]
                    if val < low-1e-6 or val > high+1e-6: raise ValueError('Executed prefix violates scenario bounds')
                    bounds[idx(s,v,t)]=(max(low,min(high,val)),)*2
            eq([(idx(s,'grid',t),1),(idx(s,'generator',t),1),(idx(s,'discharge',t),1),
                (idx(s,'charge',t),-1),(idx(s,'curtail',t),-1),
                (idx(s,'shed_critical',t),1),(idx(s,'shed_noncritical',t),1)],load[t]-pv[t])
            items=[(idx(s,'energy',t),1),(idx(s,'charge',t),-c['eta']),(idx(s,'discharge',t),1/c['eta'])]
            if t: items.append((idx(s,'energy',t-1),-1))
            eq(items,initial_mwh if t==0 else 0)
            cost[idx(s,'grid',t)]=price[t]
            cost[idx(s,'generator',t)]=c['generator_cost']
            cost[idx(s,'charge',t)]=c['battery_cost']*c['eta']
            cost[idx(s,'discharge',t)]=c['battery_cost']/c['eta']
            cost[idx(s,'shed_critical',t)]=c['critical_voll']
            cost[idx(s,'shed_noncritical',t)]=c['noncritical_voll']
        eq([(idx(s,'energy',23),1)],initial_mwh)
        if s:
            for v in VARS:
                for t in range(reveal_hour): eq([(idx(s,v,t),1),(idx(0,v,t),-1)],0)
        le([(int(i),float(cost[i])) for i in np.flatnonzero(cost)]+[(z,-1)],0)
        costs.append(cost)
    bounds[z]=(0,None)
    aeq=coo_matrix((ev,(er,ec)),shape=(len(eb),nvar)).tocsr()
    aub=coo_matrix((uv,(ur,uc)),shape=(len(ub),nvar)).tocsr()
    obj=np.zeros(nvar);obj[z]=1
    first=linprog(obj,A_ub=aub,b_ub=ub,A_eq=aeq,b_eq=eb,bounds=bounds,method='highs')
    if not first.success: raise RuntimeError('LP failed: '+first.message)
    # Exact min-max primary objective to numerical tolerance, then remove
    # unconstrained costs in scenarios that do not bind the worst-case objective.
    bounds[z]=(0,float(first.fun)+1e-6)
    second=linprog(np.sum(costs,axis=0),A_ub=aub,b_ub=ub,A_eq=aeq,b_eq=eb,bounds=bounds,method='highs')
    if not second.success: raise RuntimeError('Tie-break LP failed: '+second.message)
    x=second.x
    actions={scene['id']:{v:x[[idx(s,v,t) for t in range(24)]].tolist() for v in VARS}
             for s,scene in enumerate(scenes)}
    eqerr=float(np.max(np.abs(aeq@x-np.asarray(eb))))
    ubviol=float(max(0,np.max(aub@x-np.asarray(ub))))
    simultaneous=max(float(np.max(np.minimum(a['charge'],a['discharge']))) for a in actions.values())
    prefix={v:actions[scenes[0]['id']][v][:reveal_hour] for v in VARS}
    prefixerr=max((max(abs(actions[s['id']][v][t]-prefix[v][t]) for v in VARS for t in range(reveal_hour))
                   for s in scenes),default=0.) if reveal_hour else 0.
    audit={'max_equality_residual':eqerr,'max_inequality_violation':ubviol,
           'max_simultaneous_charge_discharge_mw':simultaneous,'max_prefix_difference':float(prefixerr),
           'terminal_soc_error':max(abs(a['energy'][-1]-initial_mwh) for a in actions.values())}
    audit['passed']=max(audit.values())<1e-5
    if not audit['passed']: raise RuntimeError('Physical or nonanticipativity audit failed: '+str(audit))
    result={'objective':float(max(cost@x for cost in costs)),
            'scenario_costs':{s['id']:float(cost@x) for s,cost in zip(scenes,costs)},
            'actions':actions,'prefix':prefix,'audit':audit,'initial_mwh':initial_mwh,
            'reveal_hour':reveal_hour,'config':c,'cache_key':key}
    _CACHE[key]=result
    return deepcopy(result)

def evaluate_policy(profile, plan, true_scene, initial_mwh=None, reveal_hour=None, config=None):
    """Execute the frozen common prefix then optimize true-event recourse."""
    initial=plan['initial_mwh'] if initial_mwh is None else initial_mwh
    reveal=plan['reveal_hour'] if reveal_hour is None else reveal_hour
    cfg=plan['config'] if config is None else config
    actual=solve_dispatch(profile,[true_scene],initial,reveal,plan['prefix'],cfg)
    a=actual['actions'][true_scene['id']]
    crit=float(sum(a['shed_critical'])); non=float(sum(a['shed_noncritical']))
    total=actual['scenario_costs'][true_scene['id']]
    return {'total_cost':total,'critical_eens_mwh':crit,'noncritical_eens_mwh':non,
            'eens_mwh':crit+non,
            'operating_cost':total-crit*cfg['critical_voll']-non*cfg['noncritical_voll'],
            'precharge_mwh':float(sum(plan['prefix']['charge'])),
            'prefix_end_energy_mwh':plan['prefix']['energy'][-1] if reveal else initial,
            'terminal_soc':a['energy'][-1],'audit':actual['audit'],'actions':a}
