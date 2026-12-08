"""R4 finite radial-network experiment: LinDistFlow tree + stored-path AC audit.

No API calls. No thermal rating is invented. Loss headroom is fixed in advance,
and failed AC paths are reported without modifying schedules or headroom.
"""
from pathlib import Path
from copy import deepcopy
import hashlib, json
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack
from shared.dispatch import DEFAULT_CONFIG
from shared.dispatch_v3 import observation_groups, capacity_histories
from shared.network_case.radial_ac import solve_radial

NETWORK=json.loads((Path(__file__).parent/'network_case/network.json').read_text(encoding='utf-8'))
VARS=['grid','generator','charge','discharge','energy','curtail','shed_critical','shed_noncritical',
      'q_grid','q_generator','q_battery','abs_q_grid','abs_q_generator','abs_q_battery']
PHYS={'s_grid':2.,'s_generator':1.,'s_battery':.6,'s_pv_each':.6,
      'q_grid':1.,'q_generator':.6,'q_battery':.3,
      'reserve_p':.03,'reserve_q':.03,'reserve_s':.05,'vmin':.9,'vmax':1.1}
EENS_TOL=1e-7
COST_TOL=1e-6
OPTIONS={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}
_CACHE={}
COUNTS={'lp_calls':0,'oracle_requests':0,'plan_requests':0,'ac_hour_calls':0}


def _hash(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _network_coefficients(network, reference_bus):
    """Nodal net demand and LinDistFlow squared voltage as affine functions."""
    nb=len(network['nodes']);nv=len(VARS);idx={n['bus']:i for i,n in enumerate(network['nodes'])}
    p=np.zeros((nb,nv));q=np.zeros((nb,nv))
    pw=np.array([n['active_share_of_total_load'] for n in network['nodes']])
    qw=np.array([n['reactive_mvar_per_total_load_mw'] for n in network['nodes']])
    ps=np.zeros(nb);ps[idx[25]]=ps[idx[33]]=.5
    for key,bus in [('grid',1),('generator',6)]:p[idx[bus],VARS.index(key)]=-1
    p[idx[18],VARS.index('charge')]=1;p[idx[18],VARS.index('discharge')]=-1
    p[:,VARS.index('curtail')]=ps
    for key in ['shed_critical','shed_noncritical']:
        p[:,VARS.index(key)]=-pw;q[:,VARS.index(key)]=-qw
    for key,bus in [('q_grid',1),('q_generator',6),('q_battery',18)]:q[idx[bus],VARS.index(key)]=-1
    edges=[e for e in network['branches'] if e['status']==1]
    adj=[[] for _ in range(nb)]
    for k,e in enumerate(edges):
        f,t=idx[e['from_bus']],idx[e['to_bus']]
        adj[f].append((t,k));adj[t].append((f,k))
    root=idx[reference_bus];order=[root];parent={root:None};pe={}
    for node in order:
        for nxt,k in adj[node]:
            if nxt not in parent:parent[nxt]=node;pe[nxt]=k;order.append(nxt)
    if len(order)!=nb or len(edges)!=nb-1:raise ValueError('Not a single radial network')
    subtree=np.eye(nb)
    for node in reversed(order[1:]):subtree[parent[node]]+=subtree[node]
    # A root-to-node path sums each oriented branch's downstream demand.
    vr=np.zeros((nb,nb));vx=np.zeros((nb,nb))
    for node in order[1:]:
        e=edges[pe[node]]
        vr[node]=vr[parent[node]]+e['r_pu']*subtree[node]
        vx[node]=vx[parent[node]]+e['x_pu']*subtree[node]
    vm=-2*(vr@p+vx@q)/network['base_mva']
    return {'p':p,'q':q,'pw':pw,'qw':qw,'pvshare':ps,'vm':vm,'vr':vr,'vx':vx,
            'reference_index':root,'index':idx}


def _lp(profile, scenes, initial, filtration, cfg, eens_caps=None, minimize_eens=False,
        reactive_tie_break=True):
    horizon=len(profile['load_mw']);ns=len(scenes);nv=len(VARS)
    key=_hash(['R4v1',profile,scenes,initial,filtration,cfg,eens_caps,minimize_eens,PHYS,reactive_tie_break])
    if key in _CACHE:return deepcopy(_CACHE[key])
    if horizon>24 or not scenes:raise ValueError('Invalid horizon or no scenarios')
    if minimize_eens and ns!=1:raise ValueError('EENS oracle must be single scenario')
    load=np.asarray(profile['load_mw']);pv=np.asarray(profile['pv_mw']);price=np.asarray(profile['buy_price'])
    if any(x.shape!=(horizon,) or not np.all(np.isfinite(x)) or min(x)<0 for x in [load,pv,price]):raise ValueError('Invalid profile')
    if max(pv)>1+1e-9:raise ValueError('PV exceeds frozen 1 MW total nameplate')
    z=ns*nv*horizon;n=z+1
    def ix(s,v,t):return s*nv*horizon+VARS.index(v)*horizon+t
    bounds=[None]*n;er=[];ec=[];ev=[];eb=[];ur=[];uc=[];uv=[];ub=[]
    def eq(items,rhs):
        for col,val in items:
            if val:er.append(len(eb));ec.append(col);ev.append(val)
        eb.append(rhs)
    def le(items,rhs):
        for col,val in items:
            if val:ur.append(len(ub));uc.append(col);uv.append(val)
        ub.append(rhs)
    groups=(observation_groups(scenes,cfg)[:horizon] if filtration=='history' else
            [[list(range(ns))] if t<2 else [[s] for s in range(ns)] for t in range(horizon)])
    caps=capacity_histories(scenes,cfg);costs=[];eens=[];qnorm=np.zeros(n)
    coefficients={b:_network_coefficients(NETWORK,b) for b in [1,6]}
    references={s['id']:[] for s in scenes}
    for s,scene in enumerate(scenes):
        cost=np.zeros(n);shed=np.zeros(n)
        for t in range(horizon):
            gc,dc=caps[s][t]
            if gc>0:ref='grid';rootbus=1
            elif dc>0:ref='generator';rootbus=6
            else:return {'success':False,'stage':'reference','message':'No available grid-forming source','scene':scene['id'],'hour':t}
            references[scene['id']].append(rootbus)
            pc={'grid':gc,'generator':dc}
            if pc[ref]<PHYS['reserve_p']:return {'success':False,'stage':'headroom','message':'Reference active capacity below fixed reserve'}
            pc[ref]-=PHYS['reserve_p']
            qc={'grid':PHYS['q_grid'] if gc>0 else 0.,'generator':PHYS['q_generator'] if dc>0 else 0.,'battery':PHYS['q_battery']}
            qc[ref]-=PHYS['reserve_q']
            bd={'grid':(0,pc['grid']),'generator':(0,pc['generator']),
                'charge':(0,cfg['battery_power']),'discharge':(0,cfg['battery_power']),
                'energy':(cfg['energy_min'],cfg['energy_max']),'curtail':(0,float(pv[t])),
                'shed_critical':(0,float(load[t]*cfg['critical_fraction'])),
                'shed_noncritical':(0,float(load[t]*(1-cfg['critical_fraction'])))}
            for asset in ['grid','generator','battery']:
                bd['q_'+asset]=(-qc[asset],qc[asset]);bd['abs_q_'+asset]=(0,qc[asset])
                le([(ix(s,'q_'+asset,t),1),(ix(s,'abs_q_'+asset,t),-1)],0)
                le([(ix(s,'q_'+asset,t),-1),(ix(s,'abs_q_'+asset,t),-1)],0)
                if asset!=ref:qnorm[ix(s,'abs_q_'+asset,t)]=1
                active=([(ix(s,asset,t),1)] if asset!='battery' else
                        [(ix(s,'discharge',t),1),(ix(s,'charge',t),-1)])
                rating=PHYS['s_'+asset]-(PHYS['reserve_s'] if asset==ref else 0)
                for k in range(16):
                    angle=2*np.pi*k/16
                    le([(col,val*np.cos(angle)) for col,val in active]+
                       [(ix(s,'q_'+asset,t),np.sin(angle))],rating*np.cos(np.pi/16))
            for v in VARS:bounds[ix(s,v,t)]=bd[v]
            eq([(ix(s,'grid',t),1),(ix(s,'generator',t),1),(ix(s,'discharge',t),1),
                (ix(s,'charge',t),-1),(ix(s,'curtail',t),-1),
                (ix(s,'shed_critical',t),1),(ix(s,'shed_noncritical',t),1)],float(load[t]-pv[t]))
            qratio=NETWORK['source_total_q_over_p']
            eq([(ix(s,'q_grid',t),1),(ix(s,'q_generator',t),1),(ix(s,'q_battery',t),1),
                (ix(s,'shed_critical',t),qratio),(ix(s,'shed_noncritical',t),qratio)],float(load[t]*qratio))
            energy=[(ix(s,'energy',t),1),(ix(s,'charge',t),-cfg['eta']),(ix(s,'discharge',t),1/cfg['eta'])]
            if t:energy.append((ix(s,'energy',t-1),-1))
            eq(energy,initial if t==0 else 0)
            c=coefficients[rootbus];p0=c['pw']*load[t]-c['pvshare']*pv[t];q0=c['qw']*load[t]
            v0=1-2*(c['vr']@p0+c['vx']@q0)/NETWORK['base_mva']
            for j in range(len(NETWORK['nodes'])):
                terms=[(ix(s,v,t),c['vm'][j,k]) for k,v in enumerate(VARS) if c['vm'][j,k]]
                le(terms,PHYS['vmax']**2-v0[j]);le([(k,-v) for k,v in terms],v0[j]-PHYS['vmin']**2)
            for v,val in [('grid',price[t]),('generator',cfg['generator_cost']),
                          ('charge',cfg['battery_cost']*cfg['eta']),('discharge',cfg['battery_cost']/cfg['eta']),
                          ('shed_critical',cfg['critical_voll']),('shed_noncritical',cfg['noncritical_voll'])]:cost[ix(s,v,t)]=val
            shed[ix(s,'shed_critical',t)]=shed[ix(s,'shed_noncritical',t)]=1
        eq([(ix(s,'energy',horizon-1),1)],initial)
        for t,partition in enumerate(groups):
            anchor=next(g[0] for g in partition if s in g)
            if s!=anchor:
                for v in VARS:eq([(ix(s,v,t),1),(ix(anchor,v,t),-1)],0)
        le([(int(i),float(cost[i])) for i in np.flatnonzero(cost)]+[(z,-1)],0)
        if eens_caps is not None:le([(int(i),1) for i in np.flatnonzero(shed)],eens_caps[scene['id']])
        costs.append(cost);eens.append(shed)
    bounds[z]=(0,None)
    ae=coo_matrix((ev,(er,ec)),shape=(len(eb),n)).tocsr()
    au=coo_matrix((uv,(ur,uc)),shape=(len(ub),n)).tocsr()
    objective=eens[0] if minimize_eens else np.eye(1,n,z)[0]
    def solve(obj,au0,ub0):
        COUNTS['lp_calls']+=1
        return linprog(obj,A_ub=au0,b_ub=ub0,A_eq=ae,b_eq=eb,bounds=bounds,method='highs',options=OPTIONS)
    first=solve(objective,au,ub)
    if not first.success:return {'success':False,'stage':'primary','status':first.status,'message':first.message,'cache_key':key}
    if minimize_eens:
        au=vstack([au,coo_matrix(eens[0][None,:])]).tocsr();ub=ub+[float(first.fun)+EENS_TOL]
    else:bounds[z]=(0,float(first.fun)+COST_TOL)
    sumcost=np.sum(costs,axis=0)
    second=solve(sumcost,au,ub)
    if not second.success:return {'success':False,'stage':'sum_cost','status':second.status,'message':second.message,'cache_key':key}
    chosen=second
    if reactive_tie_break:
        au=vstack([au,coo_matrix(sumcost[None,:])]).tocsr();ub=ub+[float(second.fun)+COST_TOL]
        chosen=solve(qnorm,au,ub)
        if not chosen.success:return {'success':False,'stage':'reactive_tie_break','status':chosen.status,'message':chosen.message,'cache_key':key}
    x=chosen.x
    actions={scene['id']:{v:x[[ix(s,v,t) for t in range(horizon)]].tolist() for v in VARS} for s,scene in enumerate(scenes)}
    error=max(abs(ae@x-np.asarray(eb)));ineq=max(0,max(au@x-np.asarray(ub)))
    history_error=max((abs(actions[scenes[i]['id']][v][t]-actions[scenes[g[0]]['id']][v][t])
        for t,partition in enumerate(groups) for g in partition for i in g[1:] for v in VARS),default=0.)
    sim=max(max(np.minimum(a['charge'],a['discharge'])) for a in actions.values())
    terminal=max(abs(a['energy'][-1]-initial) for a in actions.values())
    audit={'max_equality_error':float(error),'max_inequality_violation':float(ineq),
           'max_nonanticipativity_error':float(history_error),'max_simultaneous_charge_discharge':float(sim),
           'max_terminal_energy_error':float(terminal)}
    audit['passed']=max(audit.values())<1e-6
    result={'success':True,'objective':float(first.fun),'secondary_sum_cost':float(second.fun),
        'reactive_tie_objective':float(qnorm@x),'actions':actions,'reference_buses':references,
        'scenario_costs':{s['id']:float(c@x) for s,c in zip(scenes,costs)},
        'scenario_eens':{s['id']:float(e@x) for s,e in zip(scenes,eens)},
        'initial_mwh':initial,'filtration':filtration,'candidate_ids':[s['id'] for s in scenes],
        'config':cfg,'physics':PHYS,'eens_caps':eens_caps,'audit':audit,'cache_key':key,
        'information_groups':[[[scenes[i]['id'] for i in g] for g in partition] for partition in groups]}
    if minimize_eens:result['minimum_eens']=float(first.fun)
    _CACHE[key]=result
    return deepcopy(result)


def minimum_eens_oracle(profile,scene,initial_mwh=.5,config=None):
    COUNTS['oracle_requests']+=1
    cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    return _lp(profile,[scene],initial_mwh,'full_reveal',cfg,minimize_eens=True)


def plan_tree(profile,scenes,initial_mwh=.5,filtration='history',config=None):
    if filtration not in ['history','full_reveal']:raise ValueError('Bad filtration')
    COUNTS['plan_requests']+=1
    cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    oracle={s['id']:minimum_eens_oracle(profile,s,initial_mwh,cfg) for s in scenes}
    if any(not o['success'] for o in oracle.values()):return {'success':False,'stage':'reliability_oracle','oracles':oracle}
    caps={sid:o['minimum_eens']+EENS_TOL for sid,o in oracle.items()}
    return _lp(profile,scenes,initial_mwh,filtration,cfg,eens_caps=caps)


def evaluate_ac_path(profile,scene,plan):
    """Read stored tree actions, then solve only current-hour AC equations.

    No optimization or action adjustment occurs in this function. The physical
    reference supplies actual loss; a violated headroom/limit stays a failure.
    """
    if not plan['success']:return {'success':False,'reason':'infeasible_plan'}
    sid=scene['id']
    if sid not in plan['actions']:return {'success':False,'reason':'unrepresented_true_scene'}
    a=plan['actions'][sid];cfg=plan['config'];caps=capacity_histories([scene],cfg)[0]
    horizon=len(profile['load_mw']);hourly=[]
    for t in range(horizon):
        rootbus=plan['reference_buses'][sid][t];asset='grid' if rootbus==1 else 'generator'
        c=_network_coefficients(NETWORK,rootbus);x=np.array([a[v][t] for v in VARS])
        p0=c['pw']*profile['load_mw'][t]-c['pvshare']*profile['pv_mw'][t]
        q0=c['qw']*profile['load_mw'][t]
        netp=p0+c['p']@x;netq=q0+c['q']@x
        refidx=c['reference_index'];netp[refidx]+=a[asset][t];netq[refidx]+=a['q_'+asset][t]
        COUNTS['ac_hour_calls']+=1
        flow=solve_radial(NETWORK,netp,netq,reference_bus=rootbus)
        v=flow['voltage'];sref=flow['reference_s_mva'];loss=flow['losses_s_mva']
        physical_p={'grid':caps[t][0],'generator':caps[t][1]}
        actual={'grid':complex(a['grid'][t],a['q_grid'][t]),
                'generator':complex(a['generator'][t],a['q_generator'][t]),
                'battery':complex(a['discharge'][t]-a['charge'][t],a['q_battery'][t])}
        actual[asset]=sref
        violations=[]
        tol=1e-7
        if not flow['converged'] or flow['max_nodal_residual_mva']>tol:violations.append('AC_nonconvergence_or_residual')
        if min(abs(v))<PHYS['vmin']-tol or max(abs(v))>PHYS['vmax']+tol:violations.append('voltage')
        if loss.real>PHYS['reserve_p']+tol:violations.append('active_loss_budget')
        if loss.imag>PHYS['reserve_q']+tol:violations.append('reactive_loss_budget')
        device_margins={}
        for name,val in actual.items():
            pc=physical_p.get(name,cfg['battery_power'])
            qcap=PHYS['q_'+name] if name=='battery' or pc>0 else 0.
            lower=-pc if name=='battery' else 0.
            if val.real>pc+tol or val.real<lower-tol:violations.append(name+'_P')
            if abs(val.imag)>qcap+tol:violations.append(name+'_Q')
            if abs(val)>PHYS['s_'+name]+tol:violations.append(name+'_S')
            device_margins[name]={'p_upper_mw':float(pc-val.real),'q_abs_mvar':float(qcap-abs(val.imag)),
                                  's_mva':float(PHYS['s_'+name]-abs(val))}
        pclosure=sref.real-a[asset][t]-loss.real;qclosure=sref.imag-a['q_'+asset][t]-loss.imag
        if max(abs(pclosure),abs(qclosure))>tol:violations.append('reference_loss_closure')
        rate=profile['buy_price'][t] if asset=='grid' else cfg['generator_cost']
        extra_cost=(sref.real-a[asset][t])*rate
        linear_v2=1-2*(c['vr']@p0+c['vx']@q0)/NETWORK['base_mva']+c['vm']@x
        currents=flow['branch_current_pu'];edges=[e for e in NETWORK['branches'] if e['status']==1]
        branch=[]
        for k,e in enumerate(edges):
            f,j=e['from_bus']-1,e['to_bus']-1
            sf=v[f]*np.conj(currents[k])*NETWORK['base_mva'];st=-v[j]*np.conj(currents[k])*NETWORK['base_mva']
            branch.append({'branch_id':e['branch_id'],'p_from_mw':float(sf.real),'q_from_mvar':float(sf.imag),
                'p_to_mw':float(st.real),'q_to_mvar':float(st.imag),
                'current_a':float(abs(currents[k])*NETWORK['base_mva']/(np.sqrt(3)*NETWORK['base_kv'])*1000)})
        hourly.append({'hour':t,'reference_bus':rootbus,'passed':not violations,'violations':violations,
            'planned_reference_p_mw':a[asset][t],'planned_reference_q_mvar':a['q_'+asset][t],
            'actual_reference_p_mw':float(sref.real),'actual_reference_q_mvar':float(sref.imag),
            'actual_reference_s_mva':float(abs(sref)),'active_loss_mw':float(loss.real),
            'reactive_loss_mvar':float(loss.imag),'extra_actual_cost_yuan':float(extra_cost),
            'vmin_pu':float(min(abs(v))),'vmax_pu':float(max(abs(v))),
            'max_linear_ac_voltage_difference_pu':float(max(abs(np.sqrt(linear_v2)-abs(v)))),
            'ac_balance_residual_mva':flow['max_nodal_residual_mva'],
            'reference_p_loss_closure_mw':float(pclosure),'reference_q_loss_closure_mvar':float(qclosure),
            'max_current_a':max(b['current_a'] for b in branch),'minimum_branch_p_from_mw':min(b['p_from_mw'] for b in branch),
            'device_margins':device_margins,'voltage_magnitude_pu':abs(v).tolist(),'branches':branch})
    critical=float(sum(a['shed_critical']));noncritical=float(sum(a['shed_noncritical']))
    native=float(np.dot(profile['buy_price'],a['grid'])+cfg['generator_cost']*sum(a['generator'])+
        cfg['battery_cost']*(cfg['eta']*sum(a['charge'])+sum(a['discharge'])/cfg['eta'])+
        cfg['critical_voll']*critical+cfg['noncritical_voll']*noncritical)
    if abs(native-plan['scenario_costs'][sid])>1e-5:raise RuntimeError('Stored cost mismatch')
    added=sum(h['extra_actual_cost_yuan'] for h in hourly)
    return {'success':True,'ac_passed':all(h['passed'] for h in hourly),'failed_hours':sum(not h['passed'] for h in hourly),
        'planned_cost_yuan':native,'actual_cost_yuan':native+added,'loss_cost_yuan':added,
        'critical_eens_mwh':critical,'noncritical_eens_mwh':noncritical,'eens_mwh':critical+noncritical,
        'active_loss_mwh':sum(h['active_loss_mw'] for h in hourly),'reactive_loss_mvarh':sum(h['reactive_loss_mvar'] for h in hourly),
        'vmin_pu':min(h['vmin_pu'] for h in hourly),'vmax_pu':max(h['vmax_pu'] for h in hourly),
        'max_current_a':max(h['max_current_a'] for h in hourly),'hourly':hourly,
        'evaluation':'stored_policy_actions_then_current_hour_AC_no_reoptimization'}
