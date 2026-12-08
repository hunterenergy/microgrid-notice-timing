"""R6 A: equivalent abs-Q projection; B: declared per-path loss regularizer.

All controls and network variables are indexed by information-tree nodes.
No global-AC-optimum claim is inferred from a conic solver status.
"""
from pathlib import Path
from copy import deepcopy
import hashlib,json,time
import cvxpy as cp
import numpy as np
from shared.dispatch import DEFAULT_CONFIG
from shared.dispatch_v3 import capacity_histories,observation_groups
from shared.network_dispatch import NETWORK,PHYS,VARS,_network_coefficients
from shared.network_case.radial_ac import solve_radial

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=json.loads((ROOT/'runs/R6/config.json').read_text(encoding='utf-8'))['optimizer']
TOL=PROTOCOL['tolerances'];CURRENCY=PROTOCOL['money_scaling_yuan_per_objective_unit']
BACKEND=PROTOCOL['solver']['name']
SETTINGS={k:v for k,v in PROTOCOL['solver'].items() if k!='name'}
_CACHE={};_ORACLES={};_CHECKED_CACHE={}
COUNTS={'cone_solves':0,'plan_requests':0,'oracle_requests':0,'ac_hours':0}
EDGES=[e for e in NETWORK['branches'] if e['status']==1]
FROM=np.array([e['from_bus']-1 for e in EDGES]);TO=np.array([e['to_bus']-1 for e in EDGES])
R=np.array([e['r_pu'] for e in EDGES]);X=np.array([e['x_pu'] for e in EDGES]);BASE=NETWORK['base_mva']
INTERNAL_BASE=1.0
FLOW_SCALE=INTERNAL_BASE/BASE
RI=R*FLOW_SCALE;XI=X*FLOW_SCALE
SEND=np.zeros((33,32));RECV=np.zeros((33,32))
SEND[FROM,np.arange(32)]=1;RECV[TO,np.arange(32)]=1;D=SEND-RECV
NODAL=_network_coefficients(NETWORK,1)


def _hash(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _structure(scenes,cfg,horizon,filtration):
    caps=capacity_histories(scenes,cfg)
    partitions=(observation_groups(scenes,cfg)[:horizon] if filtration=='history' else
        [[list(range(len(scenes)))] if t<2 else [[s] for s in range(len(scenes))] for t in range(horizon)])
    mapping=np.empty((len(scenes),horizon),int);nodes=[]
    for t,partition in enumerate(partitions):
        for group in partition:
            k=len(nodes);cap=caps[group[0]][t]
            assert all(caps[s][t]==cap for s in group)
            if cap[0]>0:ref=1
            elif cap[1]>0:ref=6
            else:raise ValueError('No available physical grid-forming source')
            parent=int(mapping[group[0],t-1]) if t else -1
            if t:assert all(mapping[s,t-1]==parent for s in group), 'History cannot merge'
            nodes.append({'hour':t,'scenario_indices':group,'grid_cap':cap[0],'generator_cap':cap[1],
                          'reference_bus':ref,'parent':parent})
            for s in group:mapping[s,t]=k
    return nodes,mapping,partitions


def _solve_stage(objective,constraints,label,feasibility_override=None):
    prob=cp.Problem(cp.Minimize(objective),constraints);start=time.perf_counter()
    COUNTS['cone_solves']+=1
    settings=dict(SETTINGS)
    if feasibility_override is not None:settings['feastol']=feasibility_override
    if label=='certificate_loss_search':settings['abstol']=1e-8
    if label=='nonreference_abs_q':
        settings['abstol']=PROTOCOL['objective_precision']['reactive_absolute_gap_mvarh']
    unit='candidate_total_MVArh' if label=='nonreference_abs_q' else 'MWh' if label in ['minimum_eens','certificate_loss_search'] else 'yuan'
    scale=1.0 if unit!='yuan' else CURRENCY
    stats={'stage':label,'backend':BACKEND,'settings':settings,'original_objective_unit':unit,
           'absolute_gap_budget_original_units':settings['abstol']*scale}
    try:
        if BACKEND=='ECOS':
            # Identical public CVXPY reduction/solve/unpack sequence; preserve
            # ECOS info before unpack_results raises on a numerical failure.
            data,chain,inverse=prob.get_problem_data(BACKEND)
            raw=chain.solve_via_data(prob,data,warm_start=True,verbose=False,solver_opts=settings)
            info=raw.get('info',{})
            stats['native_info']={k:('NaN' if isinstance(value,float) and np.isnan(value) else value)
                                  for k,value in info.items()}
            for native,standard in [('pcost','cost_primal'),('dcost','cost_dual'),
                                    ('gap','gap_abs'),('relgap','gap_rel'),
                                    ('pres','res_primal'),('dres','res_dual')]:
                if native in info:stats[standard]=float(info[native])
            if 'gap_abs' in stats:stats['gap_abs_original_units']=stats['gap_abs']*scale
            stats['iterations']=info.get('iter')
            prob.unpack_results(raw,chain,inverse)
        else:prob.solve(solver=BACKEND,**settings)
        stats.update({'status':prob.status,'objective_solver_units':prob.value,
               'wall_seconds':time.perf_counter()-start,'solve_seconds':prob.solver_stats.solve_time,
               'iterations':prob.solver_stats.num_iters})
        # CVXPY caches the Clarabel instance; its public get_info exposes the
        # raw residual/gap fields absent from CVXPY's generic SolverStats.
        solver=prob._solver_cache.get(BACKEND)
        if solver is not None and hasattr(solver,'get_info'):
            info=solver.get_info()
            for key in ['cost_primal','cost_dual','gap_abs','gap_rel','res_primal','res_dual']:
                stats[key]=float(getattr(info,key))
        if 'gap_abs' in stats:
            stats['gap_abs_original_units']=stats['gap_abs']*scale
        return prob.status==cp.OPTIMAL,stats
    except Exception as error:
        stats.update({'status':'exception','message':str(error),'wall_seconds':time.perf_counter()-start})
        return False,stats


def _optimize(profile,scenes,initial,filtration,cfg,eens_caps=None,minimize_eens=False,certificate_only=False,feasibility_override=None):
    key=_hash(['R6-fixed-loss-regularizer',profile,scenes,initial,filtration,cfg,eens_caps,minimize_eens,certificate_only,feasibility_override,PROTOCOL])
    if key in _CACHE:return deepcopy(_CACHE[key])
    horizon=len(profile['load_mw']);load=np.asarray(profile['load_mw']);pv=np.asarray(profile['pv_mw']);price=np.asarray(profile['buy_price'])
    assert horizon<=24 and all(x.shape==(horizon,) and np.all(np.isfinite(x)) and min(x)>=0 for x in [load,pv,price])
    assert max(pv)<=1+1e-9 and (not minimize_eens or len(scenes)==1)
    nodes,mapping,partitions=_structure(scenes,cfg,horizon,filtration);K=len(nodes)
    # Root-approved v6 changes the feasible contract: shed variables are exactly
    # zero expressions, not an epsilon-thin simplex. The 1e-7 remains an audit
    # tolerance only. This is not advertised as an equivalent reformulation.
    shed_names={'shed_critical','shed_noncritical'}
    projected_names=shed_names|{n for n in VARS if n.startswith('abs_q_')}
    # abs_Q was never in the v14 objective; its existential constraints are
    # equivalent to the Q bounds already present. Reconstruct it only in output.
    A=cp.vstack([cp.Constant(np.zeros(K)) if name in projected_names else cp.Variable(K,name=name) for name in VARS])
    P=cp.Variable((32,K),name='P_pu')
    Q=cp.Variable((32,K),name='Q_pu');ell=cp.Variable((32,K),name='ell_pu');v=cp.Variable((33,K),name='v_pu2')
    lo=np.zeros((len(VARS),K));hi=np.zeros_like(lo);costcoef=np.zeros_like(lo);qweight=np.zeros_like(lo)
    lower_s={d:np.empty(K) for d in ['grid','generator','battery']}
    times=np.array([n['hour'] for n in nodes]);parent_matrix=np.zeros((K,K));initial_rhs=np.zeros(K)
    for k,node in enumerate(nodes):
        t=node['hour'];reference='grid' if node['reference_bus']==1 else 'generator'
        pc={'grid':node['grid_cap'],'generator':node['generator_cap']};pc[reference]-=PHYS['reserve_p']
        if pc[reference]<0:raise ValueError('Reference capacity below frozen operating margin')
        qc={'grid':PHYS['q_grid'] if node['grid_cap']>0 else 0,
            'generator':PHYS['q_generator'] if node['generator_cap']>0 else 0,'battery':PHYS['q_battery']}
        qc[reference]-=PHYS['reserve_q']
        bd={'grid':(0,pc['grid']),'generator':(0,pc['generator']),
            'charge':(0,cfg['battery_power']),'discharge':(0,cfg['battery_power']),
            'energy':(cfg['energy_min'],cfg['energy_max']),'curtail':(0,pv[t]),
            'shed_critical':(0,0),'shed_noncritical':(0,0)}
        for device in ['grid','generator','battery']:
            bd['q_'+device]=(-qc[device],qc[device]);bd['abs_q_'+device]=(0,qc[device])
            lower_s[device][k]=PHYS['s_'+device]-(PHYS['reserve_s'] if device==reference else 0)
            if device!=reference:qweight[VARS.index('abs_q_'+device),k]=len(node['scenario_indices'])
        for j,name in enumerate(VARS):lo[j,k],hi[j,k]=bd[name]
        for name,coef in [('grid',price[t]),('generator',cfg['generator_cost']),
            ('charge',cfg['battery_cost']*cfg['eta']),('discharge',cfg['battery_cost']/cfg['eta']),
            ('shed_critical',cfg['critical_voll']),('shed_noncritical',cfg['noncritical_voll'])]:costcoef[VARS.index(name),k]=coef
        if node['parent']<0:initial_rhs[k]=initial
        else:parent_matrix[k,node['parent']]=1
    p0=NODAL['pw'][:,None]*load[times][None,:]-NODAL['pvshare'][:,None]*pv[times][None,:]
    q0=NODAL['qw'][:,None]*load[times][None,:]
    pnet=(NODAL['p']@A+p0)/INTERNAL_BASE;qnet=(NODAL['q']@A+q0)/INTERNAL_BASE
    variable_mask=np.ones_like(lo,dtype=bool)
    variable_mask[[VARS.index(name) for name in projected_names],:]=False
    free=np.where((hi>lo)&variable_mask);fixed=np.where((hi==lo)&variable_mask)
    constraints=[A[free]>=lo[free],A[free]<=hi[free],ell>=0,v>=PHYS['vmin']**2,v<=PHYS['vmax']**2,
        D@P+RECV@cp.multiply(RI[:,None],ell)+pnet==0,
        D@Q+RECV@cp.multiply(XI[:,None],ell)+qnet==0,
        v[TO,:]==v[FROM,:]-2*(cp.multiply(RI[:,None],P)+cp.multiply(XI[:,None],Q))+cp.multiply((RI*RI+XI*XI)[:,None],ell)]
    if len(fixed[0]):constraints.append(A[fixed]==lo[fixed])
    cv=cp.reshape(v[FROM,:],(32*K,),order='F');cl=cp.reshape(ell,(32*K,),order='F')
    constraints.append(cp.SOC(cv+cl,cp.vstack([2*cp.reshape(P,(32*K,),order='F'),
                          2*cp.reshape(Q,(32*K,),order='F'),cv-cl]),axis=0))
    for k,node in enumerate(nodes):constraints.append(v[node['reference_bus']-1,k]==1)
    for device in ['grid','generator','battery']:
        aq=A[VARS.index('q_'+device),:];absq=A[VARS.index('abs_q_'+device),:]
        ap=(A[VARS.index(device),:] if device!='battery' else A[VARS.index('discharge'),:]-A[VARS.index('charge'),:])
        for angle in np.arange(16)*2*np.pi/16:
            constraints.append(np.cos(angle)*ap+np.sin(angle)*aq<=lower_s[device]*np.cos(np.pi/16))
    energy=A[VARS.index('energy'),:]
    constraints.append(energy-energy@parent_matrix.T-cfg['eta']*A[VARS.index('charge'),:]+A[VARS.index('discharge'),:]/cfg['eta']==initial_rhs)
    constraints.append(energy[np.unique(mapping[:,-1])]==initial)
    costs=[];eens=[];losses=[]
    for s,scene in enumerate(scenes):
        cols=mapping[s]
        costs.append(cp.sum(cp.multiply(costcoef[:,cols],A[:,cols])))
        losses.append(INTERNAL_BASE*cp.sum(cp.multiply(RI[:,None],ell[:,cols])))
        eens.append(cp.sum(A[VARS.index('shed_critical'),cols]+A[VARS.index('shed_noncritical'),cols]))
        # EENS is identically zero in v6: no redundant bound/equality is added.
    variant=cfg.get('R6_variant','A');assert variant in ['A','B']
    penalty=10.0 if variant=='B' else 0.0
    objective_costs=[c+penalty*l for c,l in zip(costs,losses)]
    loss_certificate=certificate_only and variant=='B'
    z=cp.Variable(nonneg=True,name='worst_cost_thousand_yuan')
    single=len(scenes)==1
    primary_constraints=(constraints if minimize_eens or certificate_only or single else constraints+[c/CURRENCY<=z for c in objective_costs])
    sumcost=sum(objective_costs)/CURRENCY
    first_objective=losses[0] if loss_certificate else eens[0] if minimize_eens else sumcost if certificate_only or single else z
    okay,first=_solve_stage(first_objective,primary_constraints,'certificate_loss_search' if loss_certificate else 'certificate_cost_search' if certificate_only else 'minimum_eens' if minimize_eens else 'minimax_cost',feasibility_override)
    stats=[first]
    certificate_iterate_only=bool(certificate_only and not okay and first['status']=='optimal_inaccurate' and
        all(var.value is not None and np.all(np.isfinite(var.value)) for var in [A,P,Q,ell,v]))
    if not okay and not certificate_iterate_only:
        return {'success':False,'stage':first['stage'],'solver_stats':stats,'cache_key':key}
    optimum=first['objective_solver_units']
    internal_cost_lock=PROTOCOL['objective_precision']['internal_cost_lock_yuan']
    if certificate_only:
        second=first;third=None
    else:
        if minimize_eens:
            constraints.append(eens[0]<=max(0,optimum)+TOL['eens_contract_mwh'])
        else:
            # Exact projection: exists z with C_s<=z<=B iff every C_s<=B.
            # Removing z avoids a redundant nearly active epigraph in later stages.
            constraints.extend([c/CURRENCY<=optimum+internal_cost_lock/CURRENCY for c in objective_costs])
        if single and not minimize_eens:
            second=dict(first,stage='sum_candidate_cost',analytically_reused=True,
                        reason='For one candidate max(C)=sum(C); same optimal value and actions, no repeated numerical solve')
            stats.append(second)
        else:
            okay,second=_solve_stage(sumcost,constraints,'sum_candidate_cost',feasibility_override);stats.append(second)
            if not okay:return {'success':False,'stage':second['stage'],'solver_stats':stats,'cache_key':key}
            constraints.append(sumcost<=second['objective_solver_units']+internal_cost_lock/CURRENCY)
        third=None
        if len(PROTOCOL['lexicographic_objectives'])>=3:
            okay,third=_solve_stage(cp.sum(cp.multiply(qweight,A)),constraints,'nonreference_abs_q',feasibility_override);stats.append(third)
            if not okay:return {'success':False,'stage':third['stage'],'solver_stats':stats,'cache_key':key}
    av,pv_,qv,lv,vv=[np.asarray(var.value) for var in [A,P,Q,ell,v]]
    av=av.copy()
    for device in ['grid','generator','battery']:
        j=VARS.index('abs_q_'+device)
        assert np.all(NODAL['p'][:,j]==0) and np.all(NODAL['q'][:,j]==0) and np.all(costcoef[j]==0)
        av[j]=abs(av[VARS.index('q_'+device)])
    # Audit the final stored controls, independently of the solver's status.
    raw_costs=np.array([np.sum(costcoef[:,mapping[s]]*av[:,mapping[s]]) for s in range(len(scenes))])
    recomputed_losses=np.array([INTERNAL_BASE*np.sum(RI[:,None]*lv[:,mapping[s]]) for s in range(len(scenes))])
    recomputed_costs=raw_costs+penalty*recomputed_losses
    first_primal_yuan=float(first['objective_solver_units']*CURRENCY)
    second_primal_yuan=float(second['objective_solver_units']*CURRENCY)
    first_lock_change=float(max(recomputed_costs)-first_primal_yuan)
    second_lock_change=float(sum(recomputed_costs)-second_primal_yuan)
    cost_locks_applicable=not certificate_only and not minimize_eens
    cost_locks_passed=(not cost_locks_applicable or
        (first_lock_change<=TOL['cost_lock_yuan'] and second_lock_change<=TOL['cost_lock_yuan']))
    # All saved/accepted cone gaps use the ORIGINAL 10 MVA base. Only internal
    # numerical variables change: P1=10 P10, ell1=100 ell10, r1=r10/10.
    source_p=pv_*FLOW_SCALE;source_q=qv*FLOW_SCALE;source_ell=lv*FLOW_SCALE**2
    gap=vv[FROM,:]*source_ell-source_p**2-source_q**2
    relative=gap/np.maximum.reduce([vv[FROM,:]*source_ell,source_p**2+source_q**2,np.full_like(gap,1e-8)])
    balance_p=(D@pv_+RECV@(RI[:,None]*lv)+(NODAL['p']@av+p0)/INTERNAL_BASE)*INTERNAL_BASE
    balance_q=(D@qv+RECV@(XI[:,None]*lv)+(NODAL['q']@av+q0)/INTERNAL_BASE)*INTERNAL_BASE
    voltage_residual=vv[TO,:]-vv[FROM,:]+2*(RI[:,None]*pv_+XI[:,None]*qv)-(RI*RI+XI*XI)[:,None]*lv
    polygon_error=0.;absq_error=0.
    for device in ['grid','generator','battery']:
        aq=av[VARS.index('q_'+device)];absolute=av[VARS.index('abs_q_'+device)]
        ap=av[VARS.index(device)] if device!='battery' else av[VARS.index('discharge')]-av[VARS.index('charge')]
        absq_error=max(absq_error,float(np.max(abs(aq)-absolute)))
        polygon_error=max(polygon_error,max(float(np.max(np.cos(angle)*ap+np.sin(angle)*aq-lower_s[device]*np.cos(np.pi/16))) for angle in np.arange(16)*2*np.pi/16))
    audit={'network_balance_mw_mvar':float(max(abs(balance_p).max(),abs(balance_q).max())),
        'cone_max_absolute_gap_pu2':float(abs(gap).max()),'cone_min_gap_pu2':float(gap.min()),
        'cone_max_relative_gap':float(relative.max()),'action_bound_violation':float(max(0,np.max(lo-av),np.max(av-hi))),
        'voltage_bound_violation':float(max(0,np.max(PHYS['vmin']**2-vv),np.max(vv-PHYS['vmax']**2))),
        'voltage_equation_error_pu2':float(abs(voltage_residual).max()),
        'reference_voltage_error_pu2':float(max(abs(vv[node['reference_bus']-1,k]-1) for k,node in enumerate(nodes))),
        'terminal_energy_error_mwh':float(max(abs(av[VARS.index('energy'),np.unique(mapping[:,-1])]-initial))),
        'planned_polygon_violation_mva':polygon_error,'abs_q_auxiliary_violation_mvar':absq_error,
        'energy_balance_error_mwh':float(max(abs(av[VARS.index('energy')]-av[VARS.index('energy')]@parent_matrix.T-
            cfg['eta']*av[VARS.index('charge')]+av[VARS.index('discharge')]/cfg['eta']-initial_rhs))),
        'simultaneous_charge_discharge_mw':float(np.minimum(av[VARS.index('charge')],av[VARS.index('discharge')]).max()),
        'cost_locks_applicable':cost_locks_applicable,'cost_locks_passed':cost_locks_passed,
        'internal_cost_lock_yuan':internal_cost_lock,'external_cost_lock_yuan':TOL['cost_lock_yuan'],
        'first_primal_yuan':first_primal_yuan,'second_primal_yuan':second_primal_yuan,
        'final_recomputed_max_cost_yuan':float(max(recomputed_costs)),
        'final_recomputed_sum_cost_yuan':float(sum(recomputed_costs)),
        'first_lock_change_yuan':first_lock_change,'second_lock_change_yuan':second_lock_change,
        'first_lock_signed_excess_yuan':first_lock_change-TOL['cost_lock_yuan'],
        'second_lock_signed_excess_yuan':second_lock_change-TOL['cost_lock_yuan'],
        'nonanticipativity_error':0.0,'nonanticipativity_implementation':'shared information-node variables'}
    audit['physics_passed']=bool(audit['network_balance_mw_mvar']<=TOL['network_balance_mw_mvar'] and
        audit['cone_max_absolute_gap_pu2']<=TOL['cone_absolute_gap_pu2'] and
        max(audit['action_bound_violation'],audit['voltage_bound_violation'],audit['energy_balance_error_mwh'],
            audit['simultaneous_charge_discharge_mw'],audit['voltage_equation_error_pu2'],
            audit['reference_voltage_error_pu2'],audit['terminal_energy_error_mwh'],
            audit['planned_polygon_violation_mva'],audit['abs_q_auxiliary_violation_mvar'])<=1e-6)
    audit['passed']=bool(cost_locks_passed and audit['physics_passed'])
    actions={scene['id']:{name:av[j,mapping[s]].tolist() for j,name in enumerate(VARS)} for s,scene in enumerate(scenes)}
    network={scene['id']:{'P_pu':source_p[:,mapping[s]].tolist(),'Q_pu':source_q[:,mapping[s]].tolist(),
        'ell_pu':source_ell[:,mapping[s]].tolist(),'v_pu2':vv[:,mapping[s]].tolist(),
        'cone_gap_pu2':gap[:,mapping[s]].tolist()} for s,scene in enumerate(scenes)}
    result={'success':True,'primary_objective':float(optimum if minimize_eens else optimum*CURRENCY),
        'secondary_sum_cost_yuan':float(second['objective_solver_units']*CURRENCY),
        'third_nonreference_abs_q':float(third['objective_solver_units']) if third else None,
        'objective_policy':list(PROTOCOL['lexicographic_objectives']),
        'certificate_only_cost_search':certificate_only,'optimization_shedding_contract':'exact zero; 1e-7 only independent acceptance tolerance',
        'certificate_finite_iterate_without_cost_optimality':certificate_iterate_only,
        'actions':actions,'network':network,'config':cfg,'physics':dict(PHYS),'initial_mwh':initial,
        'filtration':filtration,'candidate_ids':[s['id'] for s in scenes],'information_nodes':nodes,
        'internal_base_mva':INTERNAL_BASE,'saved_network_base_mva':BASE,
        'scenario_node_mapping':mapping.tolist(),'solver_stats':stats,'audit':audit,'cache_key':key,
        'eens_caps':eens_caps,'scenario_costs':{scene['id']:float(costs[s].value) for s,scene in enumerate(scenes)},
        'scenario_eens':{scene['id']:float(eens[s].value) for s,scene in enumerate(scenes)}}
    result['R6_variant']=variant;result['loss_regularizer_yuan_per_mwh']=penalty
    result['scenario_regularized_costs']={s['id']:float(recomputed_costs[i]) for i,s in enumerate(scenes)}
    result['scenario_planned_loss_mwh']={s['id']:float(recomputed_losses[i]) for i,s in enumerate(scenes)}
    result['audit']['cost_lock_quantity']='raw_cost_plus_regularizer' if penalty else 'raw_cost'
    result['audit']['raw_max_cost_yuan']=float(max(raw_costs));result['audit']['raw_sum_cost_yuan']=float(sum(raw_costs))
    if loss_certificate:
        result['primary_objective']=float(optimum);result['primary_objective_unit']='MWh_active_line_loss'
        result['secondary_sum_cost_yuan']=None
        for field in ['first_primal_yuan','second_primal_yuan','first_lock_change_yuan','second_lock_change_yuan','first_lock_signed_excess_yuan','second_lock_signed_excess_yuan']:
            result['audit'][field]=None
    else:result['primary_objective_unit']='regularized_yuan' if penalty else 'yuan'
    if minimize_eens:result['minimum_eens_relaxation']=float(optimum)
    _CACHE[key]=result
    return deepcopy(result)


def evaluate_ac_path(profile,scene,plan):
    """Only stored actions and a current-hour AC equation solve; NEVER optimize."""
    if not plan['success']:return {'success':False,'reason':'failed_plan'}
    sid=scene['id']
    if sid in plan.get('ac_audit_paths',{}):return deepcopy(plan['ac_audit_paths'][sid])
    if sid not in plan['actions']:return {'success':False,'reason':'unrepresented_scene'}
    a=plan['actions'][sid];cfg=plan['config'];net=plan['network'][sid]
    capacities=capacity_histories([scene],cfg)[0];hourly=[]
    for t in range(len(profile['load_mw'])):
        gridcap,gencap=capacities[t];ref='grid' if gridcap>0 else 'generator';refbus=1 if ref=='grid' else 6
        action=np.array([a[name][t] for name in VARS])
        p0=NODAL['pw']*profile['load_mw'][t]-NODAL['pvshare']*profile['pv_mw'][t]
        q0=NODAL['qw']*profile['load_mw'][t]
        p=p0+NODAL['p']@action;q=q0+NODAL['q']@action
        # Remove the entire planned reference injection. BFS returns required
        # actual reference, including total loss. Only its difference is charged.
        p[refbus-1]+=a[ref][t];q[refbus-1]+=a['q_'+ref][t]
        COUNTS['ac_hours']+=1;flow=solve_radial(NETWORK,p,q,reference_bus=refbus)
        actualref=flow['reference_s_mva'];vm=abs(flow['voltage']);loss=flow['losses_s_mva']
        plannedref=complex(a[ref][t],a['q_'+ref][t]);delta=actualref-plannedref
        plannedell=np.array(net['ell_pu'])[:,t];plannedv=np.sqrt(np.maximum(0,np.array(net['v_pu2'])[:,t]))
        modeledloss=complex(R@plannedell,X@plannedell)*BASE
        devices={'grid':complex(a['grid'][t],a['q_grid'][t]),'generator':complex(a['generator'][t],a['q_generator'][t]),
                 'battery':complex(a['discharge'][t]-a['charge'][t],a['q_battery'][t])};devices[ref]=actualref
        violations=[];limit=TOL['actual_device_limit'];margins={}
        if not flow['converged'] or flow['max_nodal_residual_mva']>TOL['network_balance_mw_mvar']:violations.append('AC_balance')
        if min(vm)<PHYS['vmin']-limit or max(vm)>PHYS['vmax']+limit:violations.append('actual_voltage')
        if max(abs(delta.real),abs(delta.imag))>TOL['planned_ac_reference_pq_mw_mvar']:violations.append('planned_AC_reference_PQ')
        verror=float(max(abs(vm-plannedv)))
        if verror>TOL['planned_ac_voltage_pu']:violations.append('planned_AC_voltage')
        for name,value in devices.items():
            pcap={'grid':gridcap,'generator':gencap,'battery':cfg['battery_power']}[name]
            qcap=PHYS['q_'+name] if pcap>0 else 0
            lower=-pcap if name=='battery' else 0
            if value.real>pcap+limit or value.real<lower-limit:violations.append(name+'_actual_P')
            if abs(value.imag)>qcap+limit:violations.append(name+'_actual_Q')
            if abs(value)>PHYS['s_'+name]+limit:violations.append(name+'_actual_S')
            planpcap=pcap-(PHYS['reserve_p'] if name==ref else 0.)
            planqcap=qcap-(PHYS['reserve_q'] if name==ref else 0.)
            plans=PHYS['s_'+name]-(PHYS['reserve_s'] if name==ref else 0.)
            if value.real>planpcap+limit or value.real<lower-limit:violations.append(name+'_actual_tight_P')
            if abs(value.imag)>planqcap+limit:violations.append(name+'_actual_tight_Q')
            if max(np.cos(angle)*value.real+np.sin(angle)*value.imag-plans*np.cos(np.pi/16) for angle in np.arange(16)*2*np.pi/16)>limit:
                violations.append(name+'_actual_tight_polygon')
            margins[name]={'p_upper_mw':float(pcap-value.real),'q_abs_mvar':float(qcap-abs(value.imag)),
                           's_mva':float(PHYS['s_'+name]-abs(value))}
        rate=profile['buy_price'][t] if ref=='grid' else cfg['generator_cost']
        currents=flow['branch_current_pu'];branches=[]
        for k,edge in enumerate(EDGES):
            sf=flow['voltage'][FROM[k]]*np.conj(currents[k])*BASE
            st=-flow['voltage'][TO[k]]*np.conj(currents[k])*BASE
            branches.append({'branch_id':edge['branch_id'],'p_from_mw':float(sf.real),'q_from_mvar':float(sf.imag),
                'p_to_mw':float(st.real),'q_to_mvar':float(st.imag),
                'current_a':float(abs(currents[k])*BASE/(np.sqrt(3)*NETWORK['base_kv'])*1000)})
        hourly.append({'hour':t,'reference_bus':refbus,'passed':not violations,'violations':violations,
            'planned_reference_p_mw':float(plannedref.real),'planned_reference_q_mvar':float(plannedref.imag),
            'actual_reference_p_mw':float(actualref.real),'actual_reference_q_mvar':float(actualref.imag),
            'reference_delta_p_mw':float(delta.real),'reference_delta_q_mvar':float(delta.imag),
            'planned_active_loss_mw':float(modeledloss.real),'planned_reactive_loss_mvar':float(modeledloss.imag),
            'actual_active_loss_mw':float(loss.real),'actual_reactive_loss_mvar':float(loss.imag),
            'delta_actual_cost_yuan':float(delta.real*rate),'vmin_pu':float(min(vm)),'vmax_pu':float(max(vm)),
            'plan_ac_voltage_error_pu':verror,'ac_balance_mva':flow['max_nodal_residual_mva'],
            'voltage_magnitude_pu':vm.tolist(),'device_margins':margins,'branches':branches,
            'max_current_a':max(b['current_a'] for b in branches)})
    critical=float(sum(a['shed_critical']));noncritical=float(sum(a['shed_noncritical']))
    cost=float(np.dot(profile['buy_price'],a['grid'])+cfg['generator_cost']*sum(a['generator'])+
        cfg['battery_cost']*(cfg['eta']*sum(a['charge'])+sum(a['discharge'])/cfg['eta'])+
        cfg['critical_voll']*critical+cfg['noncritical_voll']*noncritical)
    delta=sum(h['delta_actual_cost_yuan'] for h in hourly)
    pathcostokay=abs(delta)<=TOL['path_total_cost_error_yuan']
    return {'success':True,'ac_passed':all(h['passed'] for h in hourly) and pathcostokay,
        'path_cost_error_passed':pathcostokay,'failed_hours':sum(not h['passed'] for h in hourly),
        'planned_cost_yuan':cost,'actual_cost_yuan':cost+delta,'plan_ac_cost_error_yuan':delta,
        'critical_eens_mwh':critical,'noncritical_eens_mwh':noncritical,'eens_mwh':critical+noncritical,
        'active_loss_mwh':sum(h['actual_active_loss_mw'] for h in hourly),
        'reactive_loss_mvarh':sum(h['actual_reactive_loss_mvar'] for h in hourly),
        'vmin_pu':min(h['vmin_pu'] for h in hourly),'vmax_pu':max(h['vmax_pu'] for h in hourly),
        'max_current_a':max(h['max_current_a'] for h in hourly),'hourly':hourly,
        'evaluation':'stored_controls_current_AC_only; source_delta_not_total_loss_added_to_cost'}


def _audited_optimize(profile,scenes,initial,filtration,cfg,**kwargs):
    """One predeclared stricter re-solve, triggered only by physical audits."""
    key=_hash([profile,scenes,initial,filtration,cfg,kwargs,PROTOCOL])
    if key in _CHECKED_CACHE:return deepcopy(_CHECKED_CACHE[key])
    first=_optimize(profile,scenes,initial,filtration,cfg,**kwargs)
    def audit_paths(result):
        if result['success']:
            result['ac_audit_paths']={s['id']:evaluate_ac_path(profile,s,result) for s in scenes}
    audit_paths(first)
    strict=bool(first['success'] and all(s['status']=='optimal' for s in first['solver_stats']))
    failed_physics=bool(first['success'] and (not first['audit']['physics_passed'] or
        not all(a['ac_passed'] for a in first['ac_audit_paths'].values())))
    if strict and failed_physics:
        result=_optimize(profile,scenes,initial,filtration,cfg,**kwargs,feasibility_override=1e-10)
        audit_paths(result)
        result['numerical_refinement']={'attempted':True,'maximum_retries':1,'reason':'strict-optimal initial candidate failed unchanged physical/cone/AC audit',
            'refined_feastol':1e-10,'initial_result':first,'no_gold_or_effect_trigger':True}
    else:
        result=first
        result['numerical_refinement']={'attempted':False,'maximum_retries':1,'no_gold_or_effect_trigger':True}
    _CHECKED_CACHE[key]=deepcopy(result)
    return deepcopy(result)


def minimum_eens_oracle(profile,scene,initial_mwh=.5,config=None):
    COUNTS['oracle_requests']+=1;cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    key=_hash([profile,scene,initial_mwh,cfg])
    if key in _ORACLES:return deepcopy(_ORACLES[key])
    result=_audited_optimize(profile,[scene],initial_mwh,'full_reveal',cfg,
                     eens_caps={scene['id']:TOL['eens_contract_mwh']},certificate_only=True)
    if result['success']:
        ac=evaluate_ac_path(profile,scene,result)
        certified=bool(result['audit']['passed'] and ac['ac_passed'] and
            abs(ac['eens_mwh'])<=TOL['eens_contract_mwh'])
        result['ac_certificate']=ac;result['zero_eens_certified']=certified
        result['minimum_eens_interval_mwh']=[0.0,max(0.0,ac['eens_mwh'])] if certified else None
        result['oracle_interpretation']=('Tolerance-level certificate [0, upper<=1e-7 MWh], not a proof of mathematical exact zero'
            if certified else 'relaxation bound/candidate only; no certified near-zero interval')
    else:result['zero_eens_certified']=False
    _ORACLES[key]=result
    return deepcopy(result)


def plan_tree(profile,scenes,initial_mwh=.5,filtration='history',config=None):
    COUNTS['plan_requests']+=1;cfg=dict(DEFAULT_CONFIG);cfg.update(config or {})
    oracles={s['id']:minimum_eens_oracle(profile,s,initial_mwh,cfg) for s in scenes}
    if not all(o['zero_eens_certified'] for o in oracles.values()):
        return {'success':False,'stage':'uncertified_zero_eens_oracle','oracle_status':
            {sid:{'success':o['success'],'certified':o['zero_eens_certified'],'stage':o.get('stage')} for sid,o in oracles.items()}}
    caps={sid:0.0 for sid in oracles}
    return _audited_optimize(profile,scenes,initial_mwh,filtration,cfg,eens_caps=caps)
