"""Current-information PV curtailment recovery and independent AC evaluation."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
import numpy as np
from scipy.optimize import root

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from shared.network_dispatch import NETWORK,PHYS,VARS,_network_coefficients
from shared.network_case.radial_ac import solve_radial

OUT=Path(__file__).resolve().parent
TOL=json.loads((ROOT/'runs/R6/config.json').read_text(encoding='utf-8'))['recovery']['tolerances']
NODAL=_network_coefficients(NETWORK,1)
BASE=float(NETWORK['base_mva'])
EDGES=[e for e in NETWORK['branches'] if e['status']==1]
FROM=np.array([e['from_bus']-1 for e in EDGES]);TO=np.array([e['to_bus']-1 for e in EDGES])
Z=np.array([e['r_pu']+1j*e['x_pu'] for e in EDGES])
Y=np.zeros((33,33),complex)
for f,t,z in zip(FROM,TO,Z):
    Y[f,f]+=1/z;Y[t,t]+=1/z;Y[f,t]-=1/z;Y[t,f]-=1/z
COUNTS={'construction_ac_calls':0,'evaluation_ac_calls':0,'optimization_calls':0,'api_calls':0}

def json_ready(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):json_ready(v) for k,v in x.items()}
    if isinstance(x,list):return [json_ready(v) for v in x]
    return x

def injections(profile,node,action):
    t=node['hour'];ref='grid' if node['reference_bus']==1 else 'generator'
    av=np.array([action[k] for k in VARS])
    p=NODAL['pw']*profile['load_mw'][t]-NODAL['pvshare']*profile['pv_mw'][t]+NODAL['p']@av
    q=NODAL['qw']*profile['load_mw'][t]+NODAL['q']@av
    p[node['reference_bus']-1]+=action[ref]
    q[node['reference_bus']-1]+=action['q_'+ref]
    return p,q

def circuit(profile,node,action,independent=False):
    p,q=injections(profile,node,action);r=node['reference_bus']-1
    if not independent:
        COUNTS['construction_ac_calls']+=1
        f=solve_radial(NETWORK,p,q,reference_bus=node['reference_bus'])
        v=f['voltage'];current=f['branch_current_pu'];reference=f['reference_s_mva']
        converged=f['converged'];residual=f['max_nodal_residual_mva'];iterations=f['iterations']
    else:
        # Separate rectangular-coordinate Ybus equations, flat initialization.
        # scipy.root solves circuit equations only; it has no policy variables.
        COUNTS['evaluation_ac_calls']+=1
        mask=np.array([i for i in range(33) if i!=r]);demand=p+1j*q
        def unpack(x):
            vv=np.ones(33,complex);vv[mask]=x[:32]+1j*x[32:];return vv
        def mismatch(x):
            vv=unpack(x);f=(vv*np.conj(Y@vv)*BASE+demand)[mask]
            return np.r_[f.real,f.imag]
        sol=root(mismatch,np.r_[np.ones(32),np.zeros(32)],method='hybr',options={'xtol':1e-10,'maxfev':2000})
        v=unpack(sol.x);current=(v[FROM]-v[TO])/Z
        rr=v*np.conj(Y@v)*BASE+demand
        reference=rr[r];residual=float(np.max(np.abs(rr[mask])))
        converged=bool(sol.success);iterations=int(sol.nfev)
    sending=v[FROM]*np.conj(current)
    return {'converged':bool(converged),'residual':float(residual),'iterations':iterations,
        'reference_p':float(reference.real),'reference_q':float(reference.imag),
        'v':np.abs(v),'v_complex':v,'ell':np.abs(current)**2,
        'P_pu':sending.real,'Q_pu':sending.imag,'loss_p':float(np.sum(Z*np.abs(current)**2).real*BASE),
        'loss_q':float(np.sum(Z*np.abs(current)**2).imag*BASE)}

def physics(profile,node,action,flow,cfg):
    violations=[];tol=TOL['actual_device_limit'];t=node['hour']
    ref='grid' if node['reference_bus']==1 else 'generator'
    if not flow['converged'] or flow['residual']>TOL['network_balance_mw_mvar']:violations.append('AC_balance_or_convergence')
    if flow['v'].min()<PHYS['vmin']-tol or flow['v'].max()>PHYS['vmax']+tol:violations.append('voltage')
    devices={'grid':complex(action['grid'],action['q_grid']),
        'generator':complex(action['generator'],action['q_generator']),
        'battery':complex(action['discharge']-action['charge'],action['q_battery'])}
    devices[ref]=complex(flow['reference_p'],flow['reference_q'])
    margins={}
    for name,v in devices.items():
        pc={'grid':node['grid_cap'],'generator':node['generator_cap'],'battery':cfg['battery_power']}[name]
        qc=PHYS['q_'+name] if pc>0 else 0.;lower=-pc if name=='battery' else 0.
        tp=pc-(PHYS['reserve_p'] if name==ref else 0)
        tq=qc-(PHYS['reserve_q'] if name==ref else 0)
        ts=PHYS['s_'+name]-(PHYS['reserve_s'] if name==ref else 0)
        if v.real<lower-tol or v.real>pc+tol:violations.append(name+'_actual_P')
        if abs(v.imag)>qc+tol:violations.append(name+'_actual_Q')
        if abs(v)>PHYS['s_'+name]+tol:violations.append(name+'_actual_S')
        if v.real<lower-tol or v.real>tp+tol:violations.append(name+'_tight_P')
        if abs(v.imag)>tq+tol:violations.append(name+'_tight_Q')
        poly=max(np.cos(a)*v.real+np.sin(a)*v.imag-ts*np.cos(np.pi/16) for a in np.arange(16)*2*np.pi/16)
        if poly>tol:violations.append(name+'_tight_S_polygon')
        margins[name]={'P_upper_mw':float(pc-v.real),'P_lower_mw':float(v.real-lower),
            'Q_margin_mvar':float(qc-abs(v.imag)),'S_margin_mva':float(PHYS['s_'+name]-abs(v)),
            'tight_P_margin_mw':float(tp-v.real),'tight_Q_margin_mvar':float(tq-abs(v.imag)),'tight_polygon_margin_mva':float(-poly)}
    for name,lo,hi in [('charge',0,cfg['battery_power']),('discharge',0,cfg['battery_power']),
        ('energy',cfg['energy_min'],cfg['energy_max']),('curtail',0,profile['pv_mw'][t]),
        ('shed_critical',0,0),('shed_noncritical',0,0)]:
        if action[name]<lo-tol or action[name]>hi+tol:violations.append(name+'_bound')
    if max(0,profile['pv_mw'][t]-action['curtail'])/2>PHYS['s_pv_each']+tol:violations.append('pv_inverter_S')
    if min(action['charge'],action['discharge'])>tol:violations.append('simultaneous_charge_discharge')
    return violations,margins

def recover_node(profile,node,original,cfg):
    records=[]
    def trial(delta):
        a=dict(original);a['curtail']=original['curtail']+float(delta)
        f=circuit(profile,node,a)
        records.append({'delta_mw':float(delta),'reference_p_mw':f['reference_p'],
            'reference_q_mvar':f['reference_q'],'converged':f['converged'],'residual_mva':f['residual']})
        return a,f
    a0,f0=trial(0.)
    violations0,_=physics(profile,node,a0,f0,cfg)
    final_a,final_f=a0,f0;delta=0.;status='unchanged'
    if not f0['converged'] or f0['residual']>TOL['network_balance_mw_mvar']:
        status='initial_AC_failed'
    elif node['reference_bus']==1 and f0['reference_p'] < -TOL['actual_device_limit']:
        upper=max(0.,float(profile['pv_mw'][node['hour']]-original['curtail']))
        ahi,fhi=trial(upper)
        if not fhi['converged'] or fhi['residual']>TOL['network_balance_mw_mvar']:
            status='endpoint_AC_failed'
        elif upper<=0 or fhi['reference_p']<0:
            status='no_sign_bracket'
        else:
            lower=0.;status='root_iteration_limit'
            for iteration in range(40):
                middle=(lower+upper)/2;am,fm=trial(middle)
                if not fm['converged'] or fm['residual']>TOL['network_balance_mw_mvar']:
                    status='intermediate_AC_failed';break
                if fm['reference_p']>=0:upper=middle;ahi,fhi=am,fm
                else:lower=middle
                if upper-lower<=1e-8 and 0<=fhi['reference_p']<=1e-7:
                    final_a,final_f,delta=ahi,fhi,upper;status='recovered';break
    elif node['reference_bus']!=1 and f0['reference_p'] < -TOL['actual_device_limit']:
        status='island_not_supported'
    if status in ['unchanged','recovered']:
        final_violations,_=physics(profile,node,final_a,final_f,cfg)
        if final_violations:status='physical_gate_failed'
    else:final_violations=violations0
    # Preserve generator and all nonreference Q; only the PCC balances losses.
    if status in ['unchanged','recovered'] and node['reference_bus']==1:
        final_a['grid']=final_f['reference_p'];final_a['q_grid']=final_f['reference_q']
        final_a['abs_q_grid']=abs(final_f['reference_q'])
    return final_a,final_f,{'status':status,'delta_mw':float(delta),'root_evaluations':len(records),
        'trace':records,'original_physical_violations':violations0,'final_physical_violations':final_violations,
        'original_actual_reference_p':f0['reference_p'],'original_actual_reference_q':f0['reference_q'],
        'original_actual_loss_p':f0['loss_p'],'original_actual_loss_q':f0['loss_q']}

def cost(profile,a,cfg):
    return float(np.dot(profile['buy_price'],a['grid'])+cfg['generator_cost']*sum(a['generator'])+
        cfg['battery_cost']*(cfg['eta']*sum(a['charge'])+sum(a['discharge'])/cfg['eta'])+
        cfg['critical_voll']*sum(a['shed_critical'])+cfg['noncritical_voll']*sum(a['shed_noncritical']))
