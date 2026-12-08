"""Loss-free energy necessary condition, no optimization or feasibility sufficiency claim."""
def check_island_window(profile,initial_mwh,start,end,config,reference_reserve_mw=0.03):
    # Deliberately optimistic: maximum PV and continuous DG, no line losses,
    # maximum possible pre-event charging and minimum allowed final energy.
    before=min(config['energy_max'],initial_mwh+start*config['battery_power']*config['eta'])
    battery=config['eta']*(before-config['energy_min'])
    net=sum(profile['load_mw'][start:end])-sum(profile['pv_mw'][start:end])
    dg=max(0,config['generator_cap']-reference_reserve_mw)*(end-start)
    return {'start':start,'end':end,'initial_mwh':initial_mwh,'net_load_lower_bound_mwh':net,
        'pre_event_energy_upper_bound_mwh':before,'battery_delivered_upper_bound_mwh':battery,
        'DG_energy_upper_bound_mwh':dg,'total_delivered_upper_bound_mwh':dg+battery,
        'necessary_energy_deficit_mwh':max(0,net-dg-battery),'necessary_condition_failed':net>dg+battery+1e-9,
        'reserve_mw':reference_reserve_mw,'interpretation':'Failure proves zero-shedding infeasible in the stated domain; passing proves nothing about feasibility.'}
