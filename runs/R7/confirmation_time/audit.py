"""Independent saved-policy audit. No solver import or optimization call."""
from pathlib import Path
import json, gzip, argparse
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HOURS = [2, 4, 6, 7, 8, 10, 14, 18]
VARS = ['grid', 'generator', 'charge', 'discharge', 'energy', 'curtail',
        'shed_critical', 'shed_noncritical']

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=HERE)
    args=parser.parse_args()
    source=args.input.resolve()
    with gzip.open(source / 'plans.json.gz', 'rt', encoding='utf-8') as f:
        plans = json.load(f)
    profiles = {p['id']: p for p in read(ROOT / 'runs/R3/confirmation/profiles.json')}
    settings = read(ROOT / 'runs/R3/confirmation/config.json')
    scenes = {s['id']: s for s in read(ROOT / 'shared/scenes.json')}
    notices = {n['id']: n for n in read(ROOT / 'runs/R2/independent_text/notices.json')}
    parser = pd.read_csv(ROOT / 'runs/R2/confirmation/parser_status.csv')
    chosen = {r.notice_id: r.chosen.split('|') for r in parser.itertuples()
              if r.information_set == 'llm_set'}
    results = pd.read_csv(source / 'results.csv')
    summary = pd.read_csv(source / 'summary.csv')
    peaks, errors, metrics, reliability = {}, [], {}, {}

    def check(condition, message):
        if not condition:
            errors.append(message)

    def bound(name, value, tol=1e-5):
        value = float(value)
        peaks[name] = max(peaks.get(name, 0.), value)
        check(value <= tol, f'{name}: {value}')

    def capacities(plan, sid):
        cfg = plan['config']
        cap = {'grid': np.full(24, cfg['grid_cap'], dtype=float),
               'generator': np.full(24, cfg['generator_cap'], dtype=float)}
        for event in scenes[sid]['events']:
            sl = slice(event['start'], event['end'])
            cap[event['asset']][sl] = np.minimum(cap[event['asset']][sl], event['cap_mw'])
        return cap

    def groups(plan, hour, confirmation):
        buckets = {}
        for sid in plan['candidate_ids']:
            cap = capacities(plan, sid)
            key = sid if hour >= confirmation else tuple(zip(cap['grid'][:hour+1], cap['generator'][:hour+1]))
            buckets.setdefault(key, []).append(sid)
        return list(buckets.values())

    def na_error(plan, confirmation):
        return max((abs(plan['actions'][sid][v][t] - plan['actions'][group[0]][v][t])
                    for t in range(24) for group in groups(plan, t, confirmation)
                    for sid in group[1:] for v in VARS), default=0.)

    for key, plan in plans.items():
        check(plan['success'], 'Failed plan: ' + key)
        if not plan['success']:
            continue
        cfg, p = plan['config'], profiles[plan['profile_id']]
        check(all(cfg[k] == v for k, v in settings['config'].items()), 'Changed physical config')
        check(set(plan['actions']) == set(plan['candidate_ids']), 'Changed candidate actions')
        check(plan['confirmation_hour'] in HOURS, 'Unexpected confirmation time')
        check(plan['information_groups'] == [groups(plan, t, plan['confirmation_hour']) for t in range(24)],
              'Information partition mismatch: ' + key)
        bound('nonanticipativity_mw_or_mwh', na_error(plan, plan['confirmation_hour']))
        for sid, raw in plan['actions'].items():
            a = {k: np.asarray(raw[k], dtype=float) for k in VARS}
            check(all(x.shape == (24,) and np.isfinite(x).all() for x in a.values()), 'Bad action array')
            load, pv, price = [np.asarray(p[k]) for k in ['load_mw', 'pv_mw', 'buy_price']]
            cap = capacities(plan, sid)
            upper = {**cap, 'charge': cfg['battery_power'], 'discharge': cfg['battery_power'],
                     'energy': cfg['energy_max'], 'curtail': pv,
                     'shed_critical': load*cfg['critical_fraction'],
                     'shed_noncritical': load*(1-cfg['critical_fraction'])}
            for v in VARS:
                lower = cfg['energy_min'] if v == 'energy' else 0.
                bound('bound_violation', max(0., np.max(lower-a[v]), np.max(a[v]-upper[v])))
            balance = a['grid']+a['generator']+a['discharge']-a['charge']-a['curtail']+a['shed_critical']+a['shed_noncritical']-load+pv
            previous = np.r_[plan['initial_mwh'], a['energy'][:-1]]
            bound('power_balance_mw', np.max(np.abs(balance)))
            bound('soc_balance_mwh', np.max(np.abs(a['energy']-previous-cfg['eta']*a['charge']+a['discharge']/cfg['eta'])))
            bound('terminal_soc_mwh', abs(a['energy'][-1]-plan['initial_mwh']))
            bound('simultaneous_charge_discharge_mw', max(np.minimum(a['charge'], a['discharge'])))
            critical, noncritical = a['shed_critical'].sum(), a['shed_noncritical'].sum()
            grid_cost = float(price @ a['grid'])
            gas_cost = float(cfg['generator_cost']*a['generator'].sum())
            battery_cost = float(cfg['battery_cost']*(cfg['eta']*a['charge'].sum()+a['discharge'].sum()/cfg['eta']))
            cost = grid_cost+gas_cost+battery_cost+cfg['critical_voll']*critical+cfg['noncritical_voll']*noncritical
            eens = float(critical+noncritical)
            bound('stored_cost_error_yuan', abs(cost-plan['scenario_costs_native'][sid]))
            bound('stored_eens_error_mwh', abs(eens-plan['scenario_eens'][sid]))
            bound('reliability_cap_violation_mwh', max(0., eens-plan['eens_caps'][sid]))
            bound('minimax_lock_violation_yuan', max(0., cost-plan['objective']-1e-6))
            rid = (plan['profile_id'], plan['initial_mwh'], sid)
            if rid in reliability:
                bound('reliability_cap_variation_mwh', abs(plan['eens_caps'][sid]-reliability[rid]), 1e-10)
            reliability[rid] = plan['eens_caps'][sid]
            metrics[(key, sid)] = {'cost':cost, 'eens':eens, 'critical_eens':float(critical),
                'charge_before08':float(a['charge'][:8].sum()), 'charge_02_08':float(a['charge'][2:8].sum()),
                'charge_after08':float(a['charge'][8:].sum()), 'energy08':float(a['energy'][7]),
                'energy18':float(a['energy'][17]), 'grid_cost':grid_cost, 'gas_cost':gas_cost,
                'battery_cost':battery_cost}

    check(sorted(results.confirmation_hour.unique().tolist()) == HOURS, 'Missing confirmation hours')
    check(results.defined.all(), 'Undefined truth rows')
    check(not results.duplicated(['confirmation_hour','episode_id','true_scene']).any(), 'Duplicate truth rows')
    task_values = []
    for row in results.itertuples():
        left, right = plans[row.without_plan], plans[row.with_plan]
        check(left['candidate_ids'] == list(scenes), 'Without-notice set changed')
        check(right['candidate_ids'] == chosen[row.notice_id], 'With-notice set changed')
        check(row.true_scene in notices[row.notice_id]['gold_plausible'], 'Unexpected truth')
        for plan in [left, right]:
            check(plan['confirmation_hour'] == row.confirmation_hour and plan['date'] == row.date
                  and plan['initial_mwh'] == row.initial_mwh, 'Plan metadata mismatch')
        for scope, pkey in [('without',row.without_plan), ('with',row.with_plan)]:
            m = metrics[(pkey,row.true_scene)]
            for name, value in m.items():
                if name != 'critical_eens':
                    bound('result_'+name+'_error', abs(value-getattr(row,scope+'_'+name)))
        a, b = metrics[(row.without_plan,row.true_scene)], metrics[(row.with_plan,row.true_scene)]
        bound('paired_eens_difference_mwh', abs(a['eens']-b['eens']), 1e-6)
        bound('paired_critical_eens_difference_mwh', abs(a['critical_eens']-b['critical_eens']), 1e-6)
        bound('notice_value_error_yuan', abs(a['cost']-b['cost']-row.notice_value))
    for (hour,eid), group in results.groupby(['confirmation_hour','episode_id']):
        gold = notices[group.notice_id.iloc[0]]['gold_plausible']
        check(set(group.true_scene) == set(gold), 'Missing truth for task')
        bound('truth_weight_error', max(abs(group.truth_weight-1/len(gold))), 1e-14)
        task_values.append({'confirmation_hour':hour, 'episode_id':eid,
                            'value':float(group.notice_value.mean())})
    tasks = pd.DataFrame(task_values)
    for row in summary.itertuples():
        vals = tasks[tasks.confirmation_hour.eq(row.confirmation_hour)].value
        check(len(vals) == row.defined_tasks == row.scheduled_tasks == 96, 'Task count mismatch')
        bound('summary_mean_error_yuan', abs(vals.mean()-row.mean_notice_value))
        bound('summary_extrema_error_yuan', max(abs(vals.min()-row.min_notice_value),abs(vals.max()-row.max_notice_value)))
        check(((vals>1e-5).sum(), (abs(vals)<=1e-5).sum(), (vals< -1e-5).sum()) ==
              (row.positive_tasks,row.zero_tasks,row.negative_tasks), 'Task sign counts mismatch')
        x = results[results.confirmation_hour.eq(row.confirmation_hour) & results.notice_id.eq('X10') &
                    results.date.eq('2018-03-15') & results.initial_mwh.eq(.5) & results.true_scene.eq('normal')]
        check(len(x) == 1, 'Fixed X10 identity mismatch')
        for field in summary.columns:
            if field.startswith('x10_'):
                bound('summary_x10_error', abs(float(x.iloc[0][field[4:]])-getattr(row,field)))
    check(len(tasks) == 8*96, 'Missing task grid')
    zero = results[results.notice_id.eq('X07')]
    bound('X07_identical_set_cost_difference_yuan', max(abs(zero.notice_value)), 1e-7)

    # Compare existing 07/08 policies under each other's information constraints.
    # Equal objective levels + mutual feasibility + different actions certify
    # an observed numerical alternative, but failure does not prove uniqueness.
    fixed = results[results.notice_id.eq('X10') & results.date.eq('2018-03-15') &
                    results.initial_mwh.eq(.5) & results.true_scene.eq('normal')].set_index('confirmation_hour')
    alternatives = {}
    for scope in ['without','with']:
        p7 = plans[fixed.loc[7,scope+'_plan']]
        p8 = plans[fixed.loc[8,scope+'_plan']]
        dmax = max(abs(p7['actions'][s][v][t]-p8['actions'][s][v][t])
                   for s in p7['candidate_ids'] for v in VARS for t in range(24))
        primary = abs(p7['objective']-p8['objective'])
        secondary = abs(sum(p7['scenario_costs_native'].values())-sum(p8['scenario_costs_native'].values()))
        cross78, cross87 = na_error(p7,8), na_error(p8,7)
        alternatives[scope] = {'policy07_under08_nonanticipativity_error':cross78,
            'policy08_under07_nonanticipativity_error':cross87,'primary_objective_difference_yuan':primary,
            'sum_cost_secondary_difference_yuan':secondary,'max_action_difference':dmax,
            'normal_path_cost_difference_yuan':p7['scenario_costs_native']['normal']-p8['scenario_costs_native']['normal'],
            'observed_numerical_alternative_optima':bool(max(cross78,cross87)<1e-5 and primary<1e-5 and secondary<1e-5 and dmax>1e-5),
            'uniqueness_not_established':True}
    report = {'passed':not errors, 'optimization_calls':0, 'unique_policies':len(plans),
              'independently_checked_scene_paths':len(metrics), 'paired_truth_rows':len(results),
              'tasks':len(tasks), 'max_errors':peaks,
              'x10_07_08_existing_policy_comparison':alternatives,
              'mean_notice_value_by_hour':summary[['confirmation_hour','mean_notice_value']].to_dict('records'),
              'fixed_x10':summary[['confirmation_hour','x10_notice_value','x10_without_charge_before08','x10_with_charge_before08',
                                  'x10_without_grid_cost','x10_with_grid_cost','x10_without_gas_cost','x10_with_gas_cost',
                                  'x10_without_battery_cost','x10_with_battery_cost']].to_dict('records'),
              'limitations':['Saved-action checks cannot establish unique optimal charging trajectories.',
                             'Matching EENS caps uses frozen oracle outputs; no independent optimum was recomputed.',
                             'Both controllers know the confirmation schedule from 00:00; this is a planned policy comparison.'],
              'errors':errors}
    print(json.dumps({k:report[k] for k in ['passed','optimization_calls','unique_policies','independently_checked_scene_paths',
                     'paired_truth_rows','tasks','max_errors','x10_07_08_existing_policy_comparison','errors']},ensure_ascii=False,indent=2))
    if errors:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
