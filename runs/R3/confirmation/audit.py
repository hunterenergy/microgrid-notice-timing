"""Audit or extract saved R3 policy archives without optimization or API calls."""
from pathlib import Path
import argparse, gzip, hashlib, json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VARS = ['grid','generator','charge','discharge','energy','curtail','shed_critical','shed_noncritical']

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['main','battery_190','battery_760'], default='main')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/R3_audit')
    parser.add_argument('--extract', action='store_true', help='Also extract the original JSON bytes into the output directory')
    args = parser.parse_args()
    src = HERE if args.variant == 'main' else HERE/args.variant
    out = args.output.resolve()/args.variant
    assert out != src.resolve(), 'Audit output must not overwrite archived results'
    out.mkdir(parents=True, exist_ok=True)
    data = gzip.decompress((src/'policy_traces.json.gz').read_bytes())
    digest = hashlib.sha256(data).hexdigest()
    plans = json.loads(data)
    table = pd.read_csv(src/'plans.csv')
    truth = pd.read_csv(src/'per_true_scene.csv')
    profiles = {p['id']:p for p in read(HERE/'profiles.json')}
    scenes = {s['id']:s for s in read(ROOT/'shared/scenes.json')}
    notices = {n['id']:n for n in read(ROOT/'runs/R2/independent_text/notices.json')}
    assert len(table) == len(plans) == (768 if args.variant == 'main' else 384)
    assert len(truth) == (1536 if args.variant == 'main' else 768)
    assert set(table.plan_key) == set(plans) and table.episode_id.nunique() == 96
    errors = {}
    values = {}
    def bound(name, value, tolerance=1e-5):
        value = float(np.max(np.abs(value)))
        errors[name] = max(errors.get(name, 0.), value)
        assert value <= tolerance, (name, value)
    for row in table.itertuples():
        plan = plans[row.plan_key]
        assert bool(plan['success']) == row.success
        if not plan['success']:
            continue
        p, cfg = profiles[row.profile_id], plan['config']
        load, pv, price = [np.asarray(p[k]) for k in ['load_mw','pv_mw','buy_price']]
        capacities = {}
        for sid, raw in plan['actions'].items():
            a = {k:np.asarray(raw[k]) for k in VARS}
            cap = {'grid':np.full(24,cfg['grid_cap']), 'generator':np.full(24,cfg['generator_cap'])}
            for event in scenes[sid]['events']:
                sl = slice(event['start'],event['end'])
                cap[event['asset']][sl] = np.minimum(cap[event['asset']][sl],event['cap_mw'])
            capacities[sid] = list(zip(cap['grid'],cap['generator']))
            upper = {**cap,'charge':cfg['battery_power'],'discharge':cfg['battery_power'],
                     'energy':cfg['energy_max'],'curtail':pv,'shed_critical':load*cfg['critical_fraction'],
                     'shed_noncritical':load*(1-cfg['critical_fraction'])}
            for var in VARS:
                assert a[var].shape == (24,) and np.isfinite(a[var]).all()
                low = cfg['energy_min'] if var == 'energy' else 0
                bound('bounds',max(0.,float(np.max(low-a[var])),float(np.max(a[var]-upper[var]))))
            bound('power_balance',a['grid']+a['generator']+a['discharge']-a['charge']-a['curtail']+a['shed_critical']+a['shed_noncritical']-load+pv)
            bound('energy_balance',np.diff(np.r_[row.initial_mwh,a['energy']])-cfg['eta']*a['charge']+a['discharge']/cfg['eta'])
            bound('terminal_energy',a['energy'][-1]-row.initial_mwh)
            critical, noncritical = [float(a[k].sum()) for k in ['shed_critical','shed_noncritical']]
            operating = float(price@a['grid']+cfg['generator_cost']*a['generator'].sum()+cfg['battery_cost']*(cfg['eta']*a['charge'].sum()+a['discharge'].sum()/cfg['eta']))
            cost = operating+cfg['critical_voll']*critical+cfg['noncritical_voll']*noncritical
            bound('stored_cost',cost-plan['scenario_costs_native'][sid])
            if plan['eens_caps'] is not None:
                bound('reliability_cap',max(0.,critical+noncritical-plan['eens_caps'][sid]),1e-6)
            values[row.plan_key,sid] = dict(total_cost=cost,operating_cost=operating,critical_eens_mwh=critical,noncritical_eens_mwh=noncritical,eens_mwh=critical+noncritical,precharge_mwh=float(a['charge'][:2].sum()),prefix_end_energy_mwh=float(a['energy'][1]))
        for t in range(24):
            groups = {}
            for sid in plan['candidate_ids']:
                key = tuple(capacities[sid][:t+1]) if row.filtration == 'history' else ('shared' if t < 2 else sid)
                groups.setdefault(key,[]).append(sid)
            for group in groups.values():
                for sid in group[1:]:
                    for var in VARS:
                        bound('nonanticipativity',plan['actions'][sid][var][t]-plan['actions'][group[0]][var][t])
    for row in truth.itertuples():
        value = values.get((row.plan_key,row.true_scene))
        assert bool(value) == row.policy_defined
        if value:
            for metric, actual in value.items():bound('truth_'+metric,actual-getattr(row,metric))
    for key, group in truth.groupby('plan_key'):
        assert set(group.true_scene) == set(notices[group.notice_id.iloc[0]]['gold_plausible'])
    report = dict(passed=True,optimization_calls=0,variant=args.variant,episodes=96,plans=len(plans),truth_rows=len(truth),failed_plans=int((~table.success).sum()),undefined_truth_rows=int((~truth.policy_defined).sum()),uncompressed_sha256=digest,max_errors=errors)
    if args.extract:(out/'policy_traces.json').write_bytes(data)
    print(json.dumps(report))

if __name__ == '__main__':
    main()
