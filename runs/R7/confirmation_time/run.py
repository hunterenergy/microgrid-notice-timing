"""Eight external confirmation times on the original 96 single-bus tasks. No API."""
from pathlib import Path
import sys,json,gzip,argparse
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from solver import plan_confirmed,evaluate_tree_path
from shared.dispatch_v3 import plan_tree
from runs.R3.confirmation.run_confirmation import load_parser_sets

OUT=ROOT/'outputs/R7'
HOURS=[2,4,6,7,8,10,14,18]
def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--parser-status',type=Path,help='Evaluate new LLM sets instead of the frozen parser CSV')
    args=parser.parse_args()
    OUT=args.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
    paths={'profiles':ROOT/'runs/R3/confirmation/profiles.json',
           'config':ROOT/'runs/R3/confirmation/config.json',
           'notices':ROOT/'runs/R2/independent_text/notices.json',
           'parser':args.parser_status or ROOT/'runs/R2/confirmation/parser_status.csv',
           'scenes':ROOT/'shared/scenes.json'}
    profiles=read(paths['profiles']);settings=read(paths['config']);cfg=settings['config']
    scenes=read(paths['scenes']);byid={s['id']:s for s in scenes};directory=list(byid)
    notices=read(paths['notices'])
    chosen=load_parser_sets(paths['parser'],notices,directory)
    assert len(profiles)*len(notices)*len(settings['initial_mwh'])==96
    if args.parser_status is None:
        assert chosen['X07']==directory
    p=next(p for p in profiles if p['date']=='2018-03-15')
    smoke=[]
    for ids in [directory,chosen['X10']]:
        candidates=[byid[s] for s in ids]
        for hour,old_mode in [(2,'full_reveal'),(24,'history')]:
            old=plan_tree(p,candidates,.5,old_mode,True,config=cfg)
            new=plan_confirmed(p,candidates,.5,hour,cfg)
            assert old['success'] and new['success']
            diff=max(abs(old['scenario_costs_native'][s]-new['scenario_costs_native'][s]) for s in ids)
            assert abs(old['objective']-new['objective'])<1e-5 and diff<1e-5
            smoke.append({'candidate_ids':ids,'hour':hour,'max_path_cost_difference':diff})
    print('Fixed endpoint gate passed.',flush=True)
    plans={};rows=[]
    def get_plan(p,e,ids,hour):
        key=f"{p['id']}|E{e}|{'|'.join(ids)}|T{hour}"
        if key not in plans:
            plan=plan_confirmed(p,[byid[s] for s in ids],e,hour,cfg)
            plan.update(profile_id=p['id'],date=p['date'])
            plans[key]=plan
        return key,plans[key]
    for hour in HOURS:
        for p in profiles:
            for e in settings['initial_mwh']:
                fullkey,full=get_plan(p,e,directory,hour)
                for n in notices:
                    textkey,text=get_plan(p,e,chosen[n['id']],hour)
                    gold=sorted(n['gold_plausible'],key=directory.index)
                    for sid in gold:
                        row={'confirmation_hour':hour,'episode_id':f"{p['id']}|E{e}|{n['id']}",
                             'date':p['date'],'initial_mwh':e,'notice_id':n['id'],'true_scene':sid,
                             'truth_weight':1/len(gold),'without_plan':fullkey,'with_plan':textkey}
                        a=evaluate_tree_path(p,full,sid);b=evaluate_tree_path(p,text,sid)
                        row['defined']=a['success'] and b['success']
                        row['failure_reason']=';'.join(x.get('reason','') for x in [a,b] if not x['success'])
                        for scope,result in [('without',a),('with',b)]:
                            if not result['success']:continue
                            act=result['actions']
                            row.update({f'{scope}_cost':result['total_cost'],f'{scope}_eens':result['eens_mwh'],
                                f'{scope}_charge_before08':sum(act['charge'][:8]),
                                f'{scope}_charge_02_08':sum(act['charge'][2:8]),
                                f'{scope}_charge_after08':sum(act['charge'][8:]),
                                f'{scope}_energy08':act['energy'][7],f'{scope}_energy18':act['energy'][17],
                                f'{scope}_grid_cost':float(np.dot(p['buy_price'],act['grid'])),
                                f'{scope}_gas_cost':cfg['generator_cost']*sum(act['generator']),
                                f'{scope}_battery_cost':cfg['battery_cost']*(cfg['eta']*sum(act['charge'])+sum(act['discharge'])/cfg['eta'])})
                        if row['defined']:
                            row['notice_value']=a['total_cost']-b['total_cost']
                            assert abs(a['eens_mwh']-b['eens_mwh'])<1e-6
                        rows.append(row)
        print(f'Confirmation {hour:02d}:00 done; unique policies={len(plans)}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'results.csv',index=False)
    with gzip.open(OUT/'plans.json.gz','wt',encoding='utf-8') as f:json.dump(plans,f,separators=(',',':'))
    summary=[]
    for hour,group in df.groupby('confirmation_hour',sort=True):
        episode=[]
        for eid,g in group.groupby('episode_id'):
            if g.defined.all():episode.append(float((g.notice_value*g.truth_weight).sum()))
        vals=np.array(episode)
        x=group[group.notice_id.eq('X10')&group.date.eq('2018-03-15')&group.initial_mwh.eq(.5)&group.true_scene.eq('normal')].iloc[0]
        summary.append({'confirmation_hour':hour,'scheduled_tasks':96,'defined_tasks':len(vals),
                        'mean_notice_value':float(vals.mean()) if len(vals) else np.nan,
                        'positive_tasks':int((vals>1e-5).sum()),'zero_tasks':int((abs(vals)<=1e-5).sum()),
                        'negative_tasks':int((vals< -1e-5).sum()),'min_notice_value':float(vals.min()) if len(vals) else np.nan,'max_notice_value':float(vals.max()) if len(vals) else np.nan,
                        **{f'x10_{c}':x.get(c,np.nan) for c in ['notice_value','without_charge_before08','with_charge_before08',
                         'without_charge_after08','with_charge_after08','without_energy08','with_energy08',
                         'without_energy18','with_energy18','without_cost','with_cost','without_grid_cost','with_grid_cost',
                         'without_gas_cost','with_gas_cost','without_battery_cost','with_battery_cost']}})
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    if args.parser_status is None:
        old=pd.read_csv(ROOT/'runs/R3/confirmation/paired_episode.csv')
        old=old[old.method.eq('reliability_matched_absolute')&old.weight_scheme.eq('uniform')].set_index('episode_id')
        first=df[df.confirmation_hour.eq(2)]
        endpoint={eid:float((g.notice_value*g.truth_weight).sum()) for eid,g in first.groupby('episode_id') if g.defined.all()}
        err=max(abs(v-old.loc[eid,'total_cost_llm_benefit_full_reveal']) for eid,v in endpoint.items())
        assert len(endpoint)==96 and err<1e-5
    print(pd.DataFrame(summary)[['confirmation_hour','defined_tasks','mean_notice_value','x10_without_charge_before08','x10_with_charge_before08']].to_string(index=False),flush=True)

if __name__=='__main__':main()
