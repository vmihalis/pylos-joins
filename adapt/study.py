"""Run one closed synthetic optimization cycle with an immutable comparator."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,json,platform
from pathlib import Path
import numpy as np
import scipy
from loop import policy,curvature,metrics
from loop.journal import Journal,digest,require
from . import generate,multiscale,voting,learner

ROOT=Path(__file__).resolve().parents[1]
BASES={'curvature':(curvature,1),'multiscale':(multiscale,0),'voting':(voting,0)}
R1='fe644f6c9aa4ebe47a1a107e7163c8fe50ba003b7d69ff4b41a97c73c585186b'

def plan(seed=20261213,smoke=False):
    require(type(seed) is int and seed>=0,'invalid seed')
    files=[p for sub in ['loop','adapt'] for p in sorted((ROOT/sub).glob('*.py'))]+[ROOT/'adapt/PLAN.md']
    panels={}
    for stage,n in [('train',80),('validation',60),('test',100)]:
        for regime in ('mixed','shift'):
            panels[stage+'_'+regime]=dict(regime=regime,n=6 if smoke else n,k=5 if smoke else 20,
                seed=int(digest(['pylos02',seed,smoke,stage,regime])[:15],16))
    return dict(root_seed=seed,panels=panels,smoke=smoke,
        sha={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        versions=[platform.python_version(),np.__version__,scipy.__version__],parent=R1)

def diagnose():
    old=json.loads((ROOT/'results/rehearsal01/complete.json').read_text())
    require(old['head']==R1 and old['summary']['winner']=='curvature.1','prior result changed')
    shift=old['summary']['tests']['shift']['curvature.1']
    heavy=shift['severity']['heavy']
    require(heavy['correct']==0 and heavy['matched']==12 and shift['threshold']==.35,'wrong prior failure')
    return dict(problem='shifted heavy wear',recovered=heavy['correct'],available=heavy['matched'],
                interventions=[m.HYPOTHESIS for m in (multiscale,voting)]+['learn a null option'])

def panel(j,name,config,seen):
    qs,truth=generate.make_panel(**config)
    ids=set()
    for q in qs:
        for r in [q]+q['candidates']:
            z=np.array(r['edge'])
            z=z[np.linspace(0,len(z)-1,12).round().astype(int)]
            d=np.linalg.norm(z[None,:,:]-z[:,None,:],axis=-1).round(8)
            ids.add(min(digest(d.tolist()),digest(d[::-1,::-1].tolist())))
    require(not ids.intersection(seen),'cross-panel duplicate')
    seen.update(ids)
    j.event('panel',dict(name=name,params=config),lambda:dict(public=digest(qs),truth=digest(truth),fingerprints=len(ids)))
    raw={}
    for key,(module,index) in BASES.items():
        cfg=module.GRID[index]
        raw[key]=j.event('measure',dict(name=name+'/'+key,params=cfg),lambda:policy.measure(qs,module,cfg))
        require(all(isinstance(rows,list) for rows in raw[key].values()),'method failed, see event log')
    return qs,truth,raw

def pool(panels):
    qs=[]; truth={}; raw={k:{} for k in BASES}
    for x,y,z in panels:
        require(not set(y).intersection(truth),'repeated query')
        qs+=x; truth.update(y)
        for k in raw:raw[k].update(z[k])
    return qs,truth,raw

def choose(qs,truth,raw,model):
    all_scores=dict(raw,learned=learner.predict(raw,model))
    grid={}; options=[]
    for name in ['learned','multiscale','voting']:
        grid[name]=policy.fit(qs,truth,all_scores[name])['curve']
        for trial in grid[name]:
            m=trial['metrics']
            if 50*m['false_join']<=m['unmatched'] and not (m['wrong_partner'] or m['failures']):
                options.append((name,trial))
    require(len(options)>0,'no eligible candidate')
    name,trial=max(options,key=lambda pair:(policy.quality(pair[1]['metrics']),pair[1]['threshold']))
    return dict(winner=name,threshold=trial['threshold'],metrics=trial['metrics'],all_trials=grid)

def score(panel,locked):
    qs,truth,raw=panel
    new=locked['winner']
    proposal=learner.predict(raw,locked['model']) if new=='learned' else raw[new]
    methods={'incumbent':(raw['curvature'],.35),'proposal':(proposal,locked['threshold'])}
    result={}; paired={}
    for who,(r,t) in methods.items():
        result[who]=policy.describe(qs,truth,r,t)
        for q,pred in policy.decisions(r,t).items():
            mate=truth[q]['partner']
            u=int(mate is None) if pred['decision']=='abstain' else (1 if pred['rank'][0]==mate else -1)
            paired.setdefault(q,{})[who]=u
    result['utility_changes']={q:r['proposal']-r['incumbent'] for q,r in paired.items()}
    return result

def decide(tests):
    pooled={}
    for who in ['incumbent','proposal']:
        rows=[v[who] for v in tests.values()]
        m={k:sum(r['metrics'][k] for r in rows) for k in rows[0]['metrics'] if k!='utility'}
        m['utility']=(m['correct']+m['correct_absent']-m['wrong_partner']-m['false_join']-m['failures'])/(m['matched']+m['unmatched'])
        for k in ['correct','matched','pose_correct']:
            m['heavy_'+k]=sum(r['severity'].get('heavy',{}).get(k,0) for r in rows)
        pooled[who]=m
    a,b=pooled['incumbent'],pooled['proposal']
    gates=dict(improved=b['utility']>a['utility'],
        both_regimes=all(r['proposal']['metrics']['utility']>=r['incumbent']['metrics']['utility'] for r in tests.values()),
        heavy=b['heavy_correct']>a['heavy_correct'],pose=b['pose_correct']>=a['pose_correct'],
        false_join=b['false_join']<=a['false_join'],wrong_partner=b['wrong_partner']<=a['wrong_partner'],
        no_failures=not (a['failures'] or b['failures']))
    diff=[v for r in tests.values() for v in r['utility_changes'].values()]
    require(abs(sum(diff)/len(diff)-(b['utility']-a['utility']))<1e-10,'inconsistent paired scores')
    return dict(pooled=pooled,gates=gates,paired=dict(wins=sum(x>0 for x in diff),losses=sum(x<0 for x in diff),
        tied=diff.count(0)),promote_for_development=all(gates.values()),
        next='Use independent measured edges. Keep the incumbent available. No more tuning on these cases.',
        archaeological_claim=False)

def run(out,seed=20261213,smoke=False,replay=False,before_test=False,quiet=False):
    cfg=plan(seed,smoke); seen=set()
    with Journal(out,replay=replay,quiet=quiet) as j:
        j.event('diagnose',cfg,diagnose)
        def build(stage):
            return {key:panel(j,key,params,seen) for key,params in cfg['panels'].items() if key.startswith(stage+'_')}
        _,y,z=pool(build('train').values())
        model=j.event('train',dict(ids=digest(sorted(y))),lambda:learner.fit(z,y))
        x,y,z=pool(build('validation').values())
        val=j.event('validate',dict(model=digest(model)),lambda:choose(x,y,z,model))
        lock=dict(model=model,winner=val['winner'],threshold=val['threshold'],incumbent='curvature.1',cutoff=.35)
        lock=j.event('freeze',dict(validation=digest(val)),lambda:lock)
        freeze=j.prev
        if before_test and not j.sealed and j.seq>=j.count:
            return dict(winner=lock['winner'],threshold=lock['threshold'],freeze=freeze)
        tests={}
        for name,p in build('test').items():
            tests[name]=j.event('score',dict(name=name,freeze=freeze),lambda:score(p,lock))
        verdict=j.event('decision',dict(tests=digest(tests)),lambda:decide(tests))
        return j.finish(dict(winner=lock['winner'],threshold=lock['threshold'],freeze=freeze,plan=digest(cfg),
            verdict=verdict,tests={k:{a:b for a,b in r.items() if a!='utility_changes'} for k,r in tests.items()}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=20261213)
    for flag in ['smoke','replay','before-test']:p.add_argument('--'+flag,action='store_true')
    result=run(**vars(p.parse_args()))
    print(json.dumps(result.get('summary',{}).get('verdict',result),sort_keys=True))
