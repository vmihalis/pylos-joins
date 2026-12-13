"""Offline feedback loop for the synthetic engineering rehearsal. Run as python -B -m loop.run."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,hashlib,platform
from pathlib import Path
import numpy as np
import scipy
from . import synthetic,metrics,policy
from .journal import digest,Journal,Paused,require

DEFAULT_SEED=20261213
BASE='baseline.0'

def plan(seed,small=False):
    require(type(seed) is int and seed>=0,'invalid seed')
    folder=Path(__file__).parent
    code={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted([*folder.glob('*.py'),folder/'PLAN.md'])}
    sizes=[20,60,60,100,100] if not small else [4,4,4,4,4]
    panels={name:dict(n=n,k=20 if not small else 6,
            regime=name if name in ('clean','shift') else 'mixed',
            seed=int(digest(['fixture' if small else 'rehearsal',seed,name])[:15],16))
            for name,n in zip(('clean','dev','validation','mixed','shift'),sizes)}
    return dict(protocol='pylos-synthetic-01',root_seed=seed,smoke=small,
            panels=panels,files=code,versions=[platform.python_version(),np.__version__,scipy.__version__],
            grid_trials=9,thresholds=policy.THRESHOLDS,pose_limit=metrics.POSE_LIMIT,
            methods={k:dict(hypothesis=m.HYPOTHESIS,grid=m.GRID) for k,m in policy.METHODS.items()},
            purpose='Software rehearsal only. Simulated edges. No independent blinding or model inference.')

def generate(j,name,params,seen):
    queries,key=synthetic.make_panel(**params)
    fingerprints=[]
    for q in queries:
        for edge in [q]+q['candidates']:
            points=np.array(edge['edge'])
            # Pairwise distances between a subset of ordered points resist rigid transforms.
            z=points[np.linspace(0,len(points)-1,12).round().astype(int)]
            d=np.linalg.norm(z[None,:,:]-z[:,None,:],axis=-1).round(8)
            fingerprints.append(min(digest(d.tolist()),digest(d[::-1,::-1].tolist())))
    require(not seen.intersection(fingerprints),'apparent cross-panel duplicate')
    seen.update(fingerprints)
    info=dict(name=name,params=params,public=digest(queries),key=digest(key),
              signature_count=len(set(fingerprints)))
    j.event('panel',info,lambda:dict(queries=len(queries),candidates=sum(len(q['candidates']) for q in queries)))
    return queries,key

def controls(queries,key):
    results={}
    for name,m in policy.METHODS.items():
        data=policy.measure(queries,m,m.GRID[0])
        s=policy.describe(queries,key,data,0.)
        results[name]=s['metrics']
    return results

def invariance(queries):
    checks={}
    for name,m in policy.METHODS.items():
        for q in queries[:3]:
            orig=policy.measure([q],m,m.GRID[0])[q['id']]
            alt=[dict(id=f'opaque-{i}',edge=c['edge']) for i,c in enumerate(reversed(q['candidates']))]
            back={x['id']:c['id'] for x,c in zip(alt,reversed(q['candidates']))}
            changed=policy.measure([dict(q,candidates=alt)],m,m.GRID[0])[q['id']]
            require(isinstance(orig,list) and isinstance(changed,list),'matcher failed on invariant control')
            for a,b in zip(orig,changed):
                require(a['id']==back[b['id']] and abs(a['loss']-b['loss'])<1e-10 and
                    np.allclose(a['matrix'],b['matrix'],rtol=1e-8,atol=1e-10),'order or ID dependence')
        checks[name]=min(3,len(queries))
    return checks

def frozen_raw(spec,queries):
    if spec['family']!='fusion':
        return policy.measure(queries,policy.METHODS[spec['family']],spec['params'])
    left,right=spec['parents']
    return policy.fuse(frozen_raw(left,queries),frozen_raw(right,queries),spec['weight'])

def test_policy(spec,queries,key):
    raw=frozen_raw(spec,queries)
    return dict(raw=raw,report=policy.describe(queries,key,raw,spec['threshold']))

def learn(j,queries,key,budget):
    history,raw,specs={},{},{}
    def record(name,spec,reason,compute):
        def trial():
            data=compute()
            return dict(raw=data,fit=policy.fit(queries,key,data))
        out=j.event('development',dict(name=name,spec=spec,reason=reason),trial)
        fit=out['fit']
        history[name]=dict(family=spec['family'],metrics=fit['metrics'],threshold=fit['threshold'])
        specs[name]=dict(**spec,threshold=fit['threshold'])
        raw[name]=out['raw']
    for _ in range(budget):
        method,idx,reason=policy.choose(history)
        m=policy.METHODS[method]
        spec=dict(family=method,params=m.GRID[idx],hypothesis=m.HYPOTHESIS)
        record(f'{method}.{idx}',spec,reason,lambda:policy.measure(queries,m,m.GRID[idx]))
    a,b,extra=policy.parents(history,raw,key)
    for w in [.5,.75]:
        spec=dict(family='fusion',parents=[specs[a],specs[b]],weight=w,
             hypothesis='Agreement between complementary rankings improves accepted decisions without changing the primary pose.')
        record(f'fusion.{int(100*w)}',spec,f'{a} leader plus {b} adding {extra} uniquely recovered first ranks',
               lambda:policy.fuse(raw[a],raw[b],w))
    return history,specs

def experiment(j,cfg,before_test=False):
    j.event('plan',cfg,lambda:dict(plan_sha256=digest(cfg)))
    seen=set()
    def panel(s): return generate(j,s,cfg['panels'][s],seen)
    q,y=panel('clean')
    clean=j.event('positive_gate',{},lambda:controls(q,y))
    require(all(r['pose_correct']==r['correct']==r['matched'] and not r['failures'] for r in clean.values()),
            'planted exact fit control failed. Stop and inspect.')
    q,y=panel('dev')
    invariants=j.event('permutation',{},lambda:invariance(q))
    dev,specs=learn(j,q,y,cfg['grid_trials'])
    require(all(v['metrics']['failures']==0 for v in dev.values()),'invalid development trial')
    finalists=list(dict.fromkeys(policy.order(dev)[:2]+[BASE]))
    j.event('shortlist',dict(names=finalists),lambda:{n:specs[n] for n in finalists})
    q,y=panel('validation')
    val={}
    for name in finalists:
        result=j.event('validation',dict(name=name,spec=specs[name]),lambda:test_policy(specs[name],q,y))
        val[name]=result['report']
    require(all(v['metrics']['failures']==0 for v in val.values()),'invalid validation result')
    winner=policy.order(val)[0]
    locked={n:specs[n] for n in dict.fromkeys([winner,BASE])}
    frozen=j.event('freeze',dict(name=winner,policies=locked),lambda:dict(selection=digest(locked)))
    if before_test and not j.sealed and j.seq >= j.count:
        raise Paused
    # This event is durably committed BEFORE the first final-panel generation.
    j.event('evaluation_open',frozen,lambda:dict(panels=['mixed','shift'],tuning=False))
    tests={}
    for split in ['mixed','shift']:
        q,y=panel(split)
        scores={}
        for name,spec in locked.items():
            result=j.event('test_'+split,dict(name=name,spec=spec,lock=frozen['selection']),
                     lambda:test_policy(spec,q,y))
            scores[name]=result['report']
        # Explicit control for synthetic symmetric utility.
        abstain={row['id']:dict(decision='abstain',rank=[c['id'] for c in row['candidates']],matrix=None) for row in q}
        ref=metrics.evaluate(q,y,abstain)
        scores['always_abstain']={k:ref[k] for k in ('correct','false_join','utility','correct_absent')}
        tests[split]=scores
    return j.finish(dict(scope=cfg['purpose'],plan_hash=digest(cfg),seed=cfg['root_seed'],
                         clean=clean,permutation=invariants,dev=dev,validation=val,
                         winner=winner,frozen=locked,tests=tests))

def run(out,seed=DEFAULT_SEED,smoke=False,limit=None,replay=False,before_test=False,quiet=False):
    config=plan(seed,smoke)
    with Journal(out,limit,replay,quiet) as j:
        try:
            return experiment(j,config,before_test)
        except Paused:
            if not quiet:print(f'Paused after {j.seq} events. Resume using the same output path and configuration.')
            return None

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--out',type=Path,required=True,help='Dedicated directory. Existing events resume automatically.')
    arg.add_argument('--seed',type=int,default=DEFAULT_SEED)
    arg.add_argument('--smoke',action='store_true',help='Tiny disposable synthetic fixture, never evidence')
    group=arg.add_mutually_exclusive_group()
    group.add_argument('--until',type=int,help='Pause after this many committed events')
    group.add_argument('--before-test',action='store_true',help='Stop after freezing the selection')
    group.add_argument('--replay',action='store_true',help='Recompute all events of a completed run and compare')
    args=arg.parse_args()
    if args.until is not None and args.until<1:arg.error('--until must be positive')
    report=run(args.out,args.seed,args.smoke,args.until,args.replay,args.before_test)
    if report:
        s=report['summary']
        print('Replay verified' if args.replay else 'Complete',report['head'])
        print('Selected',s['winner'])
        for split,scores in s['tests'].items():
            for name,r in scores.items():
                if name=='always_abstain':continue
                m=r['metrics']
                print(split,name,'accepted correct',m['correct'],'/',m['matched'],'false joins on absent',
                      m['false_join'],'/',m['unmatched'],'utility',m['utility'])
if __name__=='__main__': main()
