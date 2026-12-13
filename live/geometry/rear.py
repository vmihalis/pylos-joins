"""Score precommitted front placements on the reverse. No search or pose update."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import front as f

DIGEST = 'cdf5a68d7af3b57b92d585278a841a74cfac1074e2650b4c3414266b638b0d90'


def verify():
    if hashlib.sha256(f.LOCK.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Front lock changed')
    lock=json.loads(f.LOCK.read_text())
    if hashlib.sha256(Path(f.__file__).read_bytes()).hexdigest()!=lock['algorithm_sha256']:
        raise ValueError('Front algorithm changed')
    return lock


def orient(a, mode='primary'):
    if mode=='identity':
        return a
    return np.rot90(np.fliplr(a), -1 if mode=='primary' else -3)


def assess(ims):
    lock=verify()
    poses=lock['shortlist']
    best=poses[0]
    rows={}
    for threshold in [210,170,240]:
        main,small,bigback,tinyback=[f.silhouette(ims[i],threshold) for i in (26,28,34,36)]
        front=(main,small)
        rear=(orient(bigback),orient(tinyback))
        def measure(p,px=f.PX):
            return dict(front=f.evaluate(front,p,px),rear=f.evaluate(rear,p,px))
        scores=[dict(x=p['x'],**measure(p)) for p in poses]
        rows[threshold]=dict(
          shortlist=scores,
          rear_rank=1+sum(r['rear']['loss'] < scores[0]['rear']['loss'] for r in scores),
          short_support=[r['x'] for r in scores if r['rear']['width']<20.],
          shifts=[dict(x=p['x'],**measure(p)) for p in lock['shifts']],
          alternative_orientation={mode:f.evaluate((rear[0],orient(tinyback,mode)),best)
                                   for mode in ['identity','mirror270']},
          alternative_scale={str(k):measure(best,(f.PX[0],f.PX[1]/k)) for k in [.95,1.05]},
          rear_width=f.evaluate(rear,best,(rear[0].shape[1]/110.,rear[1].shape[1]/28.)),
          lifted_2mm=measure({**best,'y':best['y']-2.}))
    return {'front_lock_sha256':DIGEST,'thresholds':rows}


if __name__=='__main__':
    verify()
    result=assess(f.fetch(sys.argv[1]))
    (f.HERE/'metrics.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    for t,row in result['thresholds'].items():
        print(t,row['rear_rank'],row['short_support'])
        print('main',row['shortlist'][0])
        print('others',[(x['x'], round(x['rear']['loss'],4)) for x in row['shortlist'][1:]])
        print('orientations',[(k,round(v['loss'],3)) for k,v in row['alternative_orientation'].items()])
        print('scales',[(k,round(v['rear']['loss'],3)) for k,v in row['alternative_scale'].items()],row['rear_width']['loss'])
        if t==210:
            print('lift',row['lifted_2mm'])
            print('shifts',[(x['x'],round(x['front']['loss'],3),round(x['rear']['loss'],3)) for x in row['shifts']])
