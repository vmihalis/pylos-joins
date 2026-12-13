"""Exploratory permutation stress test. Re-use every case with a new anonymous position.
Fresh agents plus presentation change are confounded. This is no new test population.
"""
import random,sys,json
from pathlib import Path
import bench as b
def run(pdfs,photos,out):
    out.mkdir(parents=True,exist_ok=False)
    rng=random.Random(66343)
    keys=json.loads((b.D/'keys.json').read_text())
    rows={};cv={};advice=[]
    for label,cases,num in [('P',list(b.photo_cases(pdfs,photos)),2),('E',list(b.edge_cases()),4)]:
        rng.shuffle(cases);panels=[]
        for i,(old,ims,target,_) in enumerate(cases,1):
            assert keys[old]['pixels']==[b.sha(x.tobytes()) for x in ims] and keys[old]['target']==target
            name=f'{label}{i:02}'
            order=''.join(rng.sample('ABCD',4))
            tiles=[ims[0]]+[ims['QABCD'.index(c)] for c in order]
            rows[name]=dict(old=old,order=order)
            panels.append((name,tiles))
            res=cv[name]=(b.photo_cv if label=='P' else b.edge_cv)(tiles)
            advice.append(' '.join([name,res['pick']]+[str(q[0] if label=='P' else q) for q in res['stats']]))
        b.grid(panels,num,label.lower(),out)
    b.save(out/'permutation.json',rows)
    b.save(out/'opencv.json',cv)
    (out/'advice.txt').write_text('\n'.join(sorted(advice))+'\n')
    b.save(out/'lock.json',dict(seed=66343,scope='exploratory same trials under reordered rows and columns, fresh model calls, unchanged cutoffs',sha256={p.name:b.sha(p.read_bytes()) for p in [*out.iterdir(),Path(__file__),b.D/'bench.py',b.D/'lock.json'] if p.name!='lock.json'},pilot_lock=b.sha((b.D/'lock.json').read_bytes())))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
