"""Deterministic paired scoring of saved one-shot model responses and the OpenCV arm."""
import hashlib,json
from pathlib import Path
from itertools import combinations
HERE=Path(__file__).resolve().parent
def load(name):return json.loads((HERE/(name+'.json')).read_text())
def score(prefix,keys,predictions):
    ids=sorted(k for k in keys if k.startswith(prefix))
    paired={}; cases={}
    for key in ids:
        labels={n:seq[key] for n,seq in predictions.items()}
        cases[key]=dict(truth=keys[key]['target'],**labels)
    totals={}
    for m in predictions:
        a=dict(correct=0,positive_hit=0,rejected_positive=0,wrong_positive=0,correct_absent=0,
               false_accept=0,invalid=0)
        for k,r in cases.items():
            if r[m] not in list('ABCDN'):
                a['invalid']+=1;continue
            if r[m]==r['truth']:
                a['correct']+=1;a['correct_absent' if r['truth']=='N' else 'positive_hit']+=1
            elif r['truth']=='N':a['false_accept']+=1
            else:a['rejected_positive' if r[m]=='N' else 'wrong_positive']+=1
        totals[m]=a
    for x,y in combinations(predictions,2):
        diff=[int(r[x]==r['truth'])-int(r[y]==r['truth']) for r in cases.values()]
        paired[x+' vs '+y]=dict(wins=diff.count(1),ties=diff.count(0),losses=diff.count(-1))
    return dict(n=len(ids),totals=totals,paired=paired,cases=cases)
def report():
    for name,h in load('lock')['sha256'].items():
        if name.endswith('.png'):continue
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=h:raise ValueError('changed '+name)
    keys=load('keys')
    pred={'opencv':{k:r['pick'] for k,r in load('opencv').items()}}
    for m,raw in load('answers').items():
        pred[m]={}
        for p,n in [('P',10),('E',24)]:
            s=raw.get(p,'')
            for i in range(n):pred[m][p+str(i+1).zfill(2)]=s[i] if len(s)==n else '?'
    return {p:score(p,keys,pred) for p in ['P','E']}
if __name__=='__main__':print(json.dumps(report(),sort_keys=True,indent=2))
