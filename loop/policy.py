"""Deterministic development policy. No test data or filesystem access."""
from . import baseline,curvature,robust,metrics
import math
from copy import deepcopy
from .journal import require

METHODS={m.NAME:m for m in (baseline,curvature,robust)}
THRESHOLDS=[i/20 for i in range(21)]

def quality(m):
    return (m['utility'],m['correct'],m['pose_correct'],-m['false_join'],-m['failures'])

def order(scores):
    return sorted(sorted(scores),key=lambda n: quality(scores[n]['metrics']),reverse=True)

def choose(history):
    """Explore a family once, then trade measured utility against trial count."""
    options=[]
    for name,m in METHODS.items():
        old=[s for s in history.values() if s['family']==name]
        if len(old)>=len(m.GRID):continue
        idx=len(old)
        if idx==0:
            return name,idx,'Initial family test'
        index=max(s['metrics']['utility'] for s in old)+.25/math.sqrt(idx)
        options.append((index,name,idx))
    index,name,i=max(options)
    return name,i,f'Highest remaining exploration index {index:.6f} after {len(history)} trials'

def checked(items,candidates):
    ids={c['id'] for c in candidates}
    require(isinstance(items,list) and len(items)==len(candidates)>=2 and
            {x['id'] for x in items}==ids and len(ids)==len(items),'bad candidate permutation')
    for item in items:
        v=item['loss']
        require(metrics._finite(v) and v>=0 and metrics._rigid(item['matrix']),'invalid loss or pose')
    return sorted(items,key=lambda x:(x['loss'],x['id']))

def measure(queries,method,params):
    raw={}
    for q in queries:
        try:
            values=method.match(deepcopy(q['edge']),deepcopy(q['candidates']),deepcopy(params))
            raw[q['id']]=checked(values,q['candidates'])
        except Exception as exc:
            raw[q['id']]={'error':type(exc).__name__,'reason':str(exc)[:250]}
    return raw

def fuse(a,b,w):
    """Interpolate log losses on each candidate, preserving the leader's pose."""
    out={}
    for q,rows in a.items():
        if not isinstance(rows,list) or not isinstance(b[q],list):
            out[q]={'error':'parent failed'}
            continue
        other={r['id']:r['loss'] for r in b[q]}
        values=[]
        for r in rows:
            x,y=r['loss'],other[r['id']]
            loss=math.exp(w*math.log(max(x,1e-15))+(1-w)*math.log(max(y,1e-15)))
            values.append(dict(r,loss=loss))
        out[q]=checked(values,rows)
    return out

def decisions(raw,threshold):
    preds={}
    for q,rows in raw.items():
        if not isinstance(rows,list):
            preds[q]={'decision':'invalid'}
            continue
        b,s=rows[0]['loss'],rows[1]['loss']
        tied=s<=1e-12 or math.isclose(b,s,abs_tol=1e-12,rel_tol=1e-10)
        accept=not tied and 1-b/s>=threshold
        preds[q]=dict(rank=[r['id'] for r in rows],decision='accept' if accept else 'abstain',
                      matrix=rows[0]['matrix'] if accept else None)
    return preds

def fit(queries,truth,raw):
    # Compute the exact counts for every cutoff using one strict scoring pass per cutoff.
    path=[]
    for t in THRESHOLDS:
        m=metrics.evaluate(queries,truth,decisions(raw,t))
        path.append(dict(threshold=t,metrics=m))
    best=max(path,key=lambda rec:(quality(rec['metrics']),rec['threshold']))
    return dict(**best,curve=path)

def parents(history,raw,truth):
    lead=order(history)[0]
    def recovered(n):
        return {q for q,y in truth.items() if y['partner'] and isinstance(raw[n][q],list)
                and raw[n][q][0]['id']==y['partner']}
    already=recovered(lead)
    alternatives=[n for n in order(history) if history[n]['family']!=history[lead]['family']]
    alt=max(alternatives,key=lambda n:len(recovered(n)-already))
    return lead,alt,len(recovered(alt)-already)

def describe(queries,truth,raw,threshold):
    predictions=decisions(raw,threshold)
    m=metrics.evaluate(queries,truth,predictions)
    by_level={}
    for sev in sorted({y['severity'] for y in truth.values()}):
        subset=[q for q in queries if truth[q['id']]['severity']==sev]
        by_level[sev]=metrics.evaluate(subset,*[{q['id']:values[q['id']] for q in subset}
                                               for values in [truth,predictions]])
    forced=sum(isinstance(raw[q],list) and raw[q][0]['id']==y['partner'] for q,y in truth.items())
    return dict(threshold=threshold,metrics=m,forced_top1=forced,severity=by_level)
