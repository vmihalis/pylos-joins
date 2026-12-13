"""Listwise choice model. Each query includes an implicit null with logit zero."""
import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from loop.journal import require

BASES=('curvature','multiscale','voting')

def features(rows):
    # Align by opaque identifier, never by a reference answer or a slot number.
    ids=sorted(r['id'] for r in rows['multiscale'])
    cols=[]
    for name in BASES:
        index={r['id']:r['loss'] for r in rows[name]}
        require(sorted(index)==ids and len(ids)>1,'incompatible candidate pools')
        logloss=np.log(np.maximum([index[i] for i in ids],1.e-12))
        ordered=np.sort(logloss)
        # Distances relative to the next best, background, and absolute fit.
        second=np.where(logloss==ordered[0],ordered[1],ordered[0])
        cols.extend([-logloss,second-logloss,np.median(logloss)-logloss,
                     np.maximum(second-logloss,0.)])
    return ids,np.stack(cols,axis=1)

def matrix(raw,qid):
    return features({name:raw[name][qid] for name in BASES})

def fit(raw,truth):
    data=[]; labels=[]
    for q in sorted(truth):
        ids,x=matrix(raw,q)
        mate=truth[q]['partner']
        data.append(x)
        labels.append(ids.index(mate) if mate is not None else len(ids))
    x=np.array(data)
    mu=x.mean(axis=(0,1)); scale=np.maximum(x.std(axis=(0,1)),0.001)
    x=(x-mu)/scale
    x=np.concatenate((np.ones((*x.shape[:2],1)),x),axis=-1)
    x=np.pad(x,((0,0),(0,1),(0,0)))   # appended null has no fitted intercept
    chosen=np.arange(len(x)),labels
    def objective(w):
        z=x@w
        norm=logsumexp(z,axis=1)
        grad=np.exp(z-norm[:,None])
        grad[chosen]-=1
        return float((norm-z[chosen]).sum()+.5*w@w),np.einsum('ij,ijk->k',grad,x)+w
    r=minimize(objective,np.zeros(x.shape[-1]),method='L-BFGS-B',jac=True,options={'maxiter':1000})
    require(r.success and np.all(np.isfinite(r.x)),'training failed')
    return dict(mean=mu.tolist(),sd=scale.tolist(),coef=r.x.tolist(),n=len(data),loss=float(r.fun))

def predict(raw,model):
    result={}
    for q in sorted(raw['multiscale']):
        ids,x=matrix(raw,q)
        w=np.array(model['coef'])
        z=(x-model['mean'])/model['sd']@w[1:]+w[0]
        order=np.argsort(-z,kind='stable')
        # policy.decisions uses 1 - first_loss / second_loss. Encode the
        # trained top probability as its margin, preserving a tied top pair.
        p=float(np.exp(z[order[0]]-logsumexp(np.r_[z,0.])))
        if math.isclose(z[order[0]],z[order[1]],abs_tol=1e-10): p=0.
        by_id={r['id']:r['matrix'] for r in raw['multiscale'][q]}
        result[q]=[dict(id=ids[j],loss=1.-p if i==0 else float(i),matrix=by_id[ids[j]]) for i,j in enumerate(order)]
    return result
