"""Independent equivalence checks for the shortlist on public-edition raster features, with timing excluded from saved metrics."""
import csv, json,sys,time
from pathlib import Path
import numpy as np
import fast_match as s
from stream import feature,compare,sha,cv,HERE
import fitz

def examples(pdfs):
    rows=list(csv.DictReader((HERE.parent/'research/scans/plates.csv').open()))
    docs={str(i):fitz.open(pdfs/f'vol{i}.pdf') for i in (1,2)}
    imgs=[]
    for i in [0,5,6,11,207,506,525,692,753,850,951,1047,1155]:
        r=rows[i]
        b=docs[r['volume']].extract_image(int(r['xref']))['image']
        assert sha(b)==r['sha256']
        imgs.append(feature(b,1050,650))
    return [a for a in imgs if a is not None]

def test_cases():
    rng=np.random.default_rng(1357)
    def unit(x):return np.ascontiguousarray(x/np.linalg.norm(x,axis=1)[:,None],np.float32)
    for n,m in [(6,7),(9,31),(31,35),(32,50),(33,109),(111,68),(304,300),(650,850)]:
        u=unit(rng.random((n,128)));v=unit(rng.random((m,128)))
        # Unique, repeated and near-equality target descriptors.
        k=min(n,m)//2
        v[:k]=u[:k]
        if m>=10:v[2]=u[0]
        xy=rng.random((n,2),np.float32)*1000;ab=rng.random((m,2),np.float32)*1000
        ab[:k]=xy[:k]
        yield (xy,u,1e6),(ab,v,1e6)
    u=np.eye(128,dtype='float32')[:32]
    v=np.zeros((64,128),dtype='float32')
    for i,r in enumerate(np.linspace(.7899,.7901,32)):
        for j,d in enumerate((.6*r,.6)):
            v[i*2+j,i]=1-d*d/2
            v[i*2+j,i*2+j+32]=np.sqrt(1-v[i*2+j,i]**2)
    yield (rng.random((32,2),np.float32),u,1.),(rng.random((64,2),np.float32),v,1.)
def check(pdfs=None):
    s.build();pairs=list(test_cases())
    if pdfs is not None:
        imgs=examples(pdfs)
        pairs.extend((a,b) for a in imgs for b in imgs)
    total=retained=accepted=compared=0
    for a,b in pairs:
        u=a[1];v=b[1]
        ref=compare(a,b)
        assert ref==s.compare(a,b)
        compared+=1
        if not(s.suitable(u) and s.suitable(v)):continue
        ids=set(s.possible(s.pack(u),len(u),v))
        actual={p.queryIdx for p,q in cv.BFMatcher().knnMatch(u,v,k=2) if p.distance<.79*q.distance}
        assert actual<=ids
        total+=len(u);retained+=len(ids);accepted+=len(actual)
    return dict(pairs=compared,all_equal=True,query_descriptors=total,shortlisted=retained,accepted=accepted)
if __name__=='__main__':print(json.dumps(check(Path(sys.argv[1])),indent=2))
