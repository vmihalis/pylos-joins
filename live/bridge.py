"""Development experiment: locate close-up photographs anywhere in the six displays.
Matching does not use coordinates, plate labels or manual regions. Three regions
from control-recall.json are scored after the search. No historical contact test.
"""
from pathlib import Path
import sys,hashlib,json,csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2 as cv
import resume_display as r
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'next/control'))
import register
SCALES=(320,520)
def read(name,rows,root):
    meta=rows[name];raw=(root/meta['inbox']/name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['sha256']:raise ValueError(name)
    return cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)
def detect(im):
    k,d=cv.SIFT_create(nfeatures=18000).detectAndCompute(im,None)
    return np.float32([p.pt for p in k]),d
def compare(ref,wide):
    x,u,ar=ref;y,v=wide
    pairs=sorted(register.good(u,v) & {(j,i) for i,j in register.good(v,u)})
    out={'mutual':len(pairs),'candidate':False}
    if len(pairs)<12:return out
    i,j=np.array(pairs)[np.random.default_rng(13).permutation(len(pairs))].T
    a=x[i];b=y[j];n=2*len(a)//3
    cv.setRNGSeed(13)
    h,m=cv.findHomography(a[:n],b[:n],cv.RANSAC,3.)
    if h is None:return out
    inl=m.ravel().astype(bool)
    err=np.linalg.norm(cv.perspectiveTransform(a[n:,None],h)[:,0]-b[n:],axis=1)
    hit=int(sum(err<=3.))
    hull=cv.contourArea(cv.convexHull(a[:n][inl]))/ar
    center=np.median(b[:n][inl],axis=0)
    out.update(fit=n,fit_ok=int(inl.sum()),check=len(err),check_ok=hit,
        check_median=round(float(np.median(err)),3),reference_hull=round(hull,4),
        display_center=np.round(center,2).tolist(),
        candidate=bool(inl.sum()>=8 and hit>=4 and hit>=.75*len(err) and hull>=.02))
    return out
def score(results,cases):
    report=[]
    for row in cases:
        x,y,z,w=row['box']
        proposals=[p for p in results if p['group']==row['source'] and p['ref']==row['intermediate'] and p['candidate']]
        correct=[p['edge'] for p in proposals if x<=p['display_center'][0]<z and y<=p['display_center'][1]<w]
        report.append(dict(group=row['source'],ref=row['intermediate'],inside_at=correct,hit=bool(correct)))
    return report
def run(root,photodir):
    entries={s['file']:s for p in ('photos.csv','revision-source.csv') for s in csv.DictReader((HERE/p).open())}
    refs=register.load(photodir)
    for key,file in [('Todd28382730071','Todd28382730071.jpg'),('Mollerus','Mollerus3404411248_b.jpg')]:
        refs[key]=read(file,entries,root)
    bank={(name,k):register.extract(v,k) for name,v in refs.items() for k in SCALES}
    results=[]
    with ThreadPoolExecutor(3) as pool:
        for name in r.NAMES:
            wide=detect(read(name,entries,root))
            def test(pair):return dict(group=name,ref=pair[0],edge=pair[1],**compare(bank[pair],wide))
            results.extend(pool.map(test,bank))
    cases=json.loads((HERE/'control-recall.json').read_text())
    return dict(opencv=cv.__version__,controls=score(results,cases),results=results)
if __name__=='__main__':print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
