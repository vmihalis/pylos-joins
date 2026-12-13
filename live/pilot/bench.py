"""Generate a private, anonymous benchmark from the pinned sources, then run OpenCV."""
from pathlib import Path
import sys,argparse,hashlib,json,csv,random
import numpy as np,cv2 as cv,fitz
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
from loop import synthetic
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
SEED=612139
CHOICES='ABCD'
def sha(data):return hashlib.sha256(data).hexdigest()
def save(p,d):
    with p.open('x') as f:print(json.dumps(d,sort_keys=True,indent=2,allow_nan=False),file=f)
def decode(b,h):
    if sha(b)!=h:raise ValueError('wrong input')
    return cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)
def photo_tile(g):
    s=440/max(g.shape)
    a=cv.resize(g,None,fx=s,fy=s,interpolation=cv.INTER_AREA if s<=1 else cv.INTER_LINEAR)
    h,w=a.shape;img=np.full((448,448),255,np.uint8)
    y=(448-h)//2;x=(448-w)//2;img[y:y+h,x:x+w]=a
    return img
def photo_cases(pdfs,photos):
    with (ROOT/'next/control/sources.csv').open() as f:
        references={r['file'][:-4]:r for r in csv.DictReader(f)}
    with (ROOT/'research/scans/plates.csv').open() as f:
        pages={(int(r['volume']),int(r['xref'])):r['sha256'] for r in csv.DictReader(f)}
    docs=[None]+[fitz.open(pdfs/f'vol{i}.pdf') for i in [1,2]]
    def fetch(pair):
        i,k=pair
        return photo_tile(decode(docs[i].extract_image(k)['image'],pages[pair]))
    pos={'T1':(1,809),'T2':(1,809),'An657':(2,146),'Es727':(2,416),'Un718':(2,366)}
    # Similar-shaped competitors are different documents. Two images of Tn 316
    # show the same side, confirmed in the earlier exploratory screen.
    portrait=[(1,k) for k in (4,26,128,148,154,160,168,236,1129,1227,1461)]+[(2,k) for k in (152,158,166,372,378,492)]
    long=[(2,k) for k in (334,342,382,386,400,412,418,422,424,484,1604)]
    rng=random.Random(SEED)
    trials=[]
    for name,true in pos.items():
        q=photo_tile(decode((photos/(name+'.jpg')).read_bytes(),references[name]['sha256']))
        negatives=rng.sample(long if name=='Es727' else portrait,7)
        for present in [True,False]:
            candidates=([true]+negatives[:3]) if present else negatives[3:7]
            rng.shuffle(candidates)
            trials.append(([q]+[fetch(k) for k in candidates],CHOICES[candidates.index(true)] if present else 'N',
                          dict(query=name,catalogue=candidates)))
    rng.shuffle(trials)
    for doc in docs[1:]:doc.close()
    for i,r in enumerate(trials,1):yield ('P%02d'%i,*r)
def profile(points,reverse):
    xy=np.array(points)
    if reverse:xy=xy[::-1]
    t=xy[-1]-xy[0];n=np.linalg.norm(t)
    r=(xy-xy[0])@np.array([[t[0],-t[1]],[t[1],t[0]]])/n**2
    r=np.round(r*308+[16,86]).astype(np.int32)
    out=np.full((172,340),255,np.uint8)
    cv.polylines(out,[r],False,0,2,cv.LINE_AA)
    return out
def edge_cases():
    items=[]
    for j,reg in enumerate(['mixed','shift']):
        queries,key=synthetic.make_panel(SEED+10+j,12,4,reg)
        for q in queries:
            gold=key[q['id']];ids=[v['id'] for v in q['candidates']]
            y=CHOICES[ids.index(gold['partner'])] if gold['partner'] else 'N'
            imgs=[profile(q['edge'],False)]+[profile(v['edge'],True) for v in q['candidates']]
            items.append((imgs,y,dict(regime=reg,wear=gold['severity'],query=q['id'])))
    random.Random(SEED+23).shuffle(items)
    for i,r in enumerate(items,1):yield ('E%02d'%i,*r)
def grid(items,per,suffix,folder):
    h,w=items[0][1][0].shape
    for start in range(0,len(items),per):
        rows=items[start:start+per]
        out=np.full((len(rows)*(h+32),5*(w+4)),225,np.uint8)
        for row,(name,tiles,*_) in enumerate(rows):
            for i,(letter,img) in enumerate(zip('QABCD',tiles)):
                y=row*(h+32);x=i*(w+4)
                cv.putText(out,name+'   '+letter if i==0 else letter,(x+12,y+23),cv.FONT_HERSHEY_SIMPLEX,.68,12,2,cv.LINE_AA)
                out[y+28:y+28+h,x:x+w]=img
        path=folder/(suffix+str(1+start//per)+'.png')
        assert not path.exists() and cv.imwrite(str(path),out)
def feature(img):
    pts,d=cv.SIFT_create(nfeatures=1400,contrastThreshold=.024).detectAndCompute(img,None)
    if d is None:return None
    return np.float32([p.pt for p in pts]),np.sqrt(d/np.maximum(d.sum(1)[:,None],1))
def register(a,b,area):
    if a is None or b is None:return [0,0.,0.]
    def rat(d,e):
        if len(d)<2 or len(e)<2:return set()
        return {(p.queryIdx,p.trainIdx) for p,q in cv.BFMatcher().knnMatch(d,e,k=2) if p.distance<.79*q.distance}
    x,u=a;y,v=b
    z=sorted(rat(u,v)&{(j,i) for i,j in rat(v,u)})
    if len(z)<4:return [0,0.,0.]
    i,j=np.array(z).T
    cv.setRNGSeed(SEED)
    mat,m=cv.findHomography(x[i],y[j],cv.RANSAC,3.)
    if mat is None:return [0,0.,0.]
    def share(c):return round(cv.contourArea(cv.convexHull(c[m.ravel().astype(bool)]))/area,6)
    return [int(m.sum()),share(x[i]),share(y[j])]
def photo_cv(imgs):
    a,*rest=[feature(im) for im in imgs]
    scores=[register(a,b,imgs[0].size) for b in rest]
    order=sorted(range(4),key=lambda k:-scores[k][0]);idx=order[0]
    count,q,p=scores[idx]
    return dict(stats=scores,pick=CHOICES[idx] if count>=max(8,scores[order[1]][0]+2) and q>=.02 and p>=.05 else 'N')
def dist(a,b):
    # Bidirectional mean nearest-ink distance. Same raster as both vision arms.
    def surface(im):
        yy,xx=np.nonzero(im<128)
        d=cv.distanceTransform(np.pad((im>=128).astype('uint8'),32,constant_values=1),cv.DIST_L2,5)
        return yy+32,xx+32,d
    ya,xa,da=surface(a);yb,xb,db=surface(b)
    def score(i,j):return .5*(float(db[ya+i,xa+j].mean())+float(da[yb-i,xb-j].mean()))
    best=min((score(i,j),i,j) for i in range(-15,16,3) for j in range(-21,22,3))
    return round(min(score(i,j) for i in range(best[1]-2,best[1]+3) for j in range(best[2]-2,best[2]+3)),5)
def edge_cv(imgs):
    ds=[dist(imgs[0],im) for im in imgs[1:]]
    a,b=sorted(ds)[:2]
    return dict(stats=ds,pick=CHOICES[ds.index(a)] if b>0 and a<=3. and (1-a/b)>=.22 else 'N')
def run(pdfs,photos,out):
    out.mkdir(exist_ok=False,parents=True)
    p=list(photo_cases(pdfs,photos));e=list(edge_cases())
    grid(p,2,'p',out);grid(e,4,'e',out)
    records={k:dict(target=y,context=ctx,pixels=[sha(x.tobytes()) for x in ims]) for k,ims,y,ctx in p+e}
    save(out/'keys.json',records)
    cv_preds={k:(photo_cv(ims) if k.startswith('P') else edge_cv(ims)) for k,ims,*_ in p+e}
    save(out/'opencv.json',cv_preds)
    save(out/'lock.json',dict(sha256={f.name:sha(f.read_bytes()) for f in sorted([*out.glob('*.png'),out/'keys.json',out/'opencv.json',D/'bench.py',D/'PLAN.md'])},
        seed=SEED,opencv=cv.__version__,numpy=np.__version__,fitz=fitz.VersionBind,code_scope='model inputs, reference inputs, target key and software frozen before agent inference'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['pdfs','photos','out']:p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
