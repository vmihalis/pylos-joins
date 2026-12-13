"""Cross-match known and unknown Pylos photos against printed illustrations.
Outputs proposal coordinates by catalogue page, without pixels or descriptors.
Uses PyMuPDF on one thread only. OpenCV calculations use a bounded pool.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
import hashlib,csv,json,re,argparse
import cv2 as cv,numpy as np,fitz
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
HERE=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def photos(folder):
    with (HERE.parents[1]/'next/control/sources.csv').open() as f:
        for r in csv.DictReader(f):
            yield r['file'][:-4],(folder/r['file']).read_bytes(),r['sha256']
    for line in (HERE/'community.md').read_text().splitlines():
        if not line.startswith('| [Todd '):continue
        url=re.search(r'https://live.staticflickr.com/[^)]+',line)[0]
        h=re.search('[a-f0-9]{64}',line)[0]
        req=Request(url,headers={'User-Agent':'PylosResearch/1.0 (private research)'})
        with urlopen(req,timeout=60) as response:b=response.read()
        yield url.split('/')[-1].split('_')[0],b,h

def features(data,h,large):
    if sha(data)!=h:raise ValueError('different photo or plate')
    x=cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_GRAYSCALE|cv.IMREAD_IGNORE_ORIENTATION)
    s=min(1,(1200 if large else 1050)/max(x.shape))
    if s<1:x=cv.resize(x,None,fx=s,fy=s,interpolation=cv.INTER_AREA)
    k,d=cv.SIFT_create(nfeatures=2200 if large else 850,contrastThreshold=.024).detectAndCompute(x,None)
    if d is None or len(k)<4:return None
    return np.float32([p.pt for p in k]),np.sqrt(d/np.maximum(d.sum(1)[:,None],1)),float(x.size)

def compare(a,b):
    if a is None or b is None:return 0,0,0,0
    x,u,area=a;y,v,other=b
    m=cv.BFMatcher()
    def good(d,e):
        return {(p.queryIdx,p.trainIdx) for p,q in m.knnMatch(d,e,k=2) if p.distance<.79*q.distance}
    candidates=good(u,v)
    if len(candidates)<6:return 0,0,0,0
    both=sorted(candidates & {(i,j) for j,i in good(v,u)})
    if len(both)<6:return 0,len(both),0,0
    i,j=np.array(both).T
    cv.setRNGSeed(1939)
    H,mask=cv.findHomography(x[i],y[j],cv.RANSAC,3.)
    if H is None:return 0,len(both),0,0
    inlier=mask.ravel()>0
    def fraction(z,d):return round(cv.contourArea(cv.convexHull(z[inlier]))/d,5)
    return int(inlier.sum()),len(both),fraction(x[i],area),fraction(y[j],other)

def match(docs,folder):
    qs={key:features(b,h,True) for key,b,h in photos(folder)}
    if len(qs)!=9:raise ValueError('missing queries')
    with (HERE/'plates.csv').open() as f: index=list(csv.DictReader(f))
    out={q:[] for q in qs}
    def one(item):
        r,b=item
        g=features(b,r['sha256'],False)
        return r,{name:compare(g,q) for name,q in qs.items()}
    with ThreadPoolExecutor(4) as ex:
        for i in [1,2]:
            with fitz.open(docs/f'vol{i}.pdf') as v:
                items=[r for r in index if int(r['volume'])==i]
                for k in range(0,len(items),32):
                    rows=[(r,v.extract_image(int(r['xref']))['image']) for r in items[k:k+32]]
                    for r,score in ex.map(one,rows):
                        for name,(n,m,a,b) in score.items():
                            out[name].append(dict(volume=i,pdf_page=int(r['pdf_page']),xref=int(r['xref']),
                            inliers=n,mutual=m,plate_share=a,query_share=b,flag=bool(n>=12 and a>=.05 and b>=.02)))
    result={}
    for q,scores in out.items():
        s=sorted(scores,key=lambda r:(-r['inliers'],-r['plate_share']))
        result[q]=dict(screened=len(s),flagged=sum(r['flag'] for r in s),leaders=[r for i,r in enumerate(s) if i<5 or r['flag']])
    return dict(scope='Exploratory same-face identification. Thresholds for review only. No contact or view independence follows.',opencv=cv.__version__,results=result)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pdfs',type=Path);p.add_argument('commons',type=Path)
    args=p.parse_args()
    print(json.dumps(match(args.pdfs,args.commons),indent=2,sort_keys=True))
