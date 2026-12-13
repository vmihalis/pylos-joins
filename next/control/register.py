"""Provenance overlap diagnostic for museum controls only. Outputs JSON to stdout."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
from concurrent.futures import ThreadPoolExecutor
import argparse, csv, hashlib, itertools, json, pathlib, urllib.request
import cv2 as cv, numpy as np
HERE=pathlib.Path(__file__).resolve().parent
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
def load(folder,fetch=False):
    with (HERE/'sources.csv').open() as f: src=list(csv.DictReader(f))
    imgs={}
    for row in src:
        path=folder/row['file']
        if fetch and not path.exists():
            with urllib.request.urlopen(urllib.request.Request(row['original'],headers={'User-Agent':'PylosResearch/1.0 (private research)'}),timeout=60) as reply:
                b=reply.read()
        else:
            b=path.read_bytes()
        if hashlib.sha256(b).hexdigest()!=row['sha256']: raise ValueError('Recheck source '+path.name)
        g=cv.imdecode(np.frombuffer(b,np.uint8),cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
        if g is None or g.shape!=(int(row['height']),int(row['width'])):raise ValueError(path.name)
        if not path.exists():path.write_bytes(b)
        imgs[path.stem]=g
    return imgs

def extract(img,edge):
    scale=edge/max(img.shape)
    g=cv.resize(img,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    mask=np.zeros_like(g)
    h,w=g.shape
    mask[h//10:h-h//10,w//10:w-w//10]=255
    kp,d=cv.SIFT_create(nfeatures=3500).detectAndCompute(g,mask)
    return np.float32([k.pt for k in kp]),d,h*w
def good(d1,d2):
    m=cv.BFMatcher(cv.NORM_L2).knnMatch(d1,d2,k=2)
    return {(a.queryIdx,a.trainIdx) for a,b in m if a.distance<.75*b.distance}
def pair(a,b):
    x,dx,area=a
    y,dy,_=b
    pairs=sorted(good(dx,dy) & {(j,i) for i,j in good(dy,dx)})
    result=dict(mutual=len(pairs),fit=None,check=None,fit_inliers=None,check_inliers=None,check_median_px=None,fit_hull_fraction=None)
    # Too few tentative correspondences to reserve a check set. This is inconclusive.
    if len(pairs)<12:return result
    order=np.random.default_rng(13).permutation(len(pairs))
    i,j=np.asarray(pairs)[order].T
    X,Y=x[i],y[j]
    n=len(i)*2//3
    cv.setRNGSeed(13)
    H,mask=cv.findHomography(X[:n],Y[:n],cv.RANSAC,3.0)
    if H is None:return result
    error=np.linalg.norm(cv.perspectiveTransform(X[n:,None],H)[:,0]-Y[n:],axis=1)
    inliers=X[:n][mask.ravel()>0]
    return dict(mutual=len(i),fit=n,check=len(error),fit_inliers=len(inliers),
            check_inliers=int(sum(error<=3.0)),check_median_px=round(float(np.median(error)),4),
            fit_hull_fraction=round(cv.contourArea(cv.convexHull(inliers))/area,4))
def batch(shots,edge,workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        desc=dict(zip(shots,pool.map(lambda im:extract(im,edge),shots.values())))
        def compare(ab):
            a,b=ab
            return dict(edge=edge,source=a,target=b,**pair(desc[a],desc[b]))
        return list(pool.map(compare,itertools.combinations(desc,2)))
def run(folder,fetch=False,workers=3,quick=False):
    shots=load(folder,fetch)
    rows=[]
    for edge in ([640] if quick else [320,640,1200,2000]):
        rows.extend(batch(shots,edge,workers))
    return dict(opencv=cv.__version__,numpy=np.__version__,threads=cv.getNumThreads(),seed=13,rows=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=pathlib.Path)
    p.add_argument('--fetch',action='store_true',help='Fetch missing Commons originals only')
    p.add_argument('--workers',type=int,choices=[1,2,3],default=3)
    p.add_argument('--quick',action='store_true',help='Only run the 640-pixel duplicate check')
    args=p.parse_args()
    print(json.dumps(run(args.folder,args.fetch,args.workers,args.quick),indent=2))
