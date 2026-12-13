"""Test whether public two-sided Pylos plates can orient each body. No mesh inference."""
import argparse,csv,hashlib,json
from pathlib import Path
import cv2 as cv
import fitz,numpy as np
from scipy.ndimage import binary_fill_holes,label
cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
HERE=Path(__file__).resolve().parent
def fetch(pdf):
    with (HERE/'plates.csv').open() as f:
        index={int(r['xref']):r for r in csv.DictReader(f) if r['volume']=='1'}
    out={}
    with fitz.open(pdf) as doc:
        for ref in [26,28,34,36]:
            row=index[ref]
            raw=doc.extract_image(ref)['image']
            if hashlib.sha256(raw).hexdigest()!=row['sha256']: raise ValueError('Image drift')
            out[ref]=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_GRAYSCALE)
    return out

def silhouette(im,threshold):
    z,_=label(binary_fill_holes(im<threshold))
    k=np.argmax(np.bincount(z.ravel())[1:])+1
    return (z==k).astype('uint8')

def overlap(a,b):
    scores=[]
    for reflect in [False, True]:
        for k in range(4):
            mask=np.rot90(np.fliplr(b) if reflect else b,-k)
            m=cv.resize(mask,(a.shape[1],a.shape[0]),interpolation=cv.INTER_NEAREST)
            scores.append(dict(mirror_x=reflect,clockwise_deg=90*k,
                 iou=round(float((a&m).sum()/(a|m).sum()),5)))
    return sorted(scores,key=lambda s:-s['iou'])

def results(pdf):
    ims=fetch(pdf)
    fits={}
    for body,(front,rear) in {'Un 6':(26,34),'Xn 1439':(28,36)}.items():
        fits[body]={}
        for t in (170,210,240):
            a,b=silhouette(ims[front],t),silhouette(ims[rear],t)
            fits[body][str(t)]=dict(orientations=overlap(a,b),
              crop_fraction_top_bottom=[round(float(x.mean()),5) for x in (a[0],a[-1])])
    return dict(fits=fits,scope='Opposite silhouettes of each body. Nonuniform scaling allowed. No cross-piece registration, calibration, depth or contact claim.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pdf')
    print(json.dumps(results(p.parse_args().pdf),indent=2,sort_keys=True))
