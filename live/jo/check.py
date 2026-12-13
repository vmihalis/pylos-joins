"""Private, exploratory row-placement check on PON IV. Outputs summaries only.

python check.py /path/to/vol1.pdf > results.json
"""
from pathlib import Path
import hashlib
import io
import itertools
import json
import sys

import fitz
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SHA = "9837b1b9c0d979d7a86acf65c635dbdc2fd583503bb1a0245d7268f3aac80b01"
# Exploratory seeds chosen from horizontal contrast profiles. Each is the line
# below row 12, 13, 14, 15, 16 respectively. Coordinates are zero-based.
BANDS = [(360,610,[742,807,879,948,1020]), (360,550,[743,806,878,950,1025]),
         (197,310,[755,815,897,956,1038]), (38,143,[761,824,906,976,1047])]
CX = 143.0

def get_image(doc, xref):
    assert xref in [im[0] for im in doc[342].get_images()]
    b = doc.extract_image(xref)['image']
    return np.array(Image.open(io.BytesIO(b)).convert('L'), dtype=float)

def component(mask, large=False):
    labels, _ = ndi.label(mask, np.ones((3,3)))
    idx = 1 + np.bincount(labels.ravel())[1:].argmax() if large else labels[906,143]
    assert idx
    return labels == idx

def response(a, margin=5):
    d = ndi.gaussian_filter(a,(3.,1.)) - ndi.gaussian_filter(a,(.7,1.))
    mask = ndi.binary_fill_holes(a < 235)
    if margin:
        mask = ndi.binary_erosion(mask, iterations=margin)
    return np.clip(d,-25,25) * mask * (a < 220)

def line(q,lo,hi,seed,radius=11):
    x = np.arange(lo,hi)
    slopes = np.arange(-.16,.161,.005)
    y = np.arange(max(0,seed-radius), min(len(q),seed+radius+1))
    yy = np.rint(y[None,:,None] + slopes[:,None,None]*(x-x.mean())).astype(int)
    p = q[np.clip(yy,0,len(q)-1),x] * ((yy>=0) & (yy<len(q)))
    score = p.mean(-1)
    i,j = np.unravel_index(score.argmax(),score.shape)
    return dict(y=int(y[j]), x=float(x.mean()), slope=round(float(slopes[i]),4),
                strength=round(float(score[i,j]),2), fraction_above_8=round(float((p[i,j]>8).mean()),3))

def project(rule,x):
    return rule['y'] + (x-rule['x'])*rule['slope']

def coverage(pts, fmask, source, dest, dx, scale, extra):
    # Inverse similarity transform, registering the divider at the chosen x.
    x = CX+dx
    theta = np.arctan(dest['slope']) - np.arctan(source['slope']) + np.radians(extra)
    z = (pts - complex(x,project(dest,x))) * np.exp(-1j*theta)/scale
    u = np.rint(z.real+source['x']).astype(int)
    v = np.rint(z.imag+source['y']).astype(int)
    valid = (u>=0)&(u<fmask.shape[1])&(v>=0)&(v<fmask.shape[0])
    return fmask[v[valid],u[valid]].sum()/len(u)

def main(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the verified publisher part 1 PDF")
    with fitz.open(path) as doc:
        a,b = (get_image(doc,n) for n in (1129,1135))
        mm = {}
        for n in (1129,1135):
            r = doc[342].get_image_rects(n)[0]
            mm[n] = [round(v*25.4/72,2) for v in (r.width,r.height)]
    assert a.shape==(1827,679) and b.shape==(110,126)
    q = response(a)
    rules = [[line(q,lo,hi,y) for y in seeds] for lo,hi,seeds in BANDS]
    # Make the ordinal assignment explicit: 16 ruled rows between the selected
    # bottom of row 12 and the long baseline above the lower margin.
    ruler_track = [line(q,360,610,y) for y in
                   (742,807,878,948,1020,1098,1166,1224,1287,1335,1390,
                    1448,1513,1571,1629,1680,1757)]
    assert [a['y'] for a in ruler_track[:5]] == [a['y'] for a in rules[0]]
    fragment = {m:[line(response(b,m),16,110,s,10) for s in (36,62,105)] for m in [0,3,6,9]}
    divider = fragment[6][0]
    out = dict(pdf_sha256=SHA, printed_raster_mm=mm,
               right_ruler_track_below_12_to_28=ruler_track,
               main_seed_windows=BANDS, main_rules_below_12_to_16=rules,
               fragment_margin_tests=fragment, gaps={}, placements={})
    gaps = {}
    for threshold in (230,245,250):
        yy,xx = np.nonzero(component(a>=threshold))
        gaps[threshold] = xx+1j*yy
        out['gaps'][threshold]=dict(n=len(xx),x=[int(xx.min()),int(xx.max())],
                                     y=[int(yy.min()),int(yy.max())],
                                     median=[float(np.median(xx)),float(np.median(yy))])
    fmask=ndi.binary_fill_holes(component(b<235,True))
    for i in range(4):
        # Include neighboring row pairs as controls. Coverage is only an
        # implication of assuming the fragment covered this particular void.
        y0 = [project(r[i],CX) for r in rules]
        pitch = [project(r[i+1],CX)-project(r[i],CX) for r in rules]
        nominal = [coverage(gaps[245],fmask,divider,r[i],0,1,0) for r in rules]
        values = [coverage(gap,fmask,divider,r[i],dx,s,h) for gap,r,dx,s,h in
                  itertools.product(gaps.values(),rules,(-30,-15,0,15,30),(.95,1.,1.05),(-3,0,3))]
        def dec(v):return np.round(v,4).tolist()
        out['placements'][f'{12+i}-{13+i}'] = dict(y_at_143=dec(y0),
                pitch_to_following_rule=dec(pitch),
                rotation_deg=dec([np.degrees(np.arctan(r[i]['slope'])-np.arctan(divider['slope'])) for r in rules]),
                nominal_gap_fraction=dec(nominal), trials=len(values),
                gap_fraction_min_med_max=dec([min(values),np.median(values),max(values)]))
    return out

if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1]),indent=2))
