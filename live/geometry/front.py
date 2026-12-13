"""Un 6 upper edge vs Xn 1439 lower edge. Front-only search in millimetres."""
import hashlib, json, sys
from pathlib import Path
import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from research.scans.faces import fetch, silhouette

PX = (871 / 110, 221 / 28)
STEP = .125
U = np.arange(-17., 17.001, STEP)
XS = np.arange(14., 96.01, .25)
ANGLES = np.arange(-10., 10.01, .5)
LOCK = HERE / 'front_lock.json'


def top(mask, x, px):
    """Upper envelope. Origin is main front crop top left in physical units."""
    h, w = mask.shape
    i = np.rint((x - 55.) * px + (w - 1) / 2).astype(int)
    valid = (i >= 0) & (i < w)
    i = i.clip(0, w-1)
    j = mask.argmax(axis=0)[i]
    valid &= mask.any(axis=0)[i] & (j > 0) & (i > 0) & (i < w-1)
    return ((j - h / 2) / px + 563 / PX[0]), valid


def bottom(mask, angle, px):
    """Rotate around fragment raster centre, marking boundary-censored samples."""
    h, w = mask.shape
    a = cv.getRotationMatrix2D(((w-1)/2, (h-1)/2), -float(angle), 1 / (px*STEP))
    a[:, 2] += [len(U)//2 - (w-1)/2, len(U)//2 - (h-1)/2]
    marked = mask.copy()
    marked[[0, -1], :] *= 2
    marked[:, [0, -1]] *= 2
    rot = cv.warpAffine(marked, a, (len(U),len(U)), flags=cv.INTER_NEAREST)
    j = len(U)-1 - (rot[::-1] > 0).argmax(axis=0)
    return U[j] + STEP/2, rot[j, np.arange(len(U))] == 1


def profile(masks, x, angle, px=PX):
    y0, ok0 = top(masks[0], x[...,None] + U, px[0])
    y1, ok1 = bottom(masks[1], angle, px[1])
    return np.where(ok0 & ok1, y0 - y1, np.nan)


def stats(values):
    g = values[np.isfinite(values)]
    if g.size == 0:
        return {'width':0.,'loss':None}
    return dict(width=float(len(g)*STEP), loss=float(np.abs(g).mean()),
                median_gap=float(np.median(g)), p05=float(np.quantile(g,.05)),
                p95=float(np.quantile(g,.95)), min_gap=float(g.min()),
                within_05=float(np.mean(np.abs(g)<=.5)),
                within_1=float(np.mean(np.abs(g)<=1)),
                penetration_05=float(np.mean(g<-.5)))


def evaluate(masks, pose, px=PX):
    return stats(profile(masks,np.asarray(pose['x']),pose['angle'],px) - pose['y'])


def search(masks):
    rows = []
    for angle in ANGLES:
        p = profile(masks,XS,angle)
        # Exploratory contact envelope tolerates 5% nominal penetration.
        y = np.nanquantile(p,.05,axis=1)
        loss = np.nanmean(np.abs(p-y[:,None]),axis=1)
        for i in np.flatnonzero((np.isfinite(p).sum(axis=1)*STEP >= 20.) & np.isfinite(loss)):
            rows.append(dict(x=float(XS[i]),y=float(y[i]),angle=float(angle),loss=float(loss[i])))
    rows.sort(key=lambda r: (r['loss'],abs(r['angle']),r['x']))
    return rows


def lock(ims):
    masks = [silhouette(ims[i],210) for i in (26,28)]
    rows = search(masks)
    selected = []
    for row in rows:
        if all(abs(row['x']-p['x']) >= 4 for p in selected):
            selected.append(row)
            if len(selected) >= 8:
                break
    for r in selected:
        r['front'] = evaluate(masks,r)
    best = selected[0]
    close = [r['x'] for r in rows if r['loss'] <= best['loss']+.10]
    # Matched controls change horizontal position only, avoiding another fit.
    shifts = [{**{k:best[k] for k in ['y','angle']},'x':best['x']+dx}
              for dx in [-8,-4,-2,2,4,8] if 14<=best['x']+dx<=96]
    return dict(search_count=len(rows), config=dict(threshold=210, pixels_per_mm=PX,
        rear_orientation='fliplr_then_cw90_both',rear_policy='raster centres, same scale per object, no refitting',
        comparison='fixed front poses by rear mean absolute gap, report overlap below -0.5 mm',
        sensitivity='thresholds 170/210/240, alternate Xn identity and mirror+270, Xn scale +/-5%, rear width calibration, no-contact lift 2mm'),
        shortlist=selected, shifts=shifts, close_x=[min(close),max(close)], close_x_count=len(set(close)),
        algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    result = lock(fetch(sys.argv[1]))
    if LOCK.exists():
        if json.loads(LOCK.read_text()) != json.loads(json.dumps(result)):
            raise SystemExit('Refusing to change existing front lock')
    else:
        LOCK.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(hashlib.sha256(LOCK.read_bytes()).hexdigest())
    print([(r['x'],r['y'],r['angle'],r['loss']) for r in result['shortlist']])
    print(result['close_x_count'],result['close_x'])
