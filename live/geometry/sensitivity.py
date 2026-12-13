"""Post hoc stress test, applying identical crop-origin offsets to every locked pose."""
import csv
import hashlib
import itertools
import json
import sys
from collections import Counter

import numpy as np

import front
import rear

HERE = front.HERE
LEVELS = (170, 210, 240)
# Physical offset in common oriented coordinates, in nominal mm, right/down.
GRID = np.arange(-3, 4) * .25


def score(poses, masks):
    """Compute only rear discrepancies. x/y/angle stored in each pose are unchanged."""
    dx = GRID[:, None]
    dy = GRID[:, None]
    all_gaps = []
    for p in poses:
        # The relative crop-origin error translates the sampling frame, not the
        # registration hypothesis. Apply in main axes after both transformations.
        top, ok_t = front.top(masks[0], p['x'] + front.U + dx, front.PX[0])
        bottom, ok_b = front.bottom(masks[1], p['angle'], front.PX[1])
        base = np.where(ok_t & ok_b, top-bottom-p['y'], np.nan)
        all_gaps.append(base[:,None,:]-dy)
    a = np.stack(all_gaps, axis=2)  # dx, dy, pose, sample
    valid = np.isfinite(a).sum(axis=-1)
    assert np.all(valid > 0)
    loss = np.nanmean(np.abs(a),axis=-1)
    return loss, valid * front.STEP, (np.abs(a) <= .5).sum(axis=-1)/valid, (a < -.5).sum(axis=-1)/valid


def run(pdf):
    lock = rear.verify()
    before = json.dumps(lock, sort_keys=True)
    poses = lock['shortlist']
    assert len(poses) == 8
    old = json.loads((HERE/'metrics.json').read_text())
    assert old['front_lock_sha256'] == rear.DIGEST
    ims = front.fetch(pdf)
    masks = {(ref, t): rear.orient(front.silhouette(ims[ref],t))
             for ref,t in itertools.product((34,36),LEVELS)}
    print('Widths, heights of front and rotated reverse images')
    print([(ims[f].shape[::-1],masks[r,210].shape[::-1]) for f,r in [(26,34),(28,36)]])
    rows = []
    for t_main,t_small in itertools.product(LEVELS,repeat=2):
        loss,width,near,overlap = score(poses,(masks[34,t_main],masks[36,t_small]))
        if t_main == t_small:
            old_rows = old['thresholds'][str(t_main)]['shortlist']
            # Check all earlier unperturbed predictions, including x ordering.
            assert [p['x'] for p in poses] == [r['x'] for r in old_rows]
            for matrix,key in zip((loss,width,near,overlap),('loss','width','within_05','penetration_05')):
                np.testing.assert_allclose(matrix[3,3], [r['rear'][key] for r in old_rows], atol=1.e-12,rtol=0.)
        # Equal vertical increments must monotonically move measured support
        # into projected overlap. The count of usable columns remains fixed.
        assert np.all(np.diff(overlap,axis=1)>=0.) and np.all(np.diff(width,axis=1)==0.)
        for ix,iy in itertools.product(range(len(GRID)),repeat=2):
            scores = loss[ix,iy]
            rank = int(1 + np.sum(scores < scores[0]))
            row = dict(threshold_main=t_main,threshold_small=t_small,
                       dx_mm=float(GRID[ix]),dy_mm=float(GRID[iy]),rank_front1=rank,
                       winner_index=int(np.argmin(scores)+1),
                       support_min_mm=float(width[ix,iy].min()),
                       front1_near_fraction=float(near[ix,iy,0]),
                       front1_overlap_fraction=float(overlap[ix,iy,0]),
                       margin_front1_minus_best_other_mm=float(scores[0]-scores[1:].min()),
                       winner_margin_mm=float(np.sort(scores)[1]-scores.min()))
            row.update({f'loss_front{i}_mm':float(v) for i,v in enumerate(scores,1)})
            rows.append(row)
    assert before == json.dumps(lock,sort_keys=True)
    assert len(rows) == len(LEVELS)**2*len(GRID)**2
    with (HERE/'sensitivity.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('Reproduced 24 earlier pose/threshold checks with unchanged lock', rear.DIGEST)
    summarize(rows)


def summarize(rows):
    for scope,selected in [
        ('210 only',[r for r in rows if r['threshold_main']==r['threshold_small']==210]),
        ('210 +/-0.25',[r for r in rows if r['threshold_main']==r['threshold_small']==210
                        and max(abs(r['dx_mm']),abs(r['dy_mm']))<=.25]),
        ('matched thresholds',[r for r in rows if r['threshold_main']==r['threshold_small']]),
        ('no offset',[r for r in rows if r['dx_mm']==r['dy_mm']==0]),
        ('all',rows)]:
        print(scope, len(selected), 'ranks', Counter(r['rank_front1'] for r in selected),
              'winners',Counter(r['winner_index'] for r in selected))
        for key in ('loss_front1_mm','loss_front2_mm','winner_margin_mm','support_min_mm','margin_front1_minus_best_other_mm',
                    'front1_near_fraction','front1_overlap_fraction'):
            values = [r[key] for r in selected]
            print(' ',key,round(min(values),5),round(max(values),5))
    print('csv sha256',hashlib.sha256((HERE/'sensitivity.csv').read_bytes()).hexdigest())


if __name__ == '__main__':
    run(sys.argv[1])
