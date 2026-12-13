"""Toy and locked-output checks. No source images or new fits needed."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import front, rear


def test_orientation():
    a=np.array([[1,2,3],[4,5,6]])
    assert rear.orient(a).tolist()==[[6,3],[5,2],[4,1]]


def test_metric_and_direction():
    m=np.zeros((110,110),np.uint8)
    m[30:,1:-1]=1
    s=np.zeros((121,121),np.uint8)
    s[20:101,20:101]=1
    masks=(m,s)
    x=np.array(55.)
    p=front.profile(masks,x,0,(1.,8.))
    assert np.isfinite(p).sum()==81
    assert np.nanstd(p)<1.e-10
    pose=dict(x=55.,y=float(np.nanmin(p)),angle=0.)
    assert front.evaluate(masks,pose,(1.,8.))['loss']==0.
    lifted=front.evaluate(masks,{**pose,'y':pose['y']-2.},(1.,8.))
    assert abs(lifted['median_gap']-2)<1.e-10
    assert lifted['penetration_05']==0.


def test_crop_censoring():
    s=np.ones((121,121),np.uint8)
    _,valid=front.bottom(s,0.,8.)
    assert not valid.any()
    _,valid=front.top(s,np.array([55.]),1.)
    assert not valid.any()


def test_lock_and_transfer():
    lock=rear.verify()
    output=json.loads((front.HERE/'metrics.json').read_text())
    assert output['front_lock_sha256']==rear.DIGEST
    assert all(abs(a['x']-b['x'])>=4 for i,a in enumerate(lock['shortlist']) for b in lock['shortlist'][:i])
    for level,row in output['thresholds'].items():
        assert [x['x'] for x in row['shortlist']]==[x['x'] for x in lock['shortlist']]
        if level=='210':
            assert [x['front'] for x in row['shortlist']]==[x['front'] for x in lock['shortlist']]
