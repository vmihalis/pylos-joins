"""Toy geometry only. No experiment seeds, generator, or archive material."""
import copy
import json
import numpy as np
import pytest
from loop import robust


def toy(t):
    return np.c_[t, .07*np.sin(13.*t) + .034*np.cos(22.*t+.8) + .025*t**2]


def pose(xy):
    return xy @ np.array([[0., -1.], [1., 0.]]) + np.array([.37, -.51])


def rms(x, y):
    return np.sqrt(np.mean(np.sum((x-y)**2, axis=1)))


@pytest.mark.parametrize("params", robust.GRID)
def test_exact_pose(params):
    c = toy(np.linspace(0, 1, 81))
    q = pose(c)
    pool = [{"id":"impostor", "edge":(c*[1,-1])[::-1].tolist()},
            {"id":"correct", "edge":c[::-1].tolist()}]
    inputs = copy.deepcopy(pool)
    rows = robust.match(q.tolist(), pool, params)
    assert inputs == pool
    json.dumps(rows, allow_nan=False)
    assert rows[0]['loss'] > 1e-3
    assert rows[1]['loss'] < 1e-10
    for row in rows:
        m = np.array(row['matrix'])
        np.testing.assert_allclose(np.linalg.det(m[:, :2]),1.,atol=1e-12)
        if row['id']=='correct':
            assert rms(c@m[:,:2].T + m[:,2], q)<1e-10


def test_different_ends_and_chip():
    c = toy(np.linspace(.105, 1, 104))
    q = pose(toy(np.linspace(0, .89, 75)))
    chipped = c.copy()
    chipped[44:48,1] += .07
    pool = [{"id":"other","edge":(c*[1,-1])[::-1].tolist()},
            {"id":"target","edge":chipped[::-1].tolist()}]
    rows = robust.match(q.tolist(),pool,{})
    assert rows[1]['loss'] < rows[0]['loss']
    m = np.array(rows[1]['matrix'])
    assert rms(c@m[:,:2].T + m[:,2],pose(c)) < .012


def test_size_and_degeneracy():
    assert robust.match([],[],{})==[]
    with pytest.raises(ValueError):
        robust.match([[0.,0.]], [{"id":"invalid","edge":[]}], {})
    out=robust.match([[0,0],[0,0]], [{"id":"point","edge":[[1,2],[1,2]]}], {})
    json.dumps(out,allow_nan=False)
    assert out[0]['loss']>=0
