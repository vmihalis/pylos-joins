"""Analytic examples only, separate from the experiment panels."""
import json
import numpy as np
import pytest
from adapt import multiscale as algo


def fixture():
    t = np.linspace(-.5, .5, 99)
    y = .07*np.sin(18*t) + .027*np.sin(39*t + .7) + .051*t*t
    pts = np.column_stack((t, y))
    c, s = np.cos(-1.16), np.sin(-1.16)
    a = np.array([[c, -s], [s, c]])
    shift = np.array([2.3, -.45])
    src = (pts[::-1]-shift) @ a
    return pts, src, np.column_stack((a, shift))


@pytest.mark.parametrize("params", algo.GRID)
def test_exact_orientation_pose_and_no_mutations(params):
    query, true, expected = fixture()
    choices = [{'id':'reflected', 'edge':(true * [1, -1]).tolist()},
               {'id':'correct', 'edge':true.tolist()}]
    before = json.dumps(choices)
    rows = algo.match(query.tolist(), choices, params)
    assert before == json.dumps(choices)
    json.dumps(rows, allow_nan=False)
    assert rows[0]['loss'] > 1e-3 and rows[1]['loss'] < 1e-11
    np.testing.assert_allclose(rows[1]['matrix'], expected, atol=1e-10)
    for r in rows:
        rot = np.array(r['matrix'])[:,:2]
        assert np.linalg.det(rot) == pytest.approx(1.)
        np.testing.assert_allclose(rot.T @ rot, np.eye(2), atol=1e-11)
    assert algo.match(query, choices[::-1], params) == rows[::-1]


def test_uneven_partial_overlap_and_local_damage():
    query, src, expected = fixture()
    damaged = src[10:-3].copy()
    damaged[29:36] += [.070, .02]
    distractor = np.column_stack((np.linspace(0,1,89), .05*np.cos(np.linspace(0,13,89))))
    choices = [{'id':'a','edge':damaged.tolist()}, {'id':'b','edge':distractor.tolist()}]
    first, second = algo.match(query[8:-2], choices, {})
    assert first['loss'] < second['loss']
    delta = first['matrix'] - expected
    residuals = damaged @ delta[:,:2].T + delta[:,2]
    assert np.sqrt(np.mean(np.sum(residuals**2,axis=1))) < .012


def test_rank_deficient_lines_return_finite_values():
    rows = algo.match([[0.,0.],[0.,1.]], [{'id':'line','edge':[[1.,1.],[0.,1.]]}], {})
    json.dumps(rows, allow_nan=False)
    assert rows[0]['loss'] < 1e-11
    assert algo.match([], [], {}) == []
    with pytest.raises(ValueError):
        algo.match([[0,0],[0,0]], [{'id':'line','edge':[[1.,1.],[0.,1.]]}], {})
