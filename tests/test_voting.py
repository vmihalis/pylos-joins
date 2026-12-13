"""Unit tests using only hand-specified analytic contours."""
import json

import numpy as np
import pytest

from adapt import voting


def _curve(t):
    return np.column_stack((t, .057*np.sin(16*t) + .024*np.cos(33*t) + .027*np.sin(6*t)))


def _record(points):
    a = -1.78
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    t = np.array([-2.75, 1.32])
    return {"id": "c", "edge": ((points[::-1] - t) @ rot).tolist()}, np.c_[rot, t]


def _alternatives(edge):
    return [{"id": "m", "edge": (edge[::-1] * [1., -1.]).tolist()},
            {"id": "s", "edge": (edge[::-1] * [1., .48]).tolist()}]


@pytest.mark.parametrize("params", voting.GRID)
def test_exact_and_proper(params):
    points = _curve(np.linspace(0., 1., 81)**1.26)
    query = points.tolist()
    partner, pose = _record(points)
    options = [partner, *_alternatives(points)]
    saved = json.dumps([query, options, params])
    result = voting.match(query, options, params)
    assert saved == json.dumps([query, options, params])
    json.dumps(result, allow_nan=False)
    assert sorted(p["id"] for p in result) == ["c", "m", "s"]
    for record in result:
        assert record["loss"] >= 0
        m = np.asarray(record["matrix"])[:, :2]
        np.testing.assert_allclose(m.T @ m, np.eye(2), atol=1.e-10)
        assert np.linalg.det(m) == pytest.approx(1.)
    best = min(result, key=lambda p: p["loss"])
    assert best["id"] == "c"
    assert best["loss"] < 1.e-10
    np.testing.assert_allclose(best["matrix"], pose, atol=1.e-10)


def test_eroded_middle_and_lost_ends():
    query = _curve(np.linspace(.10, 1., 94))
    t = np.linspace(0., .88, 71)
    t = t[(t < .42) | (t > .49)]
    damaged = _curve(t)
    damaged[18:22, 1] += [.007, .021, .017, .015]
    partner, pose = _record(damaged)
    options = [*_alternatives(damaged), partner]
    result = voting.match(query.tolist(), options, {})
    best = min(result, key=lambda p: p["loss"])
    assert best["id"] == "c"
    error = (np.asarray(best["matrix"]) - pose) @ np.c_[partner["edge"], np.ones(len(t))].T
    assert np.sqrt(np.mean(np.sum(error**2, axis=0))) < .02


def test_no_chord_coverage():
    query = [[0., 0.], [.10, .05]]
    assert voting.match(query, [], {}) == []
    outcome = voting.match(query, [{"id": "x", "edge": query[::-1]}], {})
    assert outcome[0]["id"] == "x"
    assert outcome[0]["loss"] < 1.e-10
    json.dumps(outcome, allow_nan=False)
