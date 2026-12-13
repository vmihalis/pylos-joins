"""Local analytic toy shapes. Never import the panel generator or read labels."""
import json
import numpy as np
import pytest

from loop import curvature


def _shape(t, k=11.):
    return np.column_stack((t, .056*np.sin(k*t) + .048*np.cos(22*t) + .018*np.cos(32*t)))


def _records(points):
    angle = 2.31
    c, s = np.cos(angle), np.sin(angle)
    pose = np.array([[c, -s, .75], [s, c, -1.11]])
    partner = (points[::-1] - pose[:, 2]) @ pose[:, :2]
    other = _shape(np.linspace(1., 0., 90), 14.)
    records = [{"id": "a", "edge": other.tolist()},
               {"id": "b", "edge": partner.tolist()},
               {"id": "c", "edge": (points[::-1] * [1, -1]).tolist()}]
    return records, pose


@pytest.mark.parametrize("config", curvature.GRID)
def test_exact_rigid(config):
    samples = _shape(np.linspace(0., 1., 90)**1.1)
    query = samples.tolist()
    candidates, pose = _records(samples)
    before = json.dumps([query, candidates, config])
    results = curvature.match(query, candidates, config)
    assert json.dumps([query, candidates, config]) == before
    json.dumps(results, allow_nan=False)
    assert sorted(r["id"] for r in results) == ["a", "b", "c"]
    for r in results:
        assert r["loss"] >= 0
        rotation = np.asarray(r["matrix"])[:, :2]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(2), atol=1.e-10)
        assert np.linalg.det(rotation) == pytest.approx(1.)
    best = min(results, key=lambda r: r["loss"])
    assert best["id"] == "b"
    assert best["loss"] < 1.e-10
    np.testing.assert_allclose(best["matrix"], pose, atol=1.e-10)


def test_damage_and_asymmetric_loss_of_ends():
    query = _shape(np.linspace(.12, 1., 100))
    points = _shape(np.linspace(0., .90, 74))
    points[31:35, 1] += .018
    candidates, pose = _records(points)
    results = curvature.match(query.tolist(), candidates, {})
    best = min(results, key=lambda r: r["loss"])
    assert best["id"] == "b"
    error = (np.asarray(best["matrix"]) - pose) @ np.c_[candidates[1]["edge"], np.ones(len(points))].T
    assert np.sqrt(np.mean(np.sum(error**2, axis=0))) < .02


def test_short_segment_and_duplicate_samples():
    points = _shape(np.linspace(0., 1., 74))
    candidates, _ = _records(points)
    candidates.append({"id": "d", "edge": [[0., 0.], [.0001, 0.], [.0001, 0.]]})
    results = curvature.match(points.tolist(), candidates, {})
    assert len(results) == 4
    assert all(np.isfinite(r["loss"]) for r in results)
    assert min(results, key=lambda r: r["loss"])["id"] == "b"
    assert curvature.match(points.tolist(), [], {}) == []
