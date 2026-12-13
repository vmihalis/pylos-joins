"""Partial rigid matching on open edges. Everything operates on geometry alone.

The two searched endpoint offsets describe *correspondence*, not spatial
scaling. Each returned pose is a proper planar rotation and translation.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

NAME = "robust"
HYPOTHESIS = ("An overlap search with robust weights recovers more correct "
              "poses on cropped, damaged curves than full-length alignment.")
GRID = [
    {"offset": 0.20, "arc": 0.40, "smoothing": 1.35, "overlap_penalty": 0.55},
    {"offset": 0.20, "arc": 0.00, "smoothing": 1.35, "overlap_penalty": 0.55},
    {"offset": 0.20, "arc": 1.00, "smoothing": 1.35, "overlap_penalty": 0.55},
    {"offset": 0.30, "arc": 0.65, "smoothing": 2.00, "overlap_penalty": 0.80},
]
_T = np.linspace(0., 1., 61)
_AXIS = np.arange(-5., 6.) / 5.
_PAIRS = np.stack(np.meshgrid(_AXIS, _AXIS), axis=-1).reshape(-1, 2)
_NEIGHBORS = np.stack(np.meshgrid(np.arange(-2., 3.), np.arange(-2., 3.)),
                      axis=-1).reshape(-1, 2)


def _resample(edge, reverse, arc, smoothing):
    points = np.asarray(edge, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError("An edge requires at least two finite XY samples")
    z = points[:, 0] + 1j * points[:, 1]
    if reverse:
        z = z[::-1]
    if smoothing > 0:
        z = gaussian_filter1d(z, smoothing, mode="nearest")
    t = np.linspace(0., 1., len(z))
    length = np.r_[0., np.cumsum(np.abs(np.diff(z)))]
    if arc and length[-1] > 1e-12:
        t = (1. - arc) * t + arc * length / length[-1]
    return np.interp(_T, t, z)


def _poses(q, c, offsets, penalty, iterations):
    # A row of offsets shifts both ends of normalized query time into
    # candidate time. Values beyond the available piece contribute no weight.
    start, end = offsets[..., 0, None], offsets[..., 1, None]
    rate = 1. + end - start
    t = start + rate * _T
    valid = (t >= -1e-12) & (t <= 1. + 1e-12)
    pos = np.clip(t, 0., 1.) * (len(_T) - 1)
    lo = np.minimum(pos.astype(np.intp), len(_T) - 2)
    row = np.arange(len(c))[:, None, None]
    a = c[row, lo]
    z = a + (c[row, lo+1] - a) * (pos-lo)
    w = np.broadcast_to(valid, z.shape).astype(float)
    # Geometric mean of the fractions covered on both curves. This also
    # penalizes matching a small central piece of either curve to the other.
    overlap = (np.minimum(1., (1.-start)/rate) - np.maximum(0., -start/rate)) * np.sqrt(rate)
    for step in range(iterations + 1):
        total = w.sum(axis=-1, keepdims=True).clip(min=1e-15)
        cm = (w*z).sum(axis=-1, keepdims=True) / total
        qm = (w*q).sum(axis=-1, keepdims=True) / total
        cov = ((z-cm).conj() * (q-qm) * w).sum(axis=-1, keepdims=True)
        rot = np.exp(1j * np.angle(cov))
        tr = qm - rot * cm
        residual = np.abs(rot*z + tr - q)
        if step < iterations:
            # Cauchy reweighting, scale from the current mean inlier error.
            scale = 1.8 * (w*residual).sum(axis=-1, keepdims=True) / total
            w = valid / (1. + np.square(residual / np.maximum(scale, 1e-10)))
    # Fixed contribution of all valid residuals resists tiny inlier clusters.
    bulk = (residual*valid).sum(axis=-1) / valid.sum(axis=-1)
    fit = (w*residual).sum(axis=-1) / total[..., 0]
    loss = (0.25*bulk + 0.75*fit) / np.power(overlap[..., 0], penalty)
    return loss, rot[..., 0], tr[..., 0]


def match(edge, candidates, params):
    if not candidates:
        return []
    config = {**GRID[0], **params}
    limit, penalty = config["offset"], config["overlap_penalty"]
    if not (0 <= limit < 0.5 and 0 <= config["arc"] <= 1 and penalty >= 0):
        raise ValueError("Invalid overlap search parameters")
    smooth = config["smoothing"]
    q = _resample(edge, False, config["arc"], smooth)
    c = np.stack([_resample(d["edge"], True, config["arc"], smooth) for d in candidates])
    # First score all offsets cheaply. Re-score the best three basins with
    # denser offsets, including their centres, before a final local refinement.
    offsets = _PAIRS[None, :, :] * limit
    loss, _, _ = _poses(q, c, offsets, penalty, 1)
    top = np.argsort(loss, axis=1, kind='stable')[:, :3]
    centres = offsets[0, top]
    idx = np.arange(len(c))
    for step in (limit/20., limit/80.):
        refined = centres[:, :, None, :] + step * _NEIGHBORS
        offsets = np.clip(refined.reshape(len(c), -1, 2), -limit, limit)
        loss, rot, tr = _poses(q, c, offsets, penalty, 2)
        best = np.argmin(loss, axis=1)
        centres = offsets[idx, best][:, None, :]
    out = []
    for i, j in enumerate(best):
        r, t = rot[i, j], tr[i, j]
        out.append({"id": candidates[i]["id"], "loss": float(loss[i, j]),
                    "matrix": [[float(r.real), -float(r.imag), float(t.real)],
                               [float(r.imag), float(r.real), float(t.imag)]]})
    return out
