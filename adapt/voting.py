"""Rigid chord voting with robust point-to-line refinement for open contours.

Lengths are measured between two points, never along the break. Thus damage
between the anchors does not change the reference length. Local descriptors
are unnecessary. Distinct chords vote for a common relative position and angle.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

NAME = "voting"
HYPOTHESIS = ("Rigid transforms supported by several equal-length chords can "
              "recover eroded joins despite changes in local arc length.")
GRID = [
    {"sigma": 1.15, "radius": 0.014, "tangent": 0.016},
    {"sigma": 1.70, "radius": 0.011, "tangent": 0.010},
    {"sigma": 0.85, "radius": 0.017, "tangent": 0.023},
]
_SPANS = np.array([.28, .45, .61])


def _unit(z):
    mag = np.abs(z)
    return np.where(mag > 1.e-12, z / np.maximum(mag, 1.e-12), 1.+0.j)


def _xy(z):
    return np.stack((z.real, z.imag), axis=-1)


def _chords(z):
    # For each anchor find the first later crossing of each Euclidean radius.
    i = np.linspace(0, len(z)-2, min(27, len(z)-1)).round().astype(int)
    dist = np.abs(z[None, :] - z[i, None])
    dist[np.arange(len(z))[None, :] <= i[:, None]] = 0.
    cross = (dist[None] >= _SPANS[:, None, None]).argmax(axis=-1)
    row = np.arange(len(i))
    lo = dist[row, cross-1]
    hi = dist[row, cross]
    f = np.clip((_SPANS[:, None]-lo) / np.maximum(hi-lo, 1.e-12), 0., 1.)
    end = z[cross-1] + f * (z[cross]-z[cross-1])
    return z[i], _unit(end-z[i]), cross > 0


def _prepare(edge, sigma):
    points = np.asarray(edge, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Expected at least two finite 2D points")
    center = points[:, 0].mean() + 1j * points[:, 1].mean()
    z = gaussian_filter1d(points[:, 0] + 1j * points[:, 1] - center, sigma, mode="nearest")
    direction = _unit(z[-1] - z[0])
    z *= direction.conjugate()
    normal = 1j * _unit(np.gradient(z))
    return center, direction, z, normal, _chords(z)


def _vote(qchords, cchords):
    # Hypotheses live in edge-centred frames so translation bins are independent
    # of arbitrary input origin. Vote on two staggered grids to reduce aliasing.
    qa, qu, qok = qchords
    ca, cu, cok = cchords
    span, i, j = np.nonzero(qok[:, :, None] & cok[:, None, :])
    r = qu[span, i] * cu[span, j].conj()
    t = qa[i] - r * ca[j]
    keep = (np.abs(t.real) < .35) & (np.abs(t.imag) < .25) & (r.real > .7)
    r, t = r[keep], t[keep]
    if not len(t):
        return np.array([1.+0.j]), np.array([0.j])
    score = np.zeros(len(t))
    for bias in (0., .5):
        a = np.floor(t.real / .035 + 11 + bias).astype(int)
        b = np.floor(t.imag / .035 + 8 + bias).astype(int)
        c = np.floor(r.imag / .085 + 10 + bias).astype(int)
        key = a + 24 * (b + 18*c)
        score += np.bincount(key)[key]
    # Keep distinct translations to avoid concentrating all starts on one peak.
    bins = np.floor((t.real + .36) / .03).astype(int)
    maxima = np.zeros(25)
    np.maximum.at(maxima, bins, score)
    peaks = np.flatnonzero(score == maxima[bins])
    best = peaks[np.unique(bins[peaks], return_index=True)[1]]
    best = best[np.argsort(-score[best])[:8]]
    return np.r_[1.+0.j, r[best]], np.r_[0.j, t[best]]


def _nearest(tree, q, nq, p):
    dist, index = tree.query(_xy(p))
    normal = nq[index]
    delta = p - q[index]
    residual = delta.real * normal.real + delta.imag * normal.imag
    # Tangential slippage beyond the first or last segment is missing support.
    interior = ((index > 0) & (index < len(q)-1)) | (dist < .011)
    return dist, normal, residual, interior


def _align(tree, q, nq, c, nc, r, t, radius, tangent):
    for scale in (.035, .022, radius):
        p = r[:, None] * c + t[:, None]
        d, n, e, valid = _nearest(tree, q, nq, p)
        w = valid / (1.+(d / scale)**2)
        # Linearize translation and angle, downweighting distant outliers.
        jac = np.stack((n.real, n.imag, p.real*n.imag - p.imag*n.real), axis=1)
        left = jac * w[:, None]
        h = left @ jac.swapaxes(1, 2) + np.diag([.03, .03, .01])
        step = np.linalg.solve(h, left @ e[..., None])[..., 0]
        a = np.exp(-1j * np.clip(step[:, 2], -.12, .12))
        t = a*t - (step[:, 0] + 1j*step[:, 1])
        r *= a
    p = r[:, None] * c + t[:, None]
    d, n, e, valid = _nearest(tree, q, nq, p)
    count = valid.sum(axis=1)
    agreement = np.abs(r[:, None]*nc - n)
    cost = .8*np.abs(e) + .2*d + tangent*agreement
    # Smoothly cap large residuals on eroded patches.
    error = (valid * (cost / (1.+cost/.055))).sum(axis=1)
    fraction = np.minimum(1., count / len(c))
    loss = error / np.maximum(count, 1) + .025*(1.-fraction)**2
    loss[count < .5*len(c)] = 1.
    i = np.argmin(loss)
    return float(loss[i]), r[i], t[i]


def match(edge, candidates, params):
    """Return losses and proper rigid transforms mapping each candidate to edge."""
    cfg = {**GRID[0], **params}
    origin, axis, q, nq, chords = _prepare(edge, cfg["sigma"])
    tree = cKDTree(_xy(q))
    output = []
    for record in candidates:
        center, direction, c, nc, other = _prepare(record["edge"][::-1], cfg["sigma"])
        r, t = _vote(chords, other)
        loss, rot, shift = _align(tree, q, nq, c, nc, r, t, cfg["radius"], cfg["tangent"])
        rot *= axis * direction.conjugate()
        shift = origin + axis*shift - rot*center
        output.append({"id": record["id"], "loss": loss,
                       "matrix": [[float(rot.real), float(-rot.imag), float(shift.real)],
                                  [float(rot.imag), float(rot.real), float(shift.imag)]]})
    return output
