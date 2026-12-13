"""Partial alignment of two directed open curves using tangent and turning signatures.

Complex numbers encode planar points. Multiplication by a unit complex number
is a rotation, so fitting cannot introduce reflections or change physical scale.
The slight variation in *sampling* rate compensates for smoothed or chipped arcs.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

NAME = "curvature"
HYPOTHESIS = ("Searching partial overlap with local turns and tangents recovers more "
              "cropped partners than fitting entire edges.")
GRID = [
    {"sigma": 1.25, "signature": 0.022, "drift": 0.045},
    {"sigma": 0.85, "signature": 0.030, "drift": 0.055},
    {"sigma": 1.90, "signature": 0.018, "drift": 0.035},
    {"sigma": 1.25, "signature": 0.012, "drift": 0.0},
]


def _curve(edge, sigma):
    """Smooth in acquisition order, then measure distance along the smoothed arc."""
    xy = np.asarray(edge, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError("Expected at least two finite 2D samples")
    z = xy[:, 0] + 1j * xy[:, 1]
    z = gaussian_filter1d(z, sigma, mode="nearest")
    s = np.r_[0., np.cumsum(np.abs(np.diff(z)))]
    keep = np.r_[True, np.diff(s) > 1.e-12]
    if keep.sum() < 2:
        raise ValueError("Zero-length curve")
    return (s[keep] - s[keep][-1] / 2, z[keep])


def _unit(v):
    return v / np.maximum(np.abs(v), 1.e-12)


def _features(z):
    # Secants straddling each point give rotation-covariant tangents.
    # Their complex ratios are invariant signed turns (no angle unwrap).
    tangent = _unit(z[..., 2:] - z[..., :-2])
    turn = tangent[..., 2:] * tangent[..., :-2].conj()
    return z[..., 2:-2], tangent[..., 1:-1], turn


def _fit(q, c, weight):
    den = np.maximum(weight.sum(axis=1), 1.e-12)
    mq = (weight * q).sum(axis=1) / den
    mc = (weight * c).sum(axis=1) / den
    cross = (weight * q * c.conj()).sum(axis=1) - den * mq * mc.conj()
    rot = np.where(np.abs(cross) > 1.e-12, _unit(cross), 1.+0.j)
    return rot, mq - rot * mc


def _search(query, candidate, arc, offset, rate, signature, refine=False):
    q, tq, kq = query
    cs, cz = candidate
    where = offset[:, None] + rate[:, None] * arc
    c, tc, kc = _features(np.interp(where, cs, cz))
    weight = ((where[:, :-4] >= cs[0]) & (where[:, 4:] <= cs[-1])).astype(float)
    count = weight.sum(axis=1)
    rot, shift = _fit(q, c, weight)
    d = np.abs(q - (rot[:, None] * c + shift[:, None]))
    if refine:
        # Bound the influence of damaged patches on the final pose.
        rot, shift = _fit(q, c, weight / (1. + (d / .020) ** 2))
        d = np.abs(q - (rot[:, None] * c + shift[:, None]))
    mismatch = np.abs(tq - rot[:, None] * tc) + .55 * np.abs(kq - kc)
    error = d + signature * mismatch
    # Keep partial overlaps competitive but resist cherry-picking tiny subarcs.
    available = min(len(q), max(1., (cs[-1] - cs[0]) / (arc[1] - arc[0]) - 4))
    coverage = np.minimum(1., count / available)
    loss = (error * weight).sum(axis=1) / np.maximum(count, 1.) / np.maximum(.05, coverage)
    loss[count < max(3., .58 * available)] = np.inf
    i = np.argmin(loss)
    return loss[i], rot[i], shift[i], offset[i], rate[i]


def match(edge, candidates, params):
    """Return one proper rigid pose and nonnegative matching loss per candidate."""
    cfg = {**GRID[0], **params}
    sigma, signature, drift = cfg["sigma"], cfg["signature"], cfg["drift"]
    qs, qz = _curve(edge, sigma)
    arc = np.linspace(qs[0], qs[-1], int(np.clip(round(qs[-1] * 110), 20, 100)) + 1)
    query = _features(np.interp(arc, qs, qz))
    offsets = np.linspace(-.30, .30, 51)
    rates = np.array([-1., 0., 1.]) if drift else np.array([0.])
    offset = np.tile(offsets, len(rates))
    rate = 1. + drift * np.repeat(rates, len(offsets))
    fine_offset = np.tile(np.linspace(-.006, .006, 5), len(rates))
    fine_rate = .5 * drift * np.repeat(rates, 5)
    results = []
    for record in candidates:
        candidate = _curve(record["edge"][::-1], sigma)
        _, _, _, origin, speed = _search(query, candidate, arc, offset, rate, signature)
        loss, rot, t, _, _ = _search(query, candidate, arc, origin + fine_offset,
                                     speed + fine_rate, signature, refine=True)
        if not np.isfinite(loss):
            # No usable common support on this sampling grid. Supply a finite
            # low-priority fallback pose using the end-to-end directions.
            z = candidate[1]
            rot = _unit((qz[-1] - qz[0]) * (z[-1] - z[0]).conjugate())
            if abs(rot) < .99:
                rot = 1.+0.j
            t, loss = qz.mean() - rot * z.mean(), 1.e3
        results.append({"id": record["id"], "loss": float(loss),
                        "matrix": [[float(rot.real), float(-rot.imag), float(t.real)],
                                   [float(rot.imag), float(rot.real), float(t.imag)]]})
    return results
