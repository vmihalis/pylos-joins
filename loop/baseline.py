"""Fixed endpoint baseline for oppositely traversed open 2D curves.

Resample each edge at equal fractions of its own length. This establishes
correspondences only, and does not rescale the coordinates. Smooth on the
uniform grid if requested, then recompute the arc lengths on that centerline.
Fit a single rigid pose for each pair by ordinary least squares.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

NAME = "baseline"
HYPOTHESIS = (
    "Mild Gaussian smoothing before the final arc-length fit improves "
    "partner recovery over unsmoothed fixed-endpoint Procrustes on noisy curves."
)
# Standard deviations measured in steps on the 128-point uniform arc grid.
GRID = [{"sigma": x} for x in (1.5, 0.0, 0.75, 3.0)]


def _sample(points, grid):
    """Linearly interpolate at normalized arc lengths, skipping zero steps."""
    delta = np.diff(points, axis=0)
    lengths = np.concatenate(([0.0], np.cumsum(np.hypot(delta[:, 0], delta[:, 1]))))
    if not np.isfinite(lengths[-1]) or lengths[-1] == 0:
        raise ValueError("edge must have finite nonzero arc length")
    if np.any(np.diff(lengths) == 0):
        keep = np.r_[True, np.diff(lengths) > 0]
        points, lengths = points[keep], lengths[keep]
    target = grid * lengths[-1]
    return np.column_stack([np.interp(target, lengths, axis) for axis in points.T])


def _prepare(edge, reverse, grid):
    points = np.asarray(edge, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("expected at least two finite XY samples")
    return _sample(points[::-1] if reverse else points, grid)


def match(edge, candidates, params):
    """Return proper rigid transforms from each candidate into query space.

    Loss is RMS Euclidean error in the original units. There is no fit for
    reflection, scale, local warping or partial overlap. The returned matrix
    operates on column vectors [x, y, 1] in the original candidate frame.
    """
    if not candidates:
        return []
    sigma = float(params.get("sigma", GRID[0]["sigma"]))
    if not np.isfinite(sigma) or not 0 <= sigma <= 32:
        raise ValueError("sigma must be finite and between 0 and 32 grid steps")
    grid = np.linspace(0.0, 1.0, 128)
    curves = np.stack([_prepare(edge, False, grid)] +
                      [_prepare(c["edge"], True, grid) for c in candidates])
    if sigma:
        # Odd point reflection extends linear trends and anchors both endpoints.
        pad = int(4.0 * sigma + 0.5)
        extended = np.pad(curves, ((0, 0), (pad, pad), (0, 0)),
                          mode="reflect", reflect_type="odd")
        smooth = gaussian_filter1d(extended, sigma, axis=1, radius=pad)
        curves = np.stack([_sample(v[pad:pad + grid.size], grid) for v in smooth])

    # For centered source P and target Q, maximize <RP, Q> over rotations.
    # The optimal angle is atan2(sum(P x Q), sum(P . Q)). In the degenerate
    # zero-correlation case choose identity; every rotation is equally good.
    means = curves.mean(axis=1)
    centered = curves - means[:, None, :]
    q, p = centered[0], centered[1:]
    dot = np.einsum('bij,ij->b', p, q)
    cross = (p[:, :, 0] * q[:, 1] - p[:, :, 1] * q[:, 0]).sum(axis=1)
    size = np.hypot(dot, cross)
    cos = np.divide(dot, size, out=np.ones_like(dot), where=size > 0)
    sin = np.divide(cross, size, out=np.zeros_like(cross), where=size > 0)
    rotations = np.stack([cos, -sin, sin, cos], axis=1).reshape(-1, 2, 2)
    shifts = means[0] - np.einsum('bij,bj->bi', rotations, means[1:])
    matrices = np.concatenate((rotations, shifts[:, :, None]), axis=2)
    residual = p @ rotations.transpose(0, 2, 1) - q
    loss = np.sqrt(np.mean(np.sum(residual ** 2, axis=2), axis=1))
    return [{"id": candidate["id"], "loss": float(score), "matrix": pose.tolist()}
            for candidate, score, pose in zip(candidates, loss, matrices)]
