"""Robust profile registration with staggered overlap search.

The input edges have an orientation but no shared endpoint. Parameterize
each by position along its overall direction. Search several possible
overlap offsets, then solve rigid point-to-normal registration at decreasing
smoothing scales. Cauchy weights bound the influence of localized damage.

Biases: each projected edge should be roughly a graph, with no extreme
overhangs or folds. Small interpolation gaps are treated as continuous.
Motion along straight edges is weakly identified. A high-overlap prior
favors little cropping. Scale and reflection cannot be fitted. The score
is a robust profile discrepancy, not a calibrated match probability.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

NAME = 'multiscale'
HYPOTHESIS = (
    "Searching partial overlaps before robust normal-distance refinement "
    "improves rigid pose and partner recovery on locally damaged edges."
)
GRID = [
    {"width": 0.012, "detail": 0.45},
    {"width": 0.006, "detail": 0.45},
    {"width": 0.012, "detail": 0.0},
    {"width": 0.022, "detail": 0.8},
]


def _frame(edge):
    pts = np.asarray(edge, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2 or not np.isfinite(pts).all():
        raise ValueError("Expected two or more finite points")
    # Means rather than raw end samples reduce sensitivity to noisy endpoints.
    m = max(1, len(pts) // 16)
    a, b = pts[:m].mean(axis=0), pts[-m:].mean(axis=0)
    center = (a + b) * 0.5
    direction = b - a
    length = np.linalg.norm(direction)
    if length <= 1e-12:
        raise ValueError("Edge needs a longitudinal direction")
    u, v = direction / length
    basis = np.array([[u, -v], [v, u]])
    xy = (pts - center) @ basis
    order = np.argsort(xy[:, 0], kind='stable')
    return xy[order], center, basis


def _average(z, w):
    return (z * w).sum(-1, keepdims=True) / np.maximum(w.sum(-1, keepdims=True), 1e-15)


def _rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.stack((c, -s, s, c), axis=-1).reshape(-1, 2, 2)


def _coarse(x, profile, valid, count, step, width):
    # Linearized transverse regression for each of 41 initial displacements.
    # Sampling every second point gives an inexpensive shortlist.
    idx = np.arange(0, len(x), 2)
    offsets = np.arange(-20, 21)
    dest = idx[None, :] + offsets[:, None]
    sx = x[idx][None, None, :]
    y = profile[1:, None, ::2]
    mask = valid[1:, None, ::2] & valid[0, dest.clip(0, len(x)-1)][None, :, :]
    mask &= (dest >= 0) & (dest < len(x))
    diff = profile[0, dest.clip(0, len(x)-1)][None, :, :] - y
    w = mask
    for _ in range(2):
        mx = _average(sx, w)
        x0 = sx - mx
        slope = _average(diff * x0, w) / np.maximum(_average(x0*x0, w), 1e-8)
        intercept = _average(diff, w) - slope * mx
        residual = diff - (slope*sx + intercept)
        scaled_sq = (residual / (2 * width))**2
        w = mask / (1 + scaled_sq)
    overlap = np.minimum(1., mask.sum(-1) * 2 / count)
    cost = _average(np.log1p(scaled_sq), mask)[..., 0] / np.maximum(overlap, .1)
    cost += 1000 * (overlap < .55)
    rows = np.arange(len(y))
    seeds = []
    for _ in range(3):
        best = cost.argmin(axis=1)
        seeds.append(np.stack([offsets[best] * step,
                               intercept[rows, best, 0],
                               np.arctan(slope[rows, best, 0])], axis=-1))
        cost[np.abs(np.arange(len(offsets)) - best[:, None]) <= 2] = np.inf
    return np.stack(seeds, axis=1)


def _interp(x, values, at):
    # All query lookups share the same regular grid.
    return np.interp(at, x, values)


def _fit(x, smooth, valid, state, width, scale, iterations):
    y = smooth[1:, None, :]
    gx = np.gradient(smooth[0], x[1] - x[0])
    lo, hi = x[valid[0]][[0, -1]]
    for _ in range(iterations):
        tx, ty, theta = (state[..., i, None] for i in range(3))
        c, s = np.cos(theta), np.sin(theta)
        rx, ry = c*x - s*y, s*x + c*y
        u = rx + tx
        mask = valid[1:, None, :] & (u >= lo) & (u <= hi)
        dz = ry + ty - _interp(x, smooth[0], u)
        gradient = _interp(x, gx, u)
        weight = mask / (1 + gradient**2 + (dz / width)**2)
        jac = np.stack([-gradient, np.ones_like(dz), rx + gradient*ry], axis=-1)
        weighted = jac.swapaxes(-1, -2) * weight[..., None, :]
        lhs = weighted @ jac
        # Damping stabilizes tangential drift on near-linear segments.
        lhs += 1e-3 * np.eye(3)
        step = np.linalg.solve(lhs, weighted @ dz[..., None])[..., 0]
        bounds = np.array([.022*scale, .025*scale, .09])
        state = state - np.clip(step, -bounds, bounds)
    return state


def match(edge, candidates, params):
    if not candidates:
        return []
    width_fraction = float(params.get("width", GRID[0]["width"]))
    detail = float(params.get("detail", GRID[0]["detail"]))
    if not (0 < width_fraction <= 1 and 0 <= detail <= 10):
        raise ValueError("Invalid robust width or detail weight")
    frames = [_frame(edge)] + [_frame(c["edge"][::-1]) for c in candidates]
    q = frames[0][0]
    scale = q[-1, 0] - q[0, 0]
    step = scale / 80.
    width = width_fraction * scale
    x = np.arange(-68, 69, dtype=float) * step
    bounds = np.array([xy[[0, -1], 0] for xy, _, _ in frames])
    valid = (x >= bounds[:, :1]) & (x <= bounds[:, 1:])
    count = np.maximum(1., np.maximum(valid[0].sum(), valid[1:].sum(axis=1)[:, None]))
    profile = np.stack([np.interp(x, xy[:, 0], xy[:, 1]) for xy, _, _ in frames])
    coarse = gaussian_filter1d(profile, 1.65, axis=1)
    fine = gaussian_filter1d(profile, .52, axis=1)
    state = _coarse(x, coarse, valid, count, step, width)
    state = _fit(x, coarse, valid, state, 2*width, scale, 3)
    state = _fit(x, fine, valid, state, width, scale, 4)
    tx, ty, theta = (state[..., i, None] for i in range(3))
    c, s = np.cos(theta), np.sin(theta)
    y = fine[1:, None, :]
    u, v = c*x - s*y + tx, s*x + c*y + ty
    lo, hi = x[valid[0]][[0, -1]]
    mask = valid[1:, None, :] & (u >= lo) & (u <= hi)
    normal = np.sqrt(1 + _interp(x, np.gradient(fine[0], step), u)**2)
    err = (v - _interp(x, fine[0], u)) / normal
    high = fine - coarse
    band = high[1:, None, :] - _interp(x, high[0], u)
    rms = np.sqrt(_average(np.log1p((err/width)**2) +
                           detail*np.log1p((band/width)**2), mask)[..., 0])
    overlap = mask.sum(-1) / count
    loss = width * rms / np.maximum(overlap, .1) + scale * np.maximum(0., .55-overlap)
    rows = np.arange(len(candidates))
    best = loss.argmin(axis=1)
    chosen = state[rows, best]
    # Convert the pose from tangent coordinates back into the original frames.
    _, origin, basis = frames[0]
    src_basis = np.stack([f[2] for f in frames[1:]])
    src_origins = np.stack([f[1] for f in frames[1:]])
    rotations = basis @ _rotation(chosen[:, 2]) @ src_basis.transpose(0, 2, 1)
    shifts = origin + chosen[:, :2] @ basis.T - np.einsum('bij,bj->bi', rotations, src_origins)
    matrices = np.concatenate([rotations, shifts[..., None]], axis=-1)
    return [dict(id=candidate['id'], loss=float(value), matrix=pose.tolist())
            for candidate, value, pose in zip(candidates, loss[rows, best], matrices)]
