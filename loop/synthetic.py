"""Generated open edges for a software experiment, with no measured clay data.

Every query has close distractors drawn from its own family, even when the
actual partner is absent. A partner shares the full latent profile. Siblings
share only a prototype. All candidates pass through the same imaging model.

Biases: a single-valued graph excludes overhangs, the break direction is
known, scale is exact, and the model omits lighting, perspective, thickness
and segmentation. Wear parameters and sibling frequency are design choices.
No uniqueness or archaeological prevalence follows from these simulations.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d

_T = np.linspace(0., 1., 513)
_REGIMES = ('clean', 'mixed', 'shift')


def _profile(rng, shifted):
    """Height on a unit chord. Normalize the latent profile before observation."""
    y = np.zeros_like(_T)
    if shifted:
        # Local asymmetric notches on top of a broad, curved bend.
        y += rng.normal() * np.sin(np.pi * _T)
        for width in (.20, .095, .046, .022):
            centre = rng.uniform(0, 1, (5, 1))
            span = width * rng.uniform(.45, 1.6, (5, 2))
            x = _T - centre
            tents = np.maximum(0, 1 - np.abs(x) / np.where(x < 0, span[:, :1], span[:, 1:]))
            y += (width / .20) ** .58 * (rng.normal(size=5) @ tents)
        y -= (1 - _T) * y[0] + _T * y[-1]
    else:
        # Irregular knot positions give a different set of corners at each scale.
        for count, weight in ((5, 1.), (11, .54), (23, .29), (43, .14)):
            knots = np.linspace(0., 1., count)
            knots[1:-1] += rng.uniform(-.4, .4, count - 2) / (count - 1)
            y += weight * np.interp(_T, knots, np.r_[0., rng.normal(size=count - 2), 0.])
    return y * (rng.uniform(.065, .145) / max(np.max(np.abs(y)), 1e-12))


def _pose(rng):
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]]), rng.uniform(-2., 2., 2)


def _observe(y, rng, level, shifted, count, side):
    """Sample independently, with small edge losses toward opposite interiors."""
    if level == 0:
        x = np.linspace(0., 1., count)
        points = np.column_stack((x, np.interp(x, _T, y)))
    else:
        # Independent endpoints, sample density, chip position and blur.
        crop = (.035, .075, .115)[level - 1]
        lo, hi = rng.uniform(0., crop, 2)
        steps = rng.uniform(.48, 1.52, rng.integers(69, 120))
        x = np.r_[0., np.cumsum(steps)]
        x = lo + x * ((1 - hi - lo) / x[-1])
        h = gaussian_filter1d(y, rng.uniform(.3, 1.8) * level)
        for _ in range(rng.integers(0, level + 1)):
            dx = (_T - rng.uniform(0, 1)) / rng.uniform(.014, .052)
            chip = np.maximum(0, 1 - np.abs(dx)) if shifted else np.exp(-.5 * dx**2)
            h += side * chip * level * rng.uniform(.004, .017)
        if shifted:
            # Correlated contour error approximates uneven erosion over a larger area.
            h += np.interp(_T, np.linspace(0., 1., 9), rng.normal(0., .0035 * level, 9))
        points = np.column_stack((x, np.interp(x, _T, h)))
        points += rng.normal(0., rng.uniform(.0005, .0017) * level, points.shape)
    return points


def make_panel(seed: int, n: int = 20, k: int = 20, regime: str = 'mixed'):
    """Return public queries and a private key. IDs never encode a slot or label."""
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (seed, n, k)):
        raise TypeError('seed, n and k must be integers')
    if seed < 0 or n < 2 or n % 2 or k < 2 or regime not in _REGIMES:
        raise ValueError('Use nonnegative seed, positive even n, k >= 2 and clean/mixed/shift')
    shifted = regime == 'shift'
    split = np.random.SeedSequence(seed, spawn_key=(_REGIMES.index(regime),))
    label_seed, id_seed, *cases = split.spawn(n + 2)
    labels = np.random.default_rng(label_seed)
    present = labels.permutation(n) < n // 2
    ids = np.random.default_rng(id_seed)
    used = set()

    def identifier():
        while (token := ids.bytes(16).hex()) in used:
            pass
        used.add(token)
        return token

    panel, truth = [], {}
    for keep, case in zip(present, cases):
        family, surfaces, observations, poses, order = map(np.random.default_rng, case.spawn(5))
        level = 0 if regime == 'clean' else int(family.choice([1, 2, 3], p=[.3, .45, .25]))
        count = int(family.integers(70, 121))
        side = family.choice([-1., 1.])
        # All siblings, including the query, are exchangeable around one prototype.
        prototype = _profile(family, shifted)
        spread = family.uniform(.11, .46)
        shared = np.sqrt(1 - spread**2) * prototype
        latent = shared + spread * _profile(family, shifted)
        # Choose the potential positive slot even on absent trials. Sample a
        # complete decoy pool before replacing it, preserving nuisance draws.
        slots = order.permutation(k)
        slot = int(slots[0]) if keep else None
        # Keep the total number of same-prototype candidates fixed in both
        # conditions. When no mate exists, the reserved slot holds a sibling.
        siblings = set(slots[:1 + min(k - 1, max(1, k // 5))])

        def view(profile, reverse):
            pts = _observe(profile, observations, level, shifted, count, -side if reverse else side)
            rot, offset = _pose(poses)
            pts = (pts[::-1] if reverse else pts) @ rot.T + offset
            return {'id': identifier(), 'edge': pts.tolist()}, rot, offset

        query, qr, qt = view(latent, False)
        query['candidates'] = []
        partner = matrix = None
        for j in range(k):
            decoy = _profile(surfaces, shifted)
            if j in siblings:
                decoy = shared + spread * decoy
            candidate, cr, ct = view(latent if j == slot else decoy, True)
            query['candidates'].append(candidate)
            if j == slot:
                partner = candidate['id']
                rot = qr @ cr.T
                matrix = np.column_stack((rot, qt - rot @ ct)).tolist()
        panel.append(query)
        truth[query['id']] = dict(partner=partner, matrix=matrix,
                                  severity=('exact', 'mild', 'moderate', 'heavy')[level])
    return panel, truth
