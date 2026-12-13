"""Stress panels derived from loop.synthetic. Same physical limitations.

Change only the damage mixture and distribution of the number of close
competitors. Both are drawn independently of the availability of the mate.
"""
import numpy as np
from loop.synthetic import _REGIMES, _profile, _observe, _pose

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
        level = 0 if regime == 'clean' else int(family.choice([1, 2, 3], p=[.2, .3, .50]))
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
        siblings = set(slots[:int(family.integers(2,min(k,9)+1))])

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
