"""Local development fixtures only. Never construct an evaluation panel."""
import json

import numpy as np
import pytest

from loop.synthetic import make_panel


@pytest.mark.parametrize('regime', ['clean', 'mixed'])
def test_reproducibility_and_schema(regime):
    args = dict(n=8, k=6, regime=regime)
    panel, truth = make_panel(418271, **args)
    assert (panel, truth) == make_panel(418271, **args)
    assert (panel, truth) != make_panel(418272, **args)
    assert json.loads(json.dumps([panel, truth], allow_nan=False)) == [panel, truth]
    assert len(panel) == len(truth) == 8
    assert sum(t['partner'] is not None for t in truth.values()) == 4
    seen = set()
    for q in panel:
        assert set(q) == {'id', 'edge', 'candidates'} and len(q['candidates']) == 6
        assert all(set(c) == {'id', 'edge'} for c in q['candidates'])
        for item in [q, *q['candidates']]:
            assert item['id'] not in seen and isinstance(item['id'], str)
            seen.add(item['id'])
            edge = np.asarray(item['edge'])
            assert 70 <= len(edge) <= 120 and edge.shape[1:] == (2,)
        t = truth[q['id']]
        assert set(t) == {'partner', 'matrix', 'severity'}
        if t['partner'] is None:
            assert t['matrix'] is None
            continue
        assert t['partner'] in {c['id'] for c in q['candidates']}
        m = np.array(t['matrix'])
        assert m.shape == (2, 3)
        assert np.allclose(m[:, :2].T @ m[:, :2], np.eye(2))
        assert np.isclose(np.linalg.det(m[:, :2]), 1.)


def test_exact_unique_reverse_fit_and_no_length_hint():
    panel, truth = make_panel(640935, n=6, k=9, regime='clean')
    for q in panel:
        a = np.array(q['edge'])
        t = truth[q['id']]
        for c in q['candidates']:
            b = np.array(c['edge'])[::-1]
            assert b.shape == a.shape
            if c['id'] == t['partner']:
                m = np.array(t['matrix'])
                fit = b @ m[:, :2].T + m[:, 2]
                np.testing.assert_allclose(fit, a, atol=1e-12, rtol=0)
                assert not np.allclose(fit[::-1], a)
            else:
                # A differing distance sequence rules out exact rigid congruence.
                d1 = np.linalg.norm(np.diff(a, axis=0), axis=1)
                d2 = np.linalg.norm(np.diff(b, axis=0), axis=1)
                assert not np.allclose(d1, d2)


def test_query_draws_independent_of_pool_size_and_global_state():
    np_state = np.random.get_state()
    small, keys = make_panel(557983, n=10, k=3)
    large, extra = make_panel(557983, n=10, k=11)
    for a, b in zip(small, large):
        assert a['edge'] == b['edge']
        ta, tb = keys[a['id']], extra[b['id']]
        assert ta['severity'] == tb['severity']
        assert (ta['partner'] is None) == (tb['partner'] is None)
        assert [len(x['edge']) for x in a['candidates']] == [len(x['edge']) for x in b['candidates'][:3]]
    for before, after in zip(np_state, np.random.get_state()):
        np.testing.assert_equal(before, after)


def test_mixed_true_partners_are_independently_sampled():
    panel, truth = make_panel(248391, n=12, k=7)
    counts = []
    for q in panel:
        t = truth[q['id']]
        if t['partner'] is None:
            continue
        c = next(c for c in q['candidates'] if c['id'] == t['partner'])
        counts.append(len(q['edge']) != len(c['edge']))
        m = np.array(t['matrix'])
        paired = np.asarray(c['edge'])[[-1, 0]] @ m[:, :2].T + m[:, 2]
        errors = np.linalg.norm(paired - np.asarray(q['edge'])[[0, -1]], axis=1)
        assert np.all(errors > 1e-8) and np.all(errors < .35)
    assert any(counts)


@pytest.mark.parametrize('kwargs', [{'seed': -1}, {'n': 3}, {'n': 0}, {'k': 1}, {'regime': 'oops'},
                                    {'n': True}, {'k': 2.1}])
def test_invalid_arguments(kwargs):
    with pytest.raises((ValueError, TypeError)):
        make_panel(**{'seed': 44586, **kwargs})
