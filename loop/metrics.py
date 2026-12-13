"""Strict descriptive scoring for synthetic fracture retrieval.

Malformed benchmark inputs raise ValueError. A missing, timed-out or malformed
individual prediction is a failed decision, including on no-partner queries.
Top five is a review metric on valid rankings, independent of acceptance.
A pose is scored only for an accepted correct partner. The tolerance is in
synthetic edge units and does not establish a physical join.
"""
import math

POSE_LIMIT = 0.02
RIGID_ATOL = 1e-6


def _identifier(x):
    return type(x) is str and x != '' and x == x.strip()


def _finite(x):
    if type(x) not in (float, int):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _rigid(matrix):
    if (type(matrix) is not list or len(matrix) != 2
            or any(type(row) is not list or len(row) != 3
                   or not all(_finite(v) for v in row) for row in matrix)):
        return False
    (a, b, _), (d, e, _) = matrix
    if max(abs(a), abs(b), abs(d), abs(e)) > 1 + RIGID_ATOL:
        return False
    # Require an orthonormal linear part and determinant +1.
    return (abs(a*a + d*d - 1.0) <= RIGID_ATOL
            and abs(b*b + e*e - 1.0) <= RIGID_ATOL
            and abs(a*b + d*e) <= RIGID_ATOL
            and abs(a*e - b*d - 1.0) <= RIGID_ATOL)


def _edge(points):
    return (type(points) is list and len(points) >= 2
            and all(type(pt) is list and len(pt) == 2 and _finite(pt[0])
                    and _finite(pt[1]) for pt in points)
            and any(pt != points[0] for pt in points[1:]))


def _pose_ok(edge, estimated, target):
    # Evaluate (estimated - target) @ [x, y, 1] for every candidate point.
    # Hypot across residuals avoids overflow while taking the Euclidean RMS.
    (a,b,c),(d,e,f) = [[float(i)-float(j) for i,j in zip(left,right)]
                       for left,right in zip(estimated,target)]
    residuals = [math.hypot(a*x + b*y + c, d*x + e*y + f) for x,y in edge]
    rms = math.hypot(*residuals) / math.sqrt(len(edge))
    # Allow only last-bit subtraction error at the inclusive synthetic cutoff.
    return rms <= POSE_LIMIT or math.isclose(rms, POSE_LIMIT, rel_tol=0.0, abs_tol=1e-15)


def _validate_query(q, label):
    qid = q['id']
    if not _edge(q.get('edge')):
        raise ValueError(f'Invalid query edge for {qid}')
    candidates = q.get('candidates')
    if type(candidates) is not list or len(candidates) < 2:
        raise ValueError(f'Invalid candidate pool for {qid}')
    pool = {}
    for item in candidates:
        if type(item) is not dict or not _identifier(item.get('id')):
            raise ValueError(f'Invalid candidate ID for {qid}')
        cid = item['id']
        if cid == qid or cid in pool or not _edge(item.get('edge')):
            raise ValueError(f'Invalid candidate edge, duplicate or self for {qid}')
        pool[cid] = item['edge']
    if type(label) is not dict or not {'partner', 'matrix'} <= label.keys():
        raise ValueError(f'Missing truth fields for {qid}')
    partner = label['partner']
    if partner is None:
        if label['matrix'] is not None:
            raise ValueError(f'Unexpected pose on negative query {qid}')
    elif not _identifier(partner) or partner not in pool or not _rigid(label['matrix']):
        raise ValueError(f'Invalid true partner or pose for {qid}')
    return pool


def _decision(pred, pool):
    if type(pred) is not dict or type(pred.get('decision')) is not str:
        return 'invalid'
    action = pred['decision']
    if action == 'timeout':
        return action
    rank = pred.get('rank')
    if (action not in ('accept', 'abstain') or type(rank) is not list
            or len(rank) != len(pool) or not all(_identifier(i) for i in rank)
            or set(rank) != pool.keys() or 'matrix' not in pred):
        return 'invalid'
    matrix = pred['matrix']
    if not (action == 'abstain' and matrix is None) and not _rigid(matrix):
        return 'invalid'
    return action


def evaluate(queries, truth, predictions):
    """Return counts and signed mean utility. Keys may be omitted only in predictions."""
    if (type(queries) is not list or not queries
            or not all(type(q) is dict and _identifier(q.get('id')) for q in queries)):
        raise ValueError('Expected nonempty list of queries with string IDs')
    keys = {q['id'] for q in queries}
    if len(keys) != len(queries) or type(truth) is not dict or keys != truth.keys():
        raise ValueError('Duplicate query IDs or different truth keys')
    if type(predictions) is not dict or not predictions.keys() <= keys:
        raise ValueError('Unexpected prediction keys or malformed submission')
    counts = dict.fromkeys(('matched unmatched correct wrong_partner false_join '
                            'correct_absent abstain failures top5 pose_correct '
                            'accepted missed timeout invalid missing '
                            'failed_matched failed_unmatched').split(), 0)
    for q in queries:
        qid = q['id']
        label = truth[qid]
        pool = _validate_query(q, label)
        partner = label['partner']
        positive = partner is not None
        counts['matched' if positive else 'unmatched'] += 1
        pred = predictions.get(qid)
        action = _decision(pred, pool) if qid in predictions else 'missing'
        if action not in ('accept', 'abstain'):
            counts[action] += 1
            counts['failures'] += 1
            counts['failed_matched' if positive else 'failed_unmatched'] += 1
            continue
        rank = pred['rank']
        if positive and partner in rank[:5]:
            counts['top5'] += 1
        if action == 'abstain':
            counts['abstain'] += 1
            counts['missed' if positive else 'correct_absent'] += 1
            continue
        counts['accepted'] += 1
        if not positive:
            counts['false_join'] += 1
        elif rank[0] != partner:
            counts['wrong_partner'] += 1
        else:
            counts['correct'] += 1
            if _pose_ok(pool[partner], pred['matrix'], label['matrix']):
                counts['pose_correct'] += 1
    counts['utility'] = (counts['correct'] + counts['correct_absent']
                         - counts['wrong_partner'] - counts['false_join']
                         - counts['failures']) / len(queries)
    return counts
