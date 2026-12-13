"""Recount the published decisions and validate saved aggregates, without images."""
import csv
import json
import hashlib
import itertools
import math
from pathlib import Path
from live.pilot import score, rescore

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / 'live'


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((LIVE / name).read_text())


def regional(rows, n):
    photos = {
        'Todd28178236870.jpg', 'Frank54434528289_b.jpg', 'Frank54434585698_b.jpg',
        'Z191136_3840.jpg', 'Clutario_2008_case_1280_v2.jpg',
        'HerrGutmannsWiki_2025_case_1280.jpg',
    }
    expected = set(itertools.product(range(n), photos))
    flags, maximum = 0, 0
    for idx, name, box, c, m, p, q in rows:
        check((idx, name) in expected, 'duplicate or unknown plate and photo')
        expected.remove((idx, name))
        left, top, right, bottom = json.loads(box)
        check(0 <= left < right and 0 <= top < bottom, 'invalid window')
        check(0 <= c <= m and all(math.isfinite(x) and 0 <= x <= 1 for x in (p, q)), 'bad score')
        maximum = max(maximum, c)
        flags += c >= 12 and p >= .05 and q >= .02
    check(not expected, 'missing plate and photo')
    return flags, maximum


def main():
    check(__debug__, 'Use standard Python without -O so the original checks run.')
    for title, method in [('original', score), ('reordered', rescore)]:
        report = method.report()
        check(report == method.load('result'), title + ' changed')
        for task in ('P', 'E'):
            totals = report[task]['totals']
            print(title, task, {m: (t['correct'], t['false_accept']) for m, t in totals.items()})
    with (ROOT / 'research/scans/plates.csv').open() as f:
        plates = list(csv.DictReader(f))
    n = len(plates)
    check(n == len({(p['volume'], p['xref']) for p in plates}) == 1156, 'catalogue index')
    saved = read('recovery/revision.json')
    check(sorted(saved['done']) == [[i] for i in range(n)], 'plate coverage')
    flags, maximum = regional(saved['scores'], n)
    check((flags, maximum) == (0, 5), 'direct screen changed')
    summary = read('revision-snapshot.json')
    check(len(saved['scores']) == summary['source_pairs'] and
          summary['comparisons'] == n * 6 * (9 + 25) and flags == summary['review_count'], 'summary')
    print('Display windows', summary['comparisons'], 'maximum inliers', maximum, 'flags', flags)
    pairs = read('recovery/pairs.json')
    check(sorted((i, size) for i, size, _ in pairs['batches']) ==
          [(i, n - i - 1) for i in range(n - 1)], 'pair coverage')
    check(not pairs['hits'] and read('pair-snapshot.json')['pairs'] == n*(n-1)//2, 'pair screen')
    bridge = read('bridge-results.json')
    rows = bridge['results']
    combos = {(r['group'], r['ref'], r['edge']) for r in rows}
    hits = [r for r in rows if r['candidate']]
    check(len(combos) == len(rows) == 84 and len(hits) == 5 and
          len({(r['group'], r['ref']) for r in hits}) == 3, 'bridge coverage')
    cases = read('control-recall.json')
    check(len(cases) == len(bridge['controls']) == 3, 'control count')
    for case, record in zip(cases, bridge['controls']):
        x, y, u, v = case['box']
        key = case['source'], case['intermediate']
        inside = [r['edge'] for r in hits if (r['group'], r['ref']) == key
                  and x <= r['display_center'][0] < u and y <= r['display_center'][1] < v]
        check(record == dict(group=key[0], ref=key[1], inside_at=inside, hit=bool(inside)), 'control outcome')
    check(sum(c['hit'] for c in bridge['controls']) == 2, 'control count changed')
    for file, digest in [('geometry/front_lock.json','cdf5a68d7af3b57b92d585278a841a74cfac1074e2650b4c3414266b638b0d90'),
                         ('geometry/sensitivity.csv','78b34d74db6ca36978cf939b01fe267d1296f649ff38e5698935aac02cd4b807')]:
        check(hashlib.sha256((LIVE / file).read_bytes()).hexdigest() == digest, file)
    print('Close-up controls recovered 2/3. Saved decisions and aggregates verified.')


if __name__ == '__main__':
    main()
