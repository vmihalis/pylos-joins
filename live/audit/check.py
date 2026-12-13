"""Read only the six pilot metadata/code files. No benchmark imports or image access."""
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "pilot"
SIZES = {"P": 10, "E": 24}
LETTERS = "ABCD"
VALID = set(LETTERS + "N")
# Taken from the photo_cases assignment. This is not independent catalogue evidence.
REFERENCE = {"T1": (1, 809), "T2": (1, 809), "An657": (2, 146),
             "Es727": (2, 416), "Un718": (2, 366)}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique_pairs(pairs):
    result = dict(pairs)
    check(len(pairs) == len(result), "duplicate JSON field")
    return result


def read(name):
    return json.loads((BASE / name).read_bytes(), object_pairs_hook=unique_pairs)


def digest(name):
    return hashlib.sha256((BASE / name).read_bytes()).hexdigest()


def decide(trial, scores):
    check(len(scores) == 4, trial)
    if trial.startswith("E"):
        best, second = sorted(scores)[:2]
        if second <= 0 or best > 3 or best > 0.78 * second:
            return "N"
        return LETTERS[scores.index(best)]
    counts = [item[0] for item in scores]
    best, second = sorted(counts, reverse=True)[:2]
    i = counts.index(best)
    _, query, plate = scores[i]
    if best < 8 or best - second < 2 or query < 0.02 or plate < 0.05:
        return "N"
    return LETTERS[i]


def category(target, guess):
    if guess not in VALID:
        return "invalid"
    if target == "N":
        return "correct_negative" if guess == target else "accepted_negative"
    if guess == "N":
        return "rejected_positive"
    return "correct_positive" if guess == target else "wrong_positive"


def report(name, ids, gold, pred):
    print(name, "targets", dict(Counter(gold[i] for i in ids)))
    hits = {}
    fields = ("correct_positive", "rejected_positive", "wrong_positive",
              "accepted_negative", "correct_negative", "invalid")
    for arm, values in pred.items():
        counts = Counter(category(gold[i], values.get(i)) for i in ids)
        hits[arm] = {i for i in ids if values.get(i) == gold[i]}
        print(arm, len(hits[arm]), "/", len(ids), {f: counts[f] for f in fields})
    for a, b in combinations(pred, 2):
        x, y = hits[a], hits[b]
        print(a, b, "first only", sorted(x-y), "second only", sorted(y-x),
              "both correct", len(x & y), "both wrong", len(set(ids) - x - y),
              "different answers", sum(pred[a].get(i) != pred[b].get(i) for i in ids))


def main():
    lock = read("lock.json")["sha256"]
    for name in ("PLAN.md", "bench.py", "keys.json", "opencv.json"):
        check(digest(name) == lock[name], "checksum mismatch " + name)
        print("SHA-256 matched", name)
    for name in ("lock.json", "answers.json"):
        print("observed SHA-256 only", name, digest(name))
    keys, cv, replies = map(read, ("keys.json", "opencv.json", "answers.json"))
    groups = {p: [f"{p}{j:02}" for j in range(1, n+1)] for p, n in SIZES.items()}
    expected = set(groups["P"] + groups["E"])
    check(set(keys) == expected and set(cv) == expected, "unexpected trial IDs")
    gold = {i: row["target"] for i, row in keys.items()}
    check(set(gold.values()) <= VALID, "invalid target")
    pred = {"OpenCV": {}, "pixels": {}, "assisted": {}}
    for i in expected:
        check(len(set(keys[i]["pixels"])) == len(keys[i]["pixels"]) == 5, i)
        pred["OpenCV"][i] = cv[i].get("pick")
        check(decide(i, cv[i]["stats"]) == pred["OpenCV"][i], "CV inconsistency " + i)
    for p, ids in groups.items():
        check(sum(gold[i] == "N" for i in ids) == len(ids)//2, "class imbalance")
        for arm in ("pixels", "assisted"):
            seq = replies.get(arm, {}).get(p, "")
            if not isinstance(seq, str):
                seq = ""
            if len(seq) != len(ids):
                print("WARNING ambiguous positional alignment", arm, p, len(seq))
            for j, i in enumerate(ids):
                pred[arm][i] = seq[j] if j < len(seq) else None
        report(p, ids, gold, pred)

    queries, refs, exposures = {}, {}, Counter()
    for i in groups["P"]:
        row = keys[i]
        q = row["context"]["query"]
        gallery = list(map(tuple, row["context"]["catalogue"]))
        check(len(set(gallery)) == len(gallery) == 4, i)
        target = REFERENCE[q]
        label = LETTERS[gallery.index(target)] if target in gallery else "N"
        check(gold[i] == label, "wrong catalogue index " + i)
        qhash, *candidates = row["pixels"]
        check(queries.setdefault(q, qhash) == qhash, i)
        for ref, value in zip(gallery, candidates):
            check(refs.setdefault(ref, value) == value, i)
        exposures[q, label == "N"] += 1
    check(all(exposures[q, b] == 1 for q in REFERENCE for b in (True, False)), "reuse")
    print("P distinct query, target, candidate counts", len(set(queries.values())),
          len(set(REFERENCE.values())), len(set(refs.values())))
    edge = groups["E"]
    print("E unique query IDs and unique tile digests",
          len({keys[i]["context"]["query"] for i in edge}),
          len({h for i in edge for h in keys[i]["pixels"]}))
    for regime in ("mixed", "shift"):
        ids = [i for i in edge if keys[i]["context"]["regime"] == regime]
        report(regime, ids, gold, pred)


if __name__ == "__main__":
    main()
