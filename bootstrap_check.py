"""Second implementation of the frozen VIPER bootstrap, run after preparing local inputs.

Inputs are the S3 directory and a local NPZ of draws. Only pair-level differences
and two replicate-level means leave the verifier, in a fresh temporary NPZ.
The selection pass has no access to the reference. Each B list is encoded by
a fixed score order, two offsets bracketing the cutoff tier and a tie probability.
"""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import csv
import os
import sys

import numpy as np

B = 20_000
MAIN = "screeningLowP"


def check(ok, reason):
    if not np.all(ok):
        raise RuntimeError("Bootstrap verification failed: " + reason)


def close(x, y, reason):
    check(np.abs(x - y) <= 1e-8, reason)


def storage(s3, source, target):
    repo = Path(__file__).resolve().parent
    base = Path(os.environ["TMPDIR"]).resolve(strict=True)
    check(not base.is_relative_to(repo), "temporary files belong outside the repository")
    for p in (s3, source, target.parent):
        check(p.resolve(strict=True).is_relative_to(base), "scratch path")
    check(os.access(target.parent, os.W_OK) and not os.path.lexists(target), "fresh destination")


def read_masked(s3):
    with (s3 / "private/eligibility.csv").open(newline="") as f:
        cases = sorted(int(r["case_key"]) for r in csv.DictReader(f) if r["arm"] == MAIN)
    check(len(set(cases)) == len(cases) == 418, "eligible cases")
    lookup = {k: n for n, k in enumerate(cases)}
    reads = defaultdict(dict)
    with (s3 / "private/decisions.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] != MAIN:
                continue
            key = int(row["reader_panel"]), row["reader_key"]
            pos = lookup[int(row["case_key"])]
            code, score = int(row["recall_source"]), int(row["score"])
            check(pos not in reads[key] and code in (1, 2) and 0 <= score <= 201
                  and (score > 100) == (code == 1), "decision fields")
            # Only negative scores enter the ranking.
            reads[key][pos] = None if code == 1 else score
    readers = sorted(reads)
    check(len(readers) == len({r for _, r in readers}) == 20 and
          sum(map(len, reads.values())) == 3454, "primary readers and reads")
    return cases, readers, reads


@dataclass(frozen=True)
class Lists:
    shared: np.ndarray
    first: np.ndarray
    extra: np.ndarray
    order: np.ndarray
    left: np.ndarray
    right: np.ndarray
    fraction: np.ndarray


def prefix(w, pos):
    # Counts in the first t positions for t = 0,...,len(pos).
    result = np.zeros((len(w), len(pos) + 1), dtype=np.int32)
    np.cumsum(w[:, pos], axis=1, dtype=np.int32, out=result[:, 1:])
    return result


def choose(w, i, j):
    shared = np.array(sorted(i.keys() & j.keys()), dtype=int)
    check(len(shared) > 0, "empty intersection")
    check(w[:, shared].sum(axis=1) == len(shared), "intersection size")
    f = np.array([i[k] is None for k in shared])
    s = np.array([j[k] for k in shared], dtype=bool)
    first, extra = shared[f], shared[~f & s]
    k = w[:, extra].sum(axis=1, dtype=np.int32)
    order = np.array(sorted(shared[~f], key=i.get, reverse=True), dtype=int)
    limits = prefix(w, order)
    check((k >= 0) & (k <= limits[:, -1]), "candidate count")
    # Find the first individual whose cumulative weight reaches k. The
    # boundaries move out to include that entire score tier, even zero weights.
    if len(order):
        score = np.array([-i[t] for t in order])
        cut = (limits[:, 1:] < k[:, None]).sum(axis=1, dtype=np.int32)
        left = np.searchsorted(score, score[cut], side="left")
        right = np.searchsorted(score, score[cut], side="right")
        left[k == 0] = right[k == 0] = 0
    else:
        left = right = np.zeros(len(w), dtype=int)
    row = np.arange(len(w))
    above = limits[row, left]
    m = limits[row, right] - above
    r = k - above
    check((0 <= r) & (r <= m) & ((k == 0) | (r > 0)), "tie slots")
    prob = np.divide(r, m, out=np.zeros(len(w)), where=m > 0)
    check((0 <= prob) & (prob <= 1), "tie weights")
    close(above + prob * m, k, "matched capacity")
    for field in (shared, first, extra, order, left, right, prob):
        field.flags.writeable = False
    return Lists(shared, first, extra, order, left, right, prob)


def lock_lists(w, readers, reads):
    flags = {key: {k: v is None for k, v in book.items()} for key, book in reads.items()}
    plans = {}
    for panel in range(1, 5):
        group = [key for key in readers if key[0] == panel]
        check(len(group) == 5, "panel size")
        for i, j in permutations(group, 2):
            plan = choose(w, reads[i], flags[j])
            final_a = set(plan.first) | set(plan.extra)
            check(final_a == {k for k in plan.shared if reads[i][k] is None or reads[j][k] is None},
                  "union of binary recalls")
            if (j, i) in plans:
                rev = plans[j, i]
                check(final_a == set(rev.first) | set(rev.extra)
                      and np.array_equal(plan.shared, rev.shared), "role reversal")
            plans[i, j] = plan
    check(len(plans) == 80, "number of pairs")
    return plans

def verify_draws(s3, cases, readers, reads, w, u):
    # The first reference access occurs after all selections are fixed.
    with (s3 / "private/reference.csv").open(newline="") as f:
        labels = {int(r["case_key"]): int(r["cancer455"]) for r in csv.DictReader(f)}
    y = np.array([labels[k] for k in cases])
    check(np.isin(y, (0, 1)).all() and y.sum() == 72, "primary reference")
    strata = defaultdict(list)
    for n, status in enumerate(y):
        pattern = tuple(key for key in readers if n in reads[key])
        strata[status, pattern].append(n)
    check(len(strata) == 17 and sum(len(g) == 1 for g in strata.values()) == 3, "strata")
    rng = np.random.default_rng(np.random.PCG64(20261230))
    for key in sorted(strata):
        columns = strata[key]
        n = len(columns)
        counts = rng.multinomial(n, [1 / n] * n, size=B)
        check(np.array_equal(w[:, columns], counts), "case RNG stream")
        check(w[:, columns].sum(axis=1) == n, "stratum size")
    rng = np.random.default_rng(np.random.PCG64(20261231))
    check(np.array_equal(u, rng.exponential(scale=1, size=(B, len(readers)))), "reader RNG stream")
    return y


def totals(w, plan, include):
    # Apply the two previously fixed lists, separately in each reference class.
    def count(pos):
        return w[:, pos[include[pos]]].sum(axis=1)

    f = count(plan.first)
    a = count(plan.extra)
    positions = np.flatnonzero(include[plan.order])
    cumulative = prefix(w, plan.order[positions])
    row = np.arange(len(w))
    lo = cumulative[row, np.searchsorted(positions, plan.left)]
    hi = cumulative[row, np.searchsorted(positions, plan.right)]
    b = lo + (hi - lo) * plan.fraction
    n = count(plan.shared)
    check((f + a <= n) & (f + b <= n + 1e-8), "recall totals")
    return f, a, b


def evaluate(w, u, readers, plans, y):
    d = np.empty((B, len(plans)))
    joint = np.zeros(B)
    cases = y == 1
    columns = defaultdict(list)
    for col, ((i, j), plan) in enumerate(sorted(plans.items())):
        denom = int(y[plan.shared].sum())
        check(denom > 0, "unestimable pair")
        check(w[:, plan.shared[cases[plan.shared]]].sum(axis=1) == denom, "cancer denominator")
        f, a, b = totals(w, plan, cases)
        _, a0, b0 = totals(w, plan, ~cases)
        close(a - b, -(a0 - b0), "cancer versus noncancer balance")
        d[:, col] = (f + a) * 100 / denom - (f + b) * 100 / denom
        close(d[:, col], 100 * (a - b) / denom, "difference of total rates")
        columns[i[0]].append((col, readers.index(i), readers.index(j)))
    check(np.isfinite(d).all() and np.max(np.abs(d)) <= 100 + 1e-8, "pair differences")
    for entries in columns.values():
        cols, one, two = zip(*entries)
        mass = u[:, one] * u[:, two]
        group_sum = mass.sum(axis=1)
        check(group_sum > 0, "zero reader mass")
        normalized = mass / group_sum[:, None]
        close(normalized.sum(axis=1) * len(entries), len(entries), "normalized panel weights")
        joint += len(entries) * (normalized * d[:, cols]).sum(axis=1)
    return d, d.mean(axis=1), joint / len(plans)


def main(s3, source, target):
    os.umask(0o077)
    storage(s3, source, target)
    check(sys.version_info[:2] == (3, 12) and np.__version__ == "2.5.4", "software versions")
    cases, readers, reads = read_masked(s3)
    with np.load(source, allow_pickle=False) as data:
        check(np.array_equal(data["case_keys"], cases), "case ordering")
        check(np.array_equal(data["reader_keys"], [r for _, r in readers]), "reader ordering")
        w, u = data["weights"], data["reader_weights"]
    check(w.shape == (B, 418) and w.dtype.kind in "iu" and w.min() >= 0 and w.max() <= 418,
          "case draws")
    check(u.shape == (B, 20) and u.dtype == np.float64 and np.isfinite(u).all() and u.min() >= 0,
          "reader draws")
    w.flags.writeable = u.flags.writeable = False
    plans = lock_lists(w, readers, reads)
    y = verify_draws(s3, cases, readers, reads, w, u)
    d, delta, joint = evaluate(w, u, readers, plans, y)
    storage(s3, source, target)
    with target.open("xb") as out:
        np.savez(out, d=d, delta=delta, joint=joint)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
