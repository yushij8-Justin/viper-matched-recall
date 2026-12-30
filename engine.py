"""VIPER S4. Original decisions and stratified frequency-weighted list construction."""
import csv
import hashlib
import itertools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

ARM = 'screeningLowP'
OTHER = ('screeningMedP', 'screeningHighP', 'challengeMedP', 'challengeHighP')
B = 20000
CASE_SEED, READER_SEED = 20261230, 20261231
Z = 1.959963984540054
TOL = 1e-8


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def close(x, y, label):
    require(np.allclose(x, y, atol=TOL, rtol=0, equal_nan=False), label)


def rows(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def keys(pairs):
    return {int(k) for p in pairs for k in p.ids}


def readers(pairs):
    return {i for p in pairs for i in (p.i, p.j)}


def ratio(n, d):
    return 100 * n / d if d else None


@dataclass(frozen=True)
class Pair:
    panel: int
    i: str
    j: str
    ids: np.ndarray
    f: np.ndarray
    a: np.ndarray
    score: np.ndarray
    b: np.ndarray
    boundary: np.ndarray
    r: int

    @property
    def key(self):
        return self.panel, self.i, self.j


def select(panel, i, j, ids, first, second, score):
    """No reference input. Only negative-side scores are retained for ranking."""
    f = np.asarray(first, bool)
    a = ~f & np.asarray(second, bool)
    s = np.where(f, -1, score).astype(np.int16)
    require(np.all((0 <= s[~f]) & (s[~f] <= 100)), 'negative score invalid')
    k = int(a.sum())
    b = np.zeros(f.size)
    boundary = np.zeros(f.size, bool)
    r = 0
    if k:
        threshold = np.partition(s[~f], -k)[-k]
        boundary = s == threshold
        b[s > threshold] = 1
        r = k - int(b.sum())
        require(0 < r <= boundary.sum(), 'boundary slots')
        b[boundary] = r / int(boundary.sum())
    require(np.array_equal(a | f, f | second), 'union')
    require(not b[f].any() and np.all((0 <= b) & (b <= 1)), 'invalid B')
    close(b.sum(), k, 'unmatched K')
    for v in (ids, f, a, s, b, boundary):
        v.setflags(write=False)
    return Pair(panel, i, j, ids, f, a, s, b, boundary, r)


def lock_lists(folder):
    usable = defaultdict(set)
    for x in rows(folder/'eligibility.csv'):
        usable[x['arm']].add(int(x['case_key']))
    books = defaultdict(lambda: defaultdict(dict))
    for x in rows(folder/'decisions.csv'):
        arm, panel = x['arm'], int(x['reader_panel'])
        reader, case = x['reader_key'], int(x['case_key'])
        if case not in usable[arm]:
            continue
        yes = int(x['recall_source']) == 1
        score = int(x['score']) if x['score'] else None
        book = books[arm][panel, reader]
        require(case not in book, 'duplicate')
        book[case] = (yes, score)
    archive, designs, audits = {}, {}, []
    for name in ('main', 'complete', 'nozero', 'noupper', *OTHER):
        arm = name if name in OTHER else ARM
        records = books[arm]
        panels = sorted(set(g for g, _ in records))
        require(panels == [1, 2, 3, 4], 'allocation drift')
        design, pairs = {}, {}
        for g in panels:
            ids = sorted(i for pg, i in records if pg == g)
            require(len(ids) == 5, 'reader count')
            common = set.intersection(*(set(records[g, i]) for i in ids))
            for i in ids:
                def keep(k, yes, s):
                    if name == 'complete':
                        return k in common
                    if name == 'nozero':
                        return yes or s != 0
                    if name == 'noupper':
                        return not (yes and s in (201, None))
                    return True
                design[g, i] = {k: x for k, x in records[g, i].items() if keep(k, *x)}
            for i, j in itertools.permutations(ids, 2):
                left, right = design[g, i], design[g, j]
                both = sorted(left.keys() & right.keys())
                require(both, 'unexpected empty intersection in locked release')
                p = select(g, i, j, np.array(both), np.array([left[k][0] for k in both]),
                           np.array([right[k][0] for k in both]), [left[k][1] for k in both])
                pairs[p.key] = p
        h = hashlib.sha256()
        for (g, i, j), p in pairs.items():
            reverse = pairs[g, j, i]
            require(np.array_equal(p.ids, reverse.ids) and
                    np.array_equal(p.f | p.a, reverse.f | reverse.a), 'reverse intersection/union')
            h.update(f'{g}/{i}/{j}/{len(p.ids)}/{p.r}'.encode())
            for v in (p.ids, p.f, p.a, p.score, p.b, p.boundary):
                h.update(v.tobytes())
        archive[name] = list(pairs.values())
        designs[name] = design
        count = sum(map(len, design.values()))
        audits.append(dict(scenario=name, eligible_readings=count,
                           removed=sum(map(len, records.values()))-count,
                           pairs=len(pairs), sha256=h.hexdigest()))
    require(audits[0]['sha256'] == audits[2]['sha256'], 'unexpected changes for score zero')
    # Both references are complete in the pinned release. Reuse the very same lists.
    archive['ref365'] = archive['main']
    designs['ref365'] = designs['main']
    audits.append(dict(audits[0], scenario='ref365'))
    return archive, designs, audits


def score_pair(p, y):
    """For a locked list pair, evaluate both directions, including all first positives."""
    C, n = int(y.sum()), len(y)
    nc, N, K = n - C, int((~p.f).sum()), int(p.a.sum())
    m, r, c = int(p.boundary.sum()), p.r, int(y[p.boundary].sum())
    d = dict(panel=p.panel, i=p.i, j=p.j, n=n, C=C, noncancer=nc, N=N, K=K,
             k_pct=ratio(K, N), m=m, r=r, c=c, partial=int(0 < r < m),
             tie_share_pct=ratio(r, m), overlap=float(p.b[p.a].sum()),
             overlap_pct=ratio(float(p.b[p.a].sum()), K))
    for label, mask in [('cancer', y), ('noncancer', ~y)]:
        F = int((p.f & mask).sum())
        A = int((p.a & mask).sum())
        B0 = float(p.b[mask].sum())
        ab = float(p.b[mask & p.a].sum())
        only_a = float((1-p.b[mask & p.a]).sum())
        only_b = float(p.b[mask & ~p.a].sum())
        den = int(mask.sum())
        close([only_a+ab, only_b+ab], [A, B0], 'exclusive counts')
        for key, value in [('first', F), ('a', A), ('b', B0), ('both', ab),
                           ('only_a', only_a), ('only_b', only_b),
                           ('total_a', F+A), ('total_b', F+B0)]:
            d[key+'_'+label] = value
            d[key+'_'+label+'_pct'] = ratio(value, den)
    diff = d['a_cancer'] - d['b_cancer']
    close(diff, d['b_noncancer'] - d['a_noncancer'], 'matched noncancer difference')
    close(d['only_a_cancer']-d['only_b_cancer'], diff, 'decomposition')
    close(d['overlap'], d['both_cancer']+d['both_noncancer'], 'overlap')
    expected = r*c/m if m else 0.
    above = int((y & ~p.boundary & (p.b == 1)).sum())
    close(above+expected, d['b_cancer'], 'tie expectation')
    d.update(expected_tie_cancer=expected, overall_final=n-N+K,
             overall_final_pct=ratio(n-N+K, n), d=ratio(diff, C),
             low=ratio(d['a_cancer']-above-min(c, r), C),
             high=ratio(d['a_cancer']-above-max(0, r-m+c), C))
    if C:
        close(d['total_a_cancer_pct']-d['total_b_cancer_pct'], d['d'], 'totals')
        require(d['low']-TOL <= d['d'] <= d['high']+TOL, 'tie extrema')
    return d


def labels(folder):
    truth = {}
    for row in rows(folder/'reference.csv'):
        k = int(row['case_key'])
        pair = (int(row['cancer455']), int(row['cancer365']))
        require(k not in truth and pair in [(0, 0), (1, 0), (1, 1)], 'reference ambiguity')
        truth[k] = pair
    return truth


def average(group, var='d'):
    vals = [r[var] for r in group if r[var] is not None]
    return float(np.mean(vals)) if vals else None


def point_estimates(archive, designs, truth):
    summaries, lines, sets = [], [], {}
    for name, pairs in archive.items():
        ix = int(name == 'ref365')
        da, db, group = set(), set(), []
        for p in pairs:
            y = np.array([truth[k][ix] for k in p.ids], bool)
            row = dict(scenario=name, **score_pair(p, y))
            lines.append(row)
            if row['C']:
                group.append(row)
                da.update(p.ids[y & (p.a > p.b)])
                db.update(p.ids[y & (p.a < p.b)])
        cases, people = keys(pairs), readers(pairs)
        require(group, 'estimable set empty')
        sets[name] = da | db
        if name == 'main':
            main_cases, main_people, main_delta = cases, people, average(group)
        s = dict(scenario=name, days=365 if ix else 455, cases=len(cases),
                 cancers=sum(truth[k][ix] for k in cases), readers=len(people),
                 readings=sum(map(len, designs[name].values())), pairs=len(group),
                 zero_C=len(pairs)-len(group), shared_cases=len(cases & main_cases),
                 shared_readers=len(people & main_people), D=len(da | db), D_A=len(da),
                 D_B=len(db), D_both=len(da & db), delta=average(group),
                 change=average(group)-main_delta)
        for f in ('first_cancer_pct','total_a_cancer_pct','total_b_cancer_pct',
                  'total_a_noncancer_pct','total_b_noncancer_pct','overall_final_pct','low','high'):
            s[f] = average(group, f)
        close(s['total_a_cancer_pct'] - s['total_b_cancer_pct'], s['delta'], 'pair mean delta')
        summaries.append(s)
    return lines, summaries, sets


def influence(pairs, main_rows, delta):
    out = []
    for kind, ids in [('reader', sorted(readers(pairs))), ('panel', sorted({p.panel for p in pairs}))]:
        for who in ids:
            indices = [idx for idx, p in enumerate(pairs)
                       if who not in ((p.i, p.j) if kind == 'reader' else (p.panel,))]
            kept = [pairs[k] for k in indices]
            eligible = [main_rows[k] for k in indices if main_rows[k]['C']]
            val = average(eligible)
            require(val is not None, 'empty omission sample')
            out.append(dict(kind=kind, id=who, cases=len(keys(kept)), readers=len(readers(kept)),
                            pairs=len(eligible), delta=val, change=val-delta,
                            reversal_or_zero=int(val == 0 or np.sign(delta) != np.sign(val))))
    return out


def resample(design, pairs, truth, discord, random_state):
    require(random_state == (CASE_SEED, READER_SEED), "seed drift")
    case_keys = np.array(sorted(keys(pairs)), dtype=np.int64)
    roster = sorted(design)
    reader_keys = np.array([r for _, r in roster])
    groups = defaultdict(list)
    for col, k in enumerate(case_keys):
        pattern = tuple(gr for gr in roster if k in design[gr])
        groups[truth[k][0], pattern].append(col)
    w = np.zeros((B, len(case_keys)), dtype=np.int32)
    rng = np.random.default_rng(np.random.PCG64(random_state[0]))
    singletons, strata = set(), []
    for (y, pattern), cols in sorted(groups.items()):
        n = len(cols)
        if n == 1:
            singletons.add(case_keys[cols[0]])
        draw = rng.multinomial(n, np.full(n, 1/n), size=B)
        require(np.all(draw.sum(axis=1) == n), 'stratum drift')
        w[:, cols] = draw
        strata.append(dict(stratum=len(strata)+1, cancer455=y, panels=len({g for g, _ in pattern}),
                           readers=len(pattern), cases=n, fixed=int(n == 1),
                           discordant_cancers=len(discord.intersection(case_keys[cols]))))
    require(np.all(w.sum(axis=1) == len(case_keys)), 'case mass')
    u = np.random.default_rng(np.random.PCG64(random_state[1])).exponential(size=(B, len(roster)))
    require(np.all(u > 0) and len(set(reader_keys)) == len(roster), 'reader allocation')
    data = dict(case_keys=case_keys, weights=w, reader_keys=reader_keys, reader_weights=u)
    return data, strata, singletons


def weighted_selection(p, w):
    """Rebuild the B lists by score tier. Return a lossless cutoff representation."""
    k = w[:, p.a].sum(axis=1, dtype=np.int32)
    negatives = np.flatnonzero(~p.f)
    if not len(negatives):
        require(not k.any(), 'empty negative set')
        return k, np.full_like(k, 101), k.copy(), k.copy()
    order = negatives[np.argsort(-p.score[negatives], kind='stable')]
    starts = np.flatnonzero(np.r_[True, np.diff(p.score[order]) != 0])
    levels = p.score[order[starts]]
    mass = np.add.reduceat(w[:, order], starts, axis=1, dtype=np.int32)
    above = mass.cumsum(axis=1, dtype=np.int32) - mass
    taken = np.clip(k[:, None]-above, 0, mass)
    require(np.array_equal(taken.sum(axis=1), k), 'bootstrap budget')
    # Count every fully traversed level, including empty tiers before the cutoff.
    idx = (above < k[:, None]).sum(axis=1) - 1
    valid = k > 0
    row = np.arange(len(w))
    cut = np.where(valid, levels[idx], 101)
    m = np.where(valid, mass[row, idx], 0)
    r = np.where(valid, taken[row, idx], 0)
    require(np.all((r <= m) & ((r > 0) == valid) & ((m > 0) == valid)), 'tie weight')
    return k, cut, m, r


def lock_bootstrap(pairs, case_keys, weights):
    """Only masked identifiers and frequencies. Hash every cutoff before scoring."""
    h = hashlib.sha256()
    locked = []
    for p in pairs:
        cols = np.searchsorted(case_keys, p.ids)
        require(np.array_equal(case_keys[cols], p.ids), 'missing case')
        w = weights[:, cols]
        require(np.all(w.sum(axis=1) == len(p.ids)), 'E changed')
        boundary = weighted_selection(p, w)
        h.update(str(p.key).encode())
        for vec in boundary:
            vec.setflags(write=False)
            h.update(vec.tobytes())
        locked.append((cols, *boundary))
    return locked, h.hexdigest()


def score_bootstrap(pairs, truth, locked, data):
    w, u = data['weights'], data['reader_weights']
    reader_pos = {key: i for i, key in enumerate(data['reader_keys'])}
    d = np.empty((B, len(pairs)))
    v = np.empty_like(d)
    unions = {}
    for idx, (p, (cols, k, cut, m, r)) in enumerate(zip(pairs, locked, strict=True)):
        y = np.array([truth[key][0] for key in p.ids], bool)
        C = int(y.sum())
        sub = w[:, cols]
        require(C > 0 and np.all(sub[:, y].sum(axis=1) == C), 'P or C changed')
        alpha = r/np.maximum(m, 1)
        require(np.all((alpha >= 0) & (alpha <= 1)), 'invalid inclusion weight')
        # Reconstruct lists from cutoff and r/m without any reference-based ordering.
        above = p.score > cut[:, None]
        tie = p.score == cut[:, None]
        require(np.array_equal((sub*tie).sum(axis=1), m), 'weighted ties')
        require(np.array_equal((sub*above).sum(axis=1)+r, k), 'slots lost')
        add_b = sub*above + (sub*tie)*alpha[:, None]
        close(add_b.sum(axis=1), k, 'weighted budgets')
        first = sub[:, p.f & y].sum(axis=1)
        ac = sub[:, p.a & y].sum(axis=1)
        an = sub[:, p.a & ~y].sum(axis=1)
        bc, bn = add_b[:, y].sum(axis=1), add_b[:, ~y].sum(axis=1)
        require(np.array_equal(ac+an, k), 'A count')
        close(ac-bc, bn-an, 'noncancer invariant')
        union = sub[:, (p.a | p.f) & y].sum(axis=1)
        require(np.array_equal(first+ac, union), 'union mass')
        key = (p.panel, *sorted((p.i, p.j)))
        require(np.array_equal(unions.setdefault(key, union), union), 'reverse union mass')
        d[:, idx] = 100*(ac-bc)/C
        close(d[:, idx], 100*union/C-100*(first+bc)/C, 'rate identity')
        v[:, idx] = u[:, reader_pos[p.i]] * u[:, reader_pos[p.j]]
    g = np.array([p.panel for p in pairs])
    for panel in sorted(set(g)):
        ix = g == panel
        v[:, ix] *= ix.sum()/v[:, ix].sum(axis=1)[:, None]
        close(v[:, ix].sum(axis=1), ix.sum(), 'panel mass')
    joint = (d*v).sum(axis=1)/len(pairs)
    require(np.isfinite(d).all() and np.isfinite(joint).all(), 'undefined draw')
    return dict(d=d, delta=d.mean(axis=1), joint=joint)
