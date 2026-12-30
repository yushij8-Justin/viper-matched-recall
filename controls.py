"""Deterministic controls. All cases in this module are synthetic."""
import itertools
import numpy as np
from engine import select, score_pair, weighted_selection, close, require


def controls():
    def pair(f, s, x):
        return select(1, 'i', 'j', np.arange(len(x)), np.array(f, bool), np.array(s, bool), x)

    p = pair([1,0,0,0], [1,0,0,1], [201,80,80,0])
    close(p.b, [0,.5,.5,0], 'split boundary')
    r = score_pair(p, np.array([1,1,0,1], bool))
    close([r['d'],r['low'],r['high']], [100/6,0,100/3], 'all-cancer denominator')
    require(score_pair(p, np.zeros(4, bool))['d'] is None, 'no cancers')
    for f,s in [([1,1],[1,0]), ([0,0],[0,0]), ([0,0],[1,1])]:
        z = pair(f,s,[0,0])
        q = score_pair(z, np.array([True,False]))
        require(q['d'] == 0 and q['K'] == z.a.sum(), 'endpoint budgets')

    # Repeated, empty, high-score zero-weight and entirely tied levels.
    # Oracle explicitly expands each frequency into copies and sorts the copies.
    draws = np.array(list(itertools.product(range(3), repeat=4)), np.int32)
    n = 0
    for f in itertools.product([False, True], repeat=4):
        for s in itertools.product([False, True], repeat=4):
            for scores in ([0,0,0,0], [9,8,8,0], [50,50,80,100]):
                x = pair(f,s,scores)
                k, cut, m, r = weighted_selection(x, draws)
                for row, wk in enumerate(draws):
                    pool = [scores[j] for j in range(4) if not f[j] for _ in range(wk[j])]
                    need = sum(int(wk[j]) for j in range(4) if not f[j] and s[j])
                    c = sorted(pool, reverse=True)[need-1] if need else 101
                    target = (need,c,pool.count(c),need-sum(k0 > c for k0 in pool))
                    require((k[row],cut[row],m[row],r[row]) == target, 'expanded list mismatch')
                    n += 1
    return n


if __name__ == '__main__':
    print('PASS synthetic expanded lists:', controls())
