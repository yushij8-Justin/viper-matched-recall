"""S2 design experiments. No input records or files. Output to stdout only.

All indices below describe artificial cases. Arrays are generated from scratch.
Leave this program separate from the clinical-data analysis.
"""
from __future__ import annotations
import argparse
import numpy as np

SEED = 20261230
# name: cancers/block, noncancers/block, readers/block, case correlation,
# score grid size, threshold, cancer shift for recall, extra shift for rank, visible fraction
SCENARIOS = {
    "exchangeable": (18,154,5,.35,101,1.25,0.,0.,.50),
    "moderate":     (18,154,5,.35,101,1.25,1.40,0.,0.),
    "coarse":       (18,154,5,.70,  6,1.25,1.40,0.,0.),
    "small":        (10, 86,4,.35,101,1.25,1.40,0.,0.),
    "rank_favored": (18,154,5,.35,101,1.25,.65,1.20,0.),
    "rare_null":    (18,154,5,.35,  6,2.80,0.,0.,.50)
}


def panel(rng, scenario):
    nc, nn, nr, rho, levels, threshold, shift, rank_shift, visible = SCENARIOS[scenario]
    # Noncancer pool q occurs in both q and q+1. Cancers appear in one group only.
    pools = np.arange(2*nn).reshape(4, nn//2)
    pos = np.arange(2*nn, 2*nn+4*nc).reshape(4,nc)
    y = np.r_[np.zeros(2*nn, int), np.ones(4*nc, int)]
    common = rng.normal(size=len(y))
    obvious = (rng.random(len(y)) < visible) & (y == 1)
    blocks = []
    for g in range(4):
        ids = np.r_[pools[g-1],pools[g],pos[g]]
        x = (np.sqrt(rho)*common[ids] + np.sqrt(1-rho)*rng.normal(size=(nr,len(ids)))
             + shift*y[ids])
        r = (x > threshold + np.linspace(-.16,.16,nr)[:,None]) | obvious[ids]
        latent = x + rank_shift*y[ids] + .40*rng.normal(size=x.shape)
        score = np.rint((levels-1)*np.clip((latent+2.5)/5,0,1)).astype(int)
        blocks.append((ids,r,score))
    return blocks, y, list(pools)+list(pos)


def weights(rng, strata, draws, n):
    w = np.zeros((draws+1,n), float)
    w[0] = 1.
    for ids in strata:
        w[1:,ids] = rng.multinomial(len(ids), np.full(len(ids),1/len(ids)), size=draws)
    return w


def select(r1, r2, score, weight):
    """One ordered artificial pair. No reference argument. Counts include multiplicity."""
    neg = ~r1
    a = neg & r2
    k = np.sum(weight[a])
    b = np.zeros(len(a))
    if k > 0:
        cand = neg & (weight > 0)
        order = np.argsort(-score[cand],kind="stable")
        loc = np.flatnonzero(cand)[order]
        cut = score[loc[np.searchsorted(np.cumsum(weight[loc]),k)]]
        b[neg & (score > cut)] = 1.
        tie = neg & (score == cut)
        b[tie] = (k - weight @ b) / np.sum(weight[tie])
    assert np.isclose(weight @ b, k) and np.all((b>=0) & (b<=1))
    return a,b


def fast(blocks, y, w):
    """Exact score-block expectation on synthetic complete panels.
    Compute the number of slots above and at each distinct score for
    all replicates before tallying any reference outcomes.
    """
    out = []
    for ids,r,scores in blocks:
        u = w[:,ids].copy(order='C')
        nr = len(r)
        for i in range(nr):
            neg = ~r[i]
            add = (r[np.arange(nr)!=i] & neg).T.astype(float)
            k = u @ add
            score = scores[i]
            ii = np.flatnonzero(neg)
            if not len(ii):
                out.append(np.zeros_like(k))
                continue
            order = ii[np.argsort(-score[ii],kind='stable')]
            breaks = np.r_[0,np.flatnonzero(np.diff(score[order]))+1]
            mass = np.add.reduceat(u[:,order], breaks, axis=1)
            above = np.cumsum(mass,axis=1)-mass
            # All candidate ordering and cutoff inputs fixed before truth join.
            z = y[ids].astype(float)
            denom = u @ z
            assert (denom>0).all()
            c = np.add.reduceat(u[:,order]*z[order],breaks,axis=1)
            # Only tiers with a synthetic cancer can contribute to the tally.
            take = c[0]>0
            size = mass[:,take,None]
            left = k[:,None,:]-above[:,take,None]
            bcount = (np.minimum(np.maximum(left,0),size)
                      * (c[:,take,None]/np.maximum(size,1))).sum(axis=1)
            acount = u @ (add*z[:,None])
            out.append(100*(acount-bcount)/denom[:,None])
    return np.hstack(out)


def experiment(name, worlds, draws, seed, mode):
    index = list(SCENARIOS).index(name)
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,index,mode])))
    for j in range(worlds):
        blocks, y, strata = panel(rng,name)
        w = weights(rng,strata,draws,len(y))
        delta = fast(blocks,y,w).mean(axis=1)
        est = delta[0]
        if draws:
            lo,hi = np.quantile(delta[1:],[.025,.975],method='linear')
            radius = 1.959963984540054*np.std(delta[1:],ddof=1)
            print(f'{name},{j},{est:.12g},{lo:.12g},{hi:.12g},{radius:.12g}')
        else:
            print(f'{name},{j},{est:.12g}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('name',choices=SCENARIOS)
    cli.add_argument('--worlds',type=int,default=500)
    cli.add_argument('--draws',type=int,default=399)
    cli.add_argument('--mode',type=int,choices=[1,2,3],default=1)
    args=cli.parse_args()
    experiment(args.name, args.worlds, args.draws, SEED, args.mode)
