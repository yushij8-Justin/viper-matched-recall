"""Deterministic safeguards on fabricated examples, never on human records."""
import numpy as np
from itertools import permutations
from synthetic import SCENARIOS, panel, weights, select, fast


def trial(r1,r2,score,w,y):
    a,b=select(r1,r2,score,w)
    wt=w*y
    den=wt.sum()
    assert np.array_equal(r1|a,r2|r1)
    assert np.isclose((a-b)@w,0)
    assert np.isclose(wt@(a-b),-((1-y)*w)@(a-b))
    assert np.allclose(a*(1-b) - (1-a)*b,a-b)
    assert np.allclose(a*(1-b) + a*b,a)
    assert np.allclose((1-a)*b + a*b,b)
    if den==0:
        return np.nan
    return 100*((a-b)@wt)/den


def fixtures():
    w=np.ones(6)
    first=np.array([1,0,0,0,0,0],bool)
    second=np.array([1,1,0,1,0,0],bool)
    score=np.array([999,2,9,6,6,6])
    # Both retain the first case (a cancer), B fills 1 of 3 tied slots.
    y=np.array([1,1,0,1,0,0])
    a,b=select(first,second,score,w)
    assert np.allclose(b,[0,0,1,1/3,1/3,1/3])
    assert np.isclose(trial(first,second,score,w,y),100*5/9)
    assert np.isclose(trial(first,second,score,w,1-y),-100*5/9)
    assert trial(first,first,score,w,y)==0  # K=0
    assert trial(first,~first,score,w,y)==0  # K=N
    assert trial(~np.zeros(6,bool),second,score,w,y)==0  # no negatives
    assert np.isnan(trial(first,second,score,w,0*y))
    # Fractional allocation expected value bounded by all possible resolutions.
    for m in range(1,15):
        for r in range(m+1):
            for c in range(m+1):
                assert max(0,r-m+c)<=r*c/m<=min(r,c)
    # Independent ranking should not change under increasing transforms or row reversal.
    v=trial(first,second,score,w,y)
    assert np.isclose(v,trial(first,second,10*score+4,w,y))
    assert np.isclose(v,trial(first[::-1],second[::-1],score[::-1],w,y[::-1]))
    assert np.isclose(v,trial(first,second,score,w,y))
    # 365-day reclassification changes the tally, never the selection.
    new_y=y.copy()
    new_y[1]=0
    assert not np.isclose(v,trial(first,second,score,w,new_y))
    assert np.allclose(select(first,second,score,w)[1],b)
    # Noncancers affect the cutoff. Expanding integer multiplicities is equivalent.
    dup=np.array([1,1,0,1,2,1])
    ids=np.repeat(np.arange(len(dup)),dup)
    assert np.isclose(trial(first,second,score,dup,y),
                      trial(first[ids],second[ids],score[ids],w,y[ids]))
    assert not np.isclose(trial(first,second,score,dup,y),v)
    # Equal and opposite changes can cancel with non-identical sets.
    u=np.array([0,1,1,0,0,0])
    assert np.isclose(trial(first,second,score,w,u),0) and u@np.abs(a-b)>0


def check_missing():
    # Reader 0 and 1 in one block and 2 and 3 in another. Cases 2 and 3 shared.
    mask=np.array([[1,1,1,1,0,0,0,0,0],[1,1,1,1,0,0,0,0,1],
                   [0,0,1,1,1,1,1,1,0],[0,0,1,1,1,1,1,1,0]],bool)
    y=np.array([1,1,0,0,1,1,0,0,0])
    groups={}
    for k,ok in enumerate(mask.T):
        groups.setdefault((y[k],tuple(np.flatnonzero(ok))),[]).append(k)
    w=weights(np.random.default_rng(19),list(groups.values()),500,len(y))
    assert np.all(w[:,8]==1) and np.any(w[:,2]==2)
    shared=[]
    for i,j in [(0,1),(2,3)]:
        co=mask[i]&mask[j]
        assert np.all(w[:,co].sum(1)==co.sum())
        assert np.all(w[:,co]@y[co]==2)
        shared.append(w[:,co][:,np.isin(np.flatnonzero(co),[2,3])])
    assert np.array_equal(*shared)
    # With an extra reader missing a case, the complete-panel list shrinks.
    ok=np.vstack([mask[:2],mask[0].copy()])
    ok[2,3]=False
    assert ok.all(0).sum()==3 and ok[:2].all(0).sum()==4


def validate_fast():
    rng=np.random.default_rng(1789)
    checks=0
    for name in SCENARIOS:
        blocks,y,strata=panel(rng,name)
        w=weights(rng,strata,10,len(y))
        v=fast(blocks,y,w)
        for row,wt in zip(v,w):
            expected=[]
            for ids,r,s in blocks:
                for i,j in permutations(range(len(r)),2):
                    expected.append(trial(r[i],r[j],s[i],wt[ids],y[ids]))
            assert np.allclose(row,expected,rtol=0,atol=1e-10)
            checks+=len(expected)
    return checks


def reader_stress():
    rng=np.random.default_rng(20261230)
    blocks,y,strata=panel(rng,'moderate')
    w=weights(rng,strata,20000,len(y))
    pair=fast(blocks,y,w)
    index=np.array([(g,5*g+i,5*g+j) for g in range(4) for i,j in permutations(range(5),2)])
    g,i,j=index.T
    rg=np.random.default_rng(20261231)
    u=rg.exponential(size=(20000,20))
    prod=u[:,i]*u[:,j]
    for group in range(4):
        loc=g==group
        prod[:,loc] *= loc.sum()/prod[:,loc].sum(axis=1,keepdims=True)
        assert np.allclose(prod[:,loc].sum(axis=1),loc.sum())
    assert np.allclose(prod.sum(axis=1),len(i))
    assert np.isfinite(np.quantile((pair[1:]*prod).mean(axis=1),[.025,.975])).all()
    for reader in range(20):
        keep=(i!=reader)&(j!=reader)
        assert keep.sum()==72 and np.isfinite(pair[0,keep].mean())
    for group in range(4):
        assert (g!=group).sum()==60 and np.isfinite(pair[0,g!=group].mean())
    # Separate wholly null fixture: an all-zero distribution is *not* evidence of equivalence.
    allsame=[(ids,np.zeros_like(rec),s) for ids,rec,s in blocks]
    assert not np.any(fast(allsame,y,w[:8]))


if __name__=='__main__':
    fixtures()
    check_missing()
    print('PASS ties, denominator, symmetry, opposite effect, duplicated and shared cases, missing patterns.')
    print('PASS scalar vs vectorized pair values:',validate_fast())
    reader_stress()
    print('PASS 20000 case and reader weight draws, reader and block deletion, zero-variance probe.')
