"""Independent-seed validation of the chosen interval on artificial panels only."""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from synthetic import SCENARIOS, weights, fast, panel
SCENARIOS.update(weak=(18,154,5,.45,21,1.25,.65,.12,0.),
                 sparse_signal=(18,154,5,.35,6,2.80,.85,0.,.50))
SEED=661295
Z=1.959963984540054


def simulation(name):
    idx=list(SCENARIOS).index(name)
    rng=np.random.default_rng([SEED,idx,1])
    for j in range(1000):
        blocks,y,strata=panel(rng,name)
        w=weights(rng,strata,499,len(y))
        values=fast(blocks,y,w).mean(axis=1)
        # The restricted simulation contains only unshared cancer blocks.
        # Count a cancer once across all ordered pairs if a and b differ.
        hit=np.zeros_like(y,bool)
        for ids,r,s in blocks:
            pos=np.flatnonzero(y[ids])
            for i in range(len(r)):
                a=(~r[i])&r[np.arange(len(r))!=i]
                k=a.sum(1)[None,:]
                # Compare selection probabilities at the score of each cancer.
                levels=s[i,pos,None]
                high=((s[i]>levels)&~r[i]).sum(1)[:,None]
                size=((s[i]==levels)&~r[i]).sum(1)[:,None]
                b=np.clip((k-high)/np.maximum(1,size),0,1)*(~r[i,pos,None])
                hit[ids[pos]] |= (a[:,pos].T!=b).any(1)
        d=Z*values[1:].std(ddof=1)
        q=np.quantile(values[1:],[.025,.975])
        print(f'{j},{values[0]:.12g},{d:.12g},{q[0]:.12g},{q[1]:.12g},{hit.sum()}')


def reference(name):
    idx=list(SCENARIOS).index(name)
    rng=np.random.default_rng([SEED,idx,2])
    for j in range(10000):
        blocks,y,_=panel(rng,name)
        print(f'{j},{fast(blocks,y,np.ones((1,len(y)))).mean():.12g}')


def summary(out):
    writer=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
    writer.writerow(('synthetic','target_pp','target_mcse_pp','trials','mean_pp','median_normal_half_pp',
                   'within5_pct','normal_cover_pct','mcse_pct','below0_pct','above0_pct','pctile_cover_pct',
                   'zero_sd_pct','median_diff_cases','lt10_pct','cover_and_ge10_count','ge10_count'))
    for name in SCENARIOS:
        if name in ('exchangeable','rare_null'):
            t=err=0.
        else:
            ids,values=np.loadtxt(out/(name+'.ref'),delimiter=',').T
            assert np.array_equal(ids,np.arange(10000))
            t,err=values.mean(),values.std(ddof=1)/100
        ids,a,d,lo,hi,n=np.loadtxt(out/(name+'.trial'),delimiter=',').T
        assert np.array_equal(ids,np.arange(1000))
        assert np.all(np.isfinite(a+d+lo+hi+n)) and (d>=0).all() and (lo<=hi).all()
        rate=lambda v: 100*v.mean()
        cover=(abs(a-t)<=d)
        p=cover.mean()
        vals=(a.mean(),np.median(d),rate(d<=5),100*p,100*np.sqrt(p*(1-p)/len(a)),rate(a+d<0),
              rate(a-d>0),rate((lo<=t)&(t<=hi)),rate(d<1e-10),np.median(n),rate(n<10))
        writer.writerow([name,f'{t:.5f}',f'{err:.5f}',len(a)]+[f'{v:.4f}' for v in vals]
                        +[(cover & (n>=10)).sum(),(n>=10).sum()])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['summary','ref','trial'])
    cli.add_argument('arg')
    args=cli.parse_args()
    if args.action=='summary':
        summary(Path(args.arg))
    elif args.action=='ref':
        reference(args.arg)
    else:
        simulation(args.arg)
