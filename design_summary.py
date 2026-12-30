"""Tabulate only the constructed panel experiments produced by design.py --development."""
import csv
from pathlib import Path
import sys
import numpy as np
from synthetic import SCENARIOS

out = Path(sys.argv[1])
writer = csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
writer.writerow(('synthetic','unique_c','unique_nc','readers','pairs','target_pp','target_mcse_pp',
                 'trials','mean_pp','emp_sd_pp','median_pct_half_pp','pct_within5_pct','pct_cover_pct',
                 'pct_cover_mcse_pct','pct_below0_pct','pct_above0_pct','pct_cover_degenerate_pct',
                 'median_normal_half_pp','normal_cover_pct','normal_below0_pct','normal_above0_pct',
                 'zero_sd_pct','draws_smoke'))
for name,params in SCENARIOS.items():
    def read(kind, nrow, ncol):
        with (out/(name+'.'+kind)).open() as f:
            data=list(csv.reader(f))
        assert len(data)==nrow and all(r[:2]==[name,str(i)] for i,r in enumerate(data))
        a=np.array([row[2:] for row in data],dtype=float)
        assert a.shape==(nrow,ncol) and np.isfinite(a).all()
        return a.T
    c,n,j,*_=params
    if name in ('exchangeable','rare_null'):
        target=err=0.
    else:
        ref=read('reference',10000,1)[0]
        target=ref.mean()
        err=ref.std(ddof=1)/np.sqrt(len(ref))
    a,l,h,d=read('trials',1000,4)
    check=read('long',1,4)[:,0]
    assert check[1]<=check[2] and check[3]>=0
    assert (l<=h).all() and (d>=0).all()
    def rate(v):
        return 100*v.mean()
    rad=(h-l)/2
    cv=(l<=target)&(h>=target)
    p=cv.mean()
    stats=[a.mean(),a.std(ddof=1),np.median(rad),rate(rad<=5),rate(cv),
           100*np.sqrt(p*(1-p)/len(cv)),rate(h<0),rate(l>0),rate(cv & (rad<1e-10)),
           np.median(d),rate(abs(a-target)<=d),rate(a+d<0),rate(a-d>0),rate(d<1e-10)]
    writer.writerow([name,4*c,2*n,j*4,4*j*(j-1),f'{target:.5f}',f'{err:.5f}',len(a)]
                    +[f'{v:.4f}' for v in stats]+[20000])
