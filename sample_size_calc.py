"""Normal approximations, independent benchmark, no VIPER records."""
from math import ceil, sqrt
from statistics import NormalDist

z, power = (NormalDist().inv_cdf(p) for p in (.975,.80))
print('n_cancers\tsd_pp\thalfwidth_pp\tn_for_5pp\tshift80_pp')
for n in (40,72,100):
    for s in (10,20,30):
        print(f'{n}\t{s}\t{z*s/sqrt(n):.4f}\t{ceil((z*s/5)**2)}\t{(z+power)*s/sqrt(n):.4f}')
