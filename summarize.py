"""Aggregate-only output for the frozen VIPER SAP. All rate differences are in pp."""
import csv
import json
from numbers import Real

import numpy as np
import engine as e


def describe(rows, var, where='all_estimable'):
    values = [d[var] for d in rows if d[var] is not None]
    if not values:
        return dict(measure=var, subset=where, pairs=0, mean=None, minimum=None, q1=None,
                    median=None, q3=None, maximum=None)
    lo, q1, med, q3, hi = np.percentile(values, [0,25,50,75,100], method='linear')
    return dict(measure=var, subset=where, pairs=len(values), mean=float(np.mean(values)),
                minimum=float(lo), q1=float(q1), median=float(med), q3=float(q3), maximum=float(hi))


def influence_summary(omissions):
    out = []
    for kind in ('reader','panel'):
        sub = [x for x in omissions if x['kind'] == kind]
        out.append(dict(kind=kind, deletions=len(sub), min_delta=min(x['delta'] for x in sub),
                        max_delta=max(x['delta'] for x in sub),
                        max_abs_change=max(abs(x['change']) for x in sub),
                        reversal_or_zero=sum(x['reversal_or_zero'] for x in sub)))
    return out


def trace(tables):
    out = []
    for name, records in tables.items():
        for n, row in enumerate(records, 1):
            for field, value in row.items():
                if not isinstance(value, Real) or isinstance(value, int):
                    continue
                out.append(dict(source=name, row=n, field=field, value=value,
                                one_decimal=f'{value:.1f}', two_decimals=f'{value:.2f}'))
    return out


def report_tables(p, primary, summaries, omissions, actual, strata, fixed, discord):
    source = json.loads((p/'03_data/flow.json').read_text())
    arm = source['by_arm'][e.ARM]
    for x in summaries:
        key = x['scenario']
        if key in e.OTHER or key == 'main':
            check = source['by_arm'][e.ARM if key == 'main' else key]
            for field, orig in [('cases','paired_unique_cases'), ('cancers','paired_unique_cancers455'),
                                ('readings','ffdm_rows'), ('pairs','estimable_ordered_pairs')]:
                e.require(x[field] == check[orig], 'S3 flow mismatch '+key)
        if key in e.OTHER:
            for field in ('shared_readers','shared_cases'):
                e.require(x[field] == source['overlap_with_primary'][key][field], 'overlap')
    groups = []
    pooled = {**source['global']}
    for k, v in arm.items():
        if type(v) is int:
            pooled['primary_'+k] = v
    for g in arm['groups']:
        sub = [r for r in primary if r['panel'] == g['panel']]
        e.require(len(sub) == g['estimable_pairs'] and
                  sum(r['C'] for r in sub) == g['pair_cancers']['sum'] and
                  sum(r['n'] for r in sub) == g['pair_cases']['sum'], 'panel flow')
        groups.append({k:v for k,v in g.items() if type(v) is int})
    pooled.update(panels=len(groups), empty_cells=sum(g['observed_union_grid_gaps'] for g in groups),
                  repeated_case_counts=sum(r['n'] for r in primary),
                  repeated_cancer_counts=sum(r['C'] for r in primary))
    # All paired raw numerators/denominators are saved in pairs.csv. No pooled rate.
    pairs = [x for x in primary if x['C'] > 0]
    positive = [x for x in pairs if x['K'] > 0]
    partial = [x for x in positive if x['partial']]
    descriptions = [describe(pairs, field) for field in pairs[0]
                    if field not in ('scenario','panel','i','j','m','r','c','tie_share_pct','partial')]
    descriptions += [describe(positive, field, 'K_positive') for field in ('m','r','c','tie_share_pct')]
    descriptions += [describe(partial, field, 'partial_tie') for field in ('m','r','c','tie_share_pct')]
    base = summaries[0]
    categories = []
    for measure, num, den in [
            ('K_zero',len(pairs)-len(positive),len(pairs)),
            ('K_positive',len(positive),len(pairs)),
            ('multiple_at_boundary',sum(r['m'] > 1 for r in positive),len(positive)),
            ('partial_of_positive',len(partial),len(positive)),
            ('partial_all',len(partial),len(pairs)),
            ('discordant',base['D'],base['cancers']),
            ('favor_A_once',base['D_A'],base['cancers']),
            ('favor_B_once',base['D_B'],base['cancers']),
            ('favor_either_on_different_pairs',base['D_both'],base['cancers']),
            ('singleton_cases',len(fixed),base['cases']),
            ('singleton_cancers',sum(t['fixed']*t['cancer455'] for t in strata),base['cancers']),
            ('fixed_discordant',len(fixed & discord),len(discord)),
            ('cancer_prevalence_in_sample',base['cancers'],base['cases']),
            ('shared_across_panels',arm['cases_in_multiple_groups'],base['cases'])]:
        categories.append(dict(measure=measure,n=num,denominator=den,pct=e.ratio(num,den)))
    movements = influence_summary(omissions)
    alt = next(x for x in summaries if x['scenario'] == 'ref365')
    e.require(alt['pairs'] == base['pairs'] == 80 and alt['cases'] == base['cases'] and
              alt['cancers'] == arm['paired_unique_cancers365'], 'common reference intersection')
    windows = [dict(common_cases=base['cases'],common_readers=base['readers'],common_pairs=base['pairs'],
                    pairs455=base['pairs'],pairs365=alt['pairs'],cancers455=base['cancers'],
                    cancers365=alt['cancers'],delta455=base['delta'],delta365=alt['delta'],
                    delta365_minus_delta455=alt['change'])]
    delta, dist, joint = base['delta'], actual['delta'], actual['joint']
    se = float(dist.std(ddof=1))
    hw = e.Z*se
    valid = se > 1e-10
    lo = max(-100.,delta-hw) if valid else None
    hi = min(100.,delta+hw) if valid else None
    pct = lambda a, q: float(np.percentile(a, q, method='linear'))
    k_med = float(np.median([r['K'] for r in pairs]))
    fixed_only = bool(discord and discord <= fixed)
    descriptive = len(discord) < 10 or fixed_only or not valid
    direction = ('descriptive_only' if descriptive else 'A' if lo > 0 else 'B' if hi < 0 else 'unresolved')
    result = dict(**base, draws=e.B, nominal_pct=95, SE=se, lower=lo, upper=hi, half_width=hw,
                  precision_target=5, target_met=int(valid and hw <= 5), direction=direction,
                  fragile_direction=int(1 in [base['D_A'],base['D_B']]),
                  all_discordant_fixed=int(fixed_only), n_fixed_discordant=len(discord & fixed),
                  sparse=int(k_med <= 1), K_median=k_med, zero_K=len(pairs)-len(positive),
                  partial_ties=len(partial), sign_sensitive=int(any(x['reversal_or_zero'] for x in movements)),
                  only_a_pp=e.average(pairs,'only_a_cancer_pct'), only_b_pp=e.average(pairs,'only_b_cancer_pct'),
                  mean_K=e.average(pairs,'K'), mean_overlap_pct=e.average(pairs,'overlap_pct'))
    e.close(result['only_a_pp'] - result['only_b_pp'], delta, 'directional average')
    diagnostics = [dict(case_mean=float(dist.mean()), bias=float(dist.mean()-delta),
                        case_p025=pct(dist,2.5), case_p975=pct(dist,97.5),
                        joint_p025=pct(joint,2.5), joint_median=pct(joint,50), joint_p975=pct(joint,97.5))]
    with (p/'02_design/protocol/validation.tsv').open() as f:
        cov = [float(row['normal_cover_pct']) for row in csv.DictReader(f, delimiter='\t')]
    design_only = [dict(synthetic_settings=len(cov), min_coverage_pct=min(cov), max_coverage_pct=max(cov))]
    tables = dict(primary=[result], diagnostics=diagnostics, measures=descriptions,
                  categories=categories, sensitivity=summaries, influence_summary=movements,
                  windows=windows, flow=[pooled], panels=groups, design_simulation=design_only)
    tables['display'] = trace(tables)
    tables['replicates'] = [dict(draw=i+1, case_delta=dist[i], joint_delta=joint[i]) for i in range(e.B)]
    return tables
