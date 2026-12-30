"""Derive local VIPER study tables from the pinned input files.

The published CSV omits readerID.relative. Use the companion R object for
the official allocation. No network requests or participant data in logs.
"""
import csv
import hashlib
import io
import json
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


FIELDS='caseType455 caseType365 cancerStatus455 cancerStatus365 caseID readerID modalityID recall abnormalityType score caseGroup subStudyLabel'.split()
ARMS=['screeningLowP','screeningMedP','screeningHighP','challengeMedP','challengeHighP']
MAIN=ARMS[0]
GROUPS=['cgrp'+str(j) for j in range(1,5)]
EXCLUDED={'caseType455','caseType365','abnormalityType'}
RAW_HASH='a99a0c7939f088b56c0a1cf72a7085cb18ec50d7746d3fcb0c172f8b888b38cc'
AUX_HASH='5fad7b5a4ef0dfb97b1a174cb88b6135649bc782cd6699bc6e3def34ea098079'

def write_csv(f,cols,rows):
    with f.open('x',encoding='utf8',newline='') as g:
        w=csv.writer(g,lineterminator='\n')
        w.writerow(cols); w.writerows(rows)

def counts(x):
    return {'min':min(x),'median':statistics.median(x),'max':max(x),'sum':sum(x)}

def distribution(x):
    return {str(i):n for i,n in sorted(Counter(x).items())}

# Reproduction on an offline workstation may use a validated local
# projection of the allocation fields instead of loading the R object.
PROJECTION_HASH = 'cbe2a9bb2147d06659f8f40fc53121cb6b075ea7cbc1f76de36c80a242454e6d'
ALLOCATION_R = r"""
# Only official allocation fields leave the in-memory auxiliary object.
# No data-dependent R expressions or package code are executed.
con <- file("stdin", "rb")
raw0 <- readBin(con, what="raw", n=221593L)
close(con)
stopifnot(length(raw0)==221592L)
env <- new.env(parent=emptyenv())
obj <- load(rawConnection(memDecompress(raw0, type="unknown")),envir=env)
stopifnot(identical(obj,"viperObs455"))
x <- env[["viperObs455"]]
stopifnot(is.data.frame(x))
keys <- c("readerID","readerID.relative","desc","caseGroup")
stopifnot(all(keys %in% names(x)))
m <- unique(x[,keys])
write.csv(m, stdout(),row.names=FALSE,na="")
"""


def source_projection(assignment, temp):
    payload = assignment.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest == PROJECTION_HASH:
        a = json.loads(payload)
    else:
        require(digest == AUX_HASH, 'Expected the pinned viperObs455.rda allocation source')
        script = temp / "allocation.R"
        with script.open("x", encoding="utf8") as out:
            out.write(ALLOCATION_R)
        try:
            result = subprocess.run(
                ["Rscript", "--vanilla", str(script)], input=payload,
                capture_output=True, timeout=60, check=False,
            )
            require(result.returncode == 0, 'Cannot decode the allocation source')
            a = list(csv.DictReader(io.StringIO(result.stdout.decode("utf8"))))
        finally:
            script.unlink()
    mapping={}; positions=defaultdict(dict); cross=defaultdict(set)
    for v in a:
        require(set(v)=={'readerID','readerID.relative','caseGroup','desc'},'auxiliary schema')
        s,i,g=v['desc'],v['readerID'],v['caseGroup']
        require(s in ARMS and re.fullmatch('reader[0-9]{2}',i,re.I) and g in GROUPS,'assignment field')
        require(re.fullmatch('[0-9]{1,2}',v['readerID.relative']),'relative index')
        pos=int(v['readerID.relative'])
        require(1<=pos<=20 and positions[s].setdefault(pos,i)==i,'ambiguous relative index')
        require(mapping.setdefault((s,i),pos)==pos,'multi-panel reader')
        cross[s,i].add(g)
    require(len(mapping)==100 and all(set(positions[s])==set(range(1,21)) for s in ARMS),'panel count')
    panel={k:(v-1)//5+1 for k,v in mapping.items()}
    for s in ARMS:
        signatures=[]
        for j in range(1,5):
            sig=[tuple(sorted(cross[k])) for k in panel if k[0]==s and panel[k]==j]
            require(len(sig)==5 and len(set(sig))==1,'nonuniform group signature')
            signatures.append(sig[0])
        require(len(set(signatures))==4,'signature does not distinguish panels')
    return panel, cross


def check_data(raw_path, assignment, temp):
    raw_bytes = raw_path.read_bytes()
    require(hashlib.sha256(raw_bytes).hexdigest() == RAW_HASH,
            'Expected the original pinned viperObs.csv without any conversion')
    parser = csv.DictReader(io.StringIO(raw_bytes.decode('utf-8-sig'), newline=''))
    require(parser.fieldnames is not None and set(parser.fieldnames) == set(FIELDS)
            and len(parser.fieldnames) == len(FIELDS), 'column schema mismatch')
    raw = list(parser)
    require(all(None not in row and None not in row.values() for row in raw), 'ragged rows')
    panels, assigned = source_projection(assignment, temp)
    needed=set(FIELDS)-EXCLUDED
    fields={k:set() for k in needed}
    truth={}; observed=defaultdict(set); obs=[]
    originalkeys=set(); reduced=set(); seen=set(); duplicated=0
    for x in raw:
        # The blocked fields participate only in opaque whole-row equality, never selection.
        fingerprint=tuple(x[k] for k in FIELDS)
        if fingerprint in seen:
            duplicated+=1;continue
        seen.add(fingerprint)
        for k in needed:
            t=x[k]; fields[k].add(t)
            require(t==t.strip() and t not in ('','NA'),'unknown null or noncanonical key')
        s,m,i,g,k=(x[k] for k in ('subStudyLabel','modalityID','readerID','caseGroup','caseID'))
        require(s in ARMS and m in ('FFDM','SFM') and g in GROUPS,'category outside dictionary')
        require(re.fullmatch('reader[0-9]{2}',i,re.I) and re.fullmatch('[1-9][0-9]{0,4}',k),'identifier format')
        require((s,i) in panels and g in assigned[s,i],'unknown assignment')
        observed[s,i].add(g)
        orig=(s,g,i,k,m); key=(s,i,k,m)
        require(orig not in originalkeys and key not in reduced,'conflicting readings')
        originalkeys.add(orig);reduced.add(key)
        rr=x['recall'];sc=x['score']
        require(rr in ('1','2') and re.fullmatch('[0-9]{1,3}',sc),'unresolved read code')
        sc=int(sc)
        require((rr=='2' and 0<=sc<=100) or (rr=='1' and 101<=sc<=201),'score and recall conflict')
        yy=tuple(x[h] for h in ('cancerStatus455','cancerStatus365'))
        require(yy in [('0','0'),('1','0'),('1','1')],'unknown reference or non-nested labels')
        require(truth.setdefault(int(k),tuple(map(int,yy)))==tuple(map(int,yy)),'conflicting reference')
        obs.append((s,m,panels[s,i],g,i,int(k),int(rr),sc))
    require(dict(observed)==dict(assigned),'unconfirmed assignment')
    require(len(fields['caseID'])==len(truth) and len({r.casefold() for r in fields['readerID']})==len(fields['readerID']),'key collision')
    # Dense surrogates retain the sorting order of the public reader and case keys.
    it={v:f'R{ix:03}' for ix,v in enumerate(sorted(fields['readerID']),1)}
    ct={v:ix for ix,v in enumerate(sorted(truth),1)}
    reads=sorted((s,j,g,it[i],ct[k],rr,sc) for s,m,j,g,i,k,rr,sc in obs if m=='FFDM')
    refs={ct[k]:truth[k] for k in ct}
    return obs, reads, refs


def summarize_arm(arm,obs,reads,refs):
    # Only identity, coverage and reference fields below. Decisions and scores are not used.
    alltypes={(m,k) for s,m,j,g,i,k in (row[:6] for row in obs) if s==arm}
    source_cases={k for m,k in alltypes}
    sfm={k for m,k in alltypes if m=='SFM'}
    ffdm={k for m,k in alltypes if m=='FFDM'}
    inputs=[(j,g,i,k) for s,j,g,i,k in (row[:5] for row in reads) if s==arm]
    sets=defaultdict(set);labels=defaultdict(set);bycase=defaultdict(set)
    for j,g,i,k in inputs:
        sets[j,i].add(k);labels[j].add(g);bycase[k].add((j,i))
    require(len(sets)==20 and len(bycase)==len(ffdm),'unexpected digital panel or case loss')
    coverage={k:Counter(j for j,i in js) for k,js in bycase.items()}
    cases={k for k,ns in coverage.items() if max(ns.values())>=2}
    pairs=[];groups=[];unions=set();union_eligible=set()
    for j in range(1,5):
        ids=sorted(i for jj,i in sets if jj==j)
        require(len(ids)==5,'panel size')
        union=set.union(*(sets[j,i] for i in ids)); full=set.intersection(*(sets[j,i] for i in ids))
        unions.update(union)
        pp={};paired=set()
        for i,l in permutations(ids,2):
            both=sets[j,i]&sets[j,l]
            cs=sum(refs[k][0] for k in both)
            pp[i,l]=(len(both),cs)
            paired.update(both);pairs.append((len(both),cs))
        require(all(pp[i,l]==pp[l,i] for i,l in pp),'direction asymmetry')
        union_eligible.update(paired)
        groups.append(dict(panel=j,source_case_groups=sorted(labels[j]),readers=len(ids),readings=sum(len(sets[j,i]) for i in ids),
                            observed_cases=len(union),paired_cases=len(paired),paired_cancers455=sum(refs[k][0] for k in paired),
                            all_five_readers_cases=len(full),observed_union_grid_gaps=len(union)*len(ids)-sum(len(sets[j,i]) for i in ids),
                            pair_cases=counts([n for n,c in pp.values()]),pair_cancers=counts([c for n,c in pp.values()]),
                            ordered_pairs=len(pp),estimable_pairs=sum(c>0 for n,c in pp.values())))
    require(unions==set(bycase) and union_eligible==cases,'case identity mismatch')
    mul={k:sum(n*(n-1) for n in ns.values()) for k,ns in coverage.items()}
    require(sum(n for n,c in pairs)==sum(mul.values()) and sum(c for n,c in pairs)==sum(mul[k]*refs[k][0] for k in cases),'pair identity mismatch')
    strata=Counter((refs[k][0],tuple(sorted(bycase[k]))) for k in cases)
    sizes=Counter(len(coverage[k]) for k in cases)
    estimable=[c for n,c in pairs if c>0]
    summary=dict(all_modality_rows=sum(row[0]==arm for row in obs),all_modality_cases=len(source_cases),
       only_sfm_cases=len(sfm-ffdm),only_ffdm_cases=len(ffdm-sfm),ffdm_rows=len(inputs),ffdm_cases=len(ffdm),
       ffdm_readers=len(sets),groups=groups,paired_unique_cases=len(cases),no_group_with_two_readers=len(unions-cases),
       paired_unique_cancers455=sum(refs[k][0] for k in cases),paired_unique_noncancers455=sum(1-refs[k][0] for k in cases),
       paired_unique_cancers365=sum(refs[k][1]for k in cases),membership_counts={str(i):n for i,n in sorted(sizes.items())},
       cases_in_multiple_groups=sum(n for i,n in sizes.items() if i>1),panel_case_memberships=sum(i*n for i,n in sizes.items()),
       ordered_pairs=len(pairs),unordered_pairs=len(pairs)//2,no_shared_cases=sum(n==0 for n,c in pairs),
       shared_zero_cancer_pairs=sum(n>0 and c==0 for n,c in pairs),estimable_ordered_pairs=len(estimable),
       pair_cases=counts([n for n,c in pairs]),pair_cancers455=counts(estimable) if estimable else None,
       strata=len(strata),strata_size_distribution=distribution(strata.values()),
       singleton_cases=sum(n==1 for n in strata.values()),singleton_cancers=sum(y and n==1 for (y,sig),n in strata.items()),
       double_count_check=True)
    return summary,cases,{i for j,i in sets}

def prepare(raw: Path, dest: Path, assignment: Path | None = None):
    """Write three private CSV files and flow.json to an empty local directory."""
    raw = Path(raw).resolve(strict=True)
    out = Path(dest).resolve(strict=True)
    require(out.is_dir() and not any(out.iterdir()), 'Expected an empty output directory')
    require(not out.is_relative_to(Path(__file__).resolve().parent), 'Keep data outside the repository')
    assignment = Path(assignment) if assignment is not None else raw.with_name('viperObs455.rda')
    require(assignment.is_file(), 'Provide the matching data/viperObs455.rda file')
    obs, reads, refs = check_data(raw, assignment, out)
    dest = out / 'private'
    dest.mkdir(mode=0o700)
    # Do not propagate free text, case type, unmasked source keys or SFM observations.
    write_csv(dest/'decisions.csv',['arm','reader_panel','source_case_group','reader_key','case_key','recall_source','score'],reads)
    digital={x[4]for x in reads}
    write_csv(dest/'reference.csv',['case_key','cancer455','cancer365'],[(k,*refs[k]) for k in sorted(digital)])
    flow={'schema_version':1,'unit':'unique caseID within each arm, not a verified unique person across releases',
          'primary':MAIN,'availability':'FFDM in same assigned panel with two or more usable distinct readers',
          'global':dict(rows=len(obs),readers=len({x[4] for x in obs}),case_ids=len(refs),
                cancers455=sum(y[0] for y in refs.values()),cancers365=sum(y[1] for y in refs.values()),
                ffdm_readings=len(reads),ffdm_case_ids=len(digital),sfm_readings=len(obs)-len(reads)),
          'by_arm':{},'overlap_with_primary':{}}
    eligibility=[]
    for s in ARMS:
        summary,ids,readers=summarize_arm(s,obs,reads,refs)
        flow['by_arm'][s]=summary
        if s==MAIN:
            basecases=ids;basereaders=readers
        else:
            flow['overlap_with_primary'][s]=dict(shared_cases=len(basecases&ids),shared_readers=len(basereaders&readers))
        eligibility.extend((s,k) for k in sorted(ids))
    write_csv(dest/'eligibility.csv',['arm','case_key'],eligibility)
    main=flow['by_arm'][MAIN]
    require(main['estimable_ordered_pairs']>0,'no estimable pairs')
    with (out / "flow.json").open("x", encoding="utf8") as handle:
        json.dump(flow, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return flow
