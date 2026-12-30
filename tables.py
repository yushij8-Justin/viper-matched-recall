"""Regenerate the three manuscript tables and reader-pair supplement locally."""
import argparse
import csv
import io
import os
from pathlib import Path
from engine import require as check


def rows(file):
    with (source/(file+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def rate(x,n=2): return f'{float(x):.{n}f}'
def pp(x): return f'{float(x):+.2f}'.replace('-','−')

def grid(body):
    data=[body[0],['---']+['---:']*(len(body[0])-1),*body[1:]]
    return '\n'.join('| '+' | '.join(row)+' |' for row in data)

def exhibits():
    m={r['measure']:r for r in rows('measures') if r['subset']=='all_estimable'}
    a=[['Panel','Readings','Cases','Cancer','All five','Gaps','Pairs']]
    for r in rows('panels'):
        a.append([r[k] for k in 'panel readings paired_cases paired_cancers455 all_five_readers_cases observed_union_grid_gaps estimable_pairs'.split()])
    b=[['Recommendation','Cancer, n','Cancer, %','Noncancer, n','Noncancer, %']]
    for code,name in [('first','First reader'),('both','Added by both'),('only_a','Added by A alone'),
                      ('only_b','Added by B alone'),('a','All additions by A'),('b','All additions by B'),
                      ('total_a','Final list A'),('total_b','Final list B')]:
        b.append([name]+[rate(m[code+'_'+category]['mean'],
                 1 if category.endswith('pct') and code in ('first','total_a','total_b') else 2)
                 for category in ('cancer','cancer_pct','noncancer','noncancer_pct')])
    c=[['Analysis','Cases','Cancer','Shared cases','Shared readers','A, %','B, %','Δ, pp','Shift, pp']]
    order=['main','complete','nozero','noupper','ref365','screeningMedP','screeningHighP','challengeMedP','challengeHighP']
    labels=['Primary','All five','Exclude 0','Exclude 201','365 days','screeningMedP','screeningHighP','challengeMedP','challengeHighP']
    for key,name in zip(order,labels):
        r=next(r for r in rows('sensitivity') if r['scenario']==key)
        c.append([name,r['cases'],r['cancers'],r['shared_cases'],r['shared_readers'],
                  rate(r['total_a_cancer_pct'],1),rate(r['total_b_cancer_pct'],1),pp(r['delta']),
                  '—' if key=='main' else pp(r['change'])])
    return [a,b,c]

def supplementary():
    f=io.StringIO()
    keys='panel first_reader second_reader n C noncancer N K m r c overlap'.split()
    keys += [role+'_'+group for group in ['cancer','noncancer'] for role in
             ['first','a','b','both','only_a','only_b','total_a','total_b']]
    keys += ['d','low','high']
    output=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore',lineterminator='\n')
    output.writeheader()
    data=[r for r in rows('pairs') if r['scenario']=='main']
    check(len(data)==80,'pair count')
    for p in '1234':
        panel=[r for r in data if r['panel']==p]
        readers=sorted({r['i'] for r in panel})
        check(len(readers)==5 and len(panel)==20, 'pair coverage')
        for r in panel:
            output.writerow(dict(r,first_reader=readers.index(r['i'])+1,second_reader=readers.index(r['j'])+1))
    return f.getvalue()


if __name__=='__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    source=args.results.resolve(strict=True)
    dest=args.output.resolve()
    check(not dest.is_relative_to(Path(__file__).resolve().parent),'Use an external output directory')
    check(not dest.is_relative_to(source) and not args.output.is_symlink(),'Separate the tables from the results')
    dest.mkdir(parents=True,exist_ok=False)
    for i,tab in enumerate(exhibits(),1):
        (dest/f'Table_{i}.md').write_text(grid(tab)+'\n',encoding='utf8')
    (dest/'Supplementary_Table_S1.csv').write_text(supplementary(),encoding='utf8',newline='')
