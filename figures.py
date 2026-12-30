"""Render the case flow, paired recall and sensitivity figures from aggregate CSVs."""
import argparse
import csv
import os
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon
from matplotlib.lines import Line2D


WIDTH = 178/25.4*72
NAMES = ('Fig1_case_selection', 'Fig2_paired_recall', 'Fig3_sensitivity')


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def rows(folder, stem):
    with (folder/(stem+'.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def num(d, key):
    return float(d[key])


def signed(x):
    return f'{float(x):+.2f}'.replace('-', '−')


def tick(x):
    return str(x).replace('-', '−')


class Data:
    def __init__(self, folder):
        self.main = rows(folder, 'primary')[0]
        self.flow = rows(folder, 'flow')[0]
        self.diag = rows(folder, 'diagnostics')[0]
        self.panels = rows(folder, 'panels')
        self.pairs = [r for r in rows(folder, 'pairs') if r['scenario']=='main']
        self.sc = {r['scenario']:r for r in rows(folder, 'sensitivity')}
        self.inf = {r['kind']:r for r in rows(folder, 'influence_summary')}
        m = self.main
        check(len(self.pairs) == int(m['pairs']) and len(self.sc)==9, 'scenario or pair count')
        check(len({(r['panel'], r['i'], r['j']) for r in self.pairs})==len(self.pairs), 'duplicate pair')
        check(all(v['pairs'] == m['pairs'] and v['readers'] == m['readers'] for v in self.sc.values()),
              'scope changed')
        for k in ['total_a_cancer_pct','total_b_cancer_pct','first_cancer_pct','delta']:
            col = 'd' if k=='delta' else k
            check(abs(sum(num(x,col) for x in self.pairs)/len(self.pairs)-num(m,k))<1e-8,'original means')
        check(abs(num(m,'total_a_cancer_pct')-num(m,'total_b_cancer_pct')-num(m,'delta'))<1e-8, 'primary contrast')
        check(abs(num(m,'only_a_pp')-num(m,'only_b_pp')-num(m,'delta'))<1e-8, 'decomposition')
        for r in self.pairs:
            check(abs(num(r,'K')-num(r,'b_cancer')-num(r,'b_noncancer'))<1e-8 and
                  num(r,'K')==num(r,'a_cancer')+num(r,'a_noncancer'), 'unequal budgets')


INK = '#142D40'
MUTE = '#405563'
BLUE = '#006DA6'
RUST = '#A44810'
BASE = '#D5E0E6'
LIGHT = '#CBD6DD'
PALE = '#F1F6F9'
WHITE = '#FFFFFF'
FONT = {'font.family':'DejaVu Sans', 'text.color':INK, 'pdf.fonttype':42, 'pdf.use14corefonts':False,
        'svg.fonttype':'none', 'svg.hashsalt':'VIPER-S5-v1', 'figure.facecolor':WHITE,
        'savefig.facecolor':WHITE, 'savefig.bbox':None, 'text.usetex':False}
W = WIDTH


class Plot:
    # Absolute point coordinates keep all sizes fixed at final publication width.
    def __init__(self, height):
        self.fig = plt.figure(figsize=(W/72,height/72),dpi=144)
        self.ax = self.fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(height,0))
        self.ax.set_axis_off()
        self.labels = []

    def text(self, x,y,s,size=9.5,c=INK,b=False,ha='left'):
        t = self.ax.text(x,y,s,fontsize=size*0.86,ha=ha,va='center',color=c,
                         weight='bold' if b else 'normal',zorder=6)
        self.labels.append(t)

    def line(self,x,y,x1,y1,c=LIGHT,lw=.6,ls='-',z=1):
        self.ax.add_line(Line2D([x,x1],[y,y1],lw=lw,c=c,ls=ls,solid_capstyle='butt',zorder=z))

    def box(self,x,y,w,h,c,z=2):
        self.ax.add_patch(Rectangle((x,y),w,h,color=c,linewidth=0,zorder=z))

    def dot(self,x,y,r,c,fill=True):
        self.ax.add_patch(Circle((x,y),r,facecolor=c if fill else WHITE,
                                edgecolor=c,lw=.65 if fill else 1.15,zorder=4))

    def diamond(self,x,y,c):
        self.ax.add_patch(Polygon([(x-4.4,y),(x,y-4.4),(x+4.4,y),(x,y+4.4)],ec=c,fc=c,lw=.6,zorder=5))

    def head(self,letter,label,y):
        self.text(8,y,letter,13,b=True)
        self.text(27,y,label,11.1,b=True)

    def scale(self,fn,values,top,bottom):
        for v in values:
            x=fn(v)
            self.line(x,top,x,bottom,MUTE if v==0 else LIGHT,.9 if v==0 else .45,
                      (0,(3,2)) if v==0 else '-',z=1)
            self.line(x,bottom,x,bottom-3,MUTE,.7,z=3)
            self.text(x,bottom+10,tick(v),9,MUTE,ha='center')
        self.line(fn(values[0]),bottom,fn(values[-1]),bottom,MUTE,.7,z=3)

    def interval(self,fn,y,lo,hi,color,style='-'):
        l,r=fn(lo),fn(hi)
        self.line(l,y,r,y,color,1.55,style,z=3)
        for x in (l,r):
            self.line(x,y-3.8,x,y+3.8,color,1.05,z=3)

    def save(self,dest,stub):
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        boxes=[]
        for t in self.labels:
            b=t.get_window_extent(renderer)
            check(self.fig.bbox.contains(*b.p0) and self.fig.bbox.contains(*b.p1),'clipping '+t.get_text())
            for old,bb in boxes:
                check(not b.overlaps(bb), 'label collision '+t.get_text()+' and '+old)
            boxes.append((t.get_text(),b))
        self.fig.savefig(dest/(stub+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
        self.fig.savefig(dest/(stub+'.svg'),metadata={'Date':None})
        self.fig.savefig(dest/(stub+'.png'),dpi=600)
        plt.close(self.fig)
        return len(boxes)


def swarm(xvalues, pitch):
    # No horizontal jitter. Only the stacking order encodes ties and near ties.
    used=[]
    for x in sorted(xvalues):
        for i in range(200):
            offset=(i+1)//2 * pitch * (-1 if i%2 else 1)
            if all((x-u)**2+(offset-v)**2 >= (pitch-.01)**2 for u,v in used):
                used.append((x,offset))
                break
        else:
            raise RuntimeError('crowded strip')
    mid=(max(v for _,v in used)+min(v for _,v in used))/2
    return [(u,v-mid) for u,v in used]


def main_plot(data,dest):
    m=data.main
    g=Plot(413)
    g.head('A','Recall recommendations among cases with cancer',14)
    start,end=146,446
    pct=lambda v:start+(end-start)*v/100
    g.scale(pct,[0,20,40,60,80,100],30,114)
    first=num(m,'first_cancer_pct')
    for y,lab,key,shade in [(45,'First reader alone','first_cancer_pct',INK),
                             (72,'A   Independent second read','total_a_cancer_pct',BLUE),
                             (99,'B   First-reader ranking','total_b_cancer_pct',RUST)]:
        total=num(m,key)
        g.text(9,y,lab,9.45,shade,b=(y!=45))
        g.box(start,y-8.7,pct(first)-start,17.4,BASE)
        if y!=45:
            g.box(pct(first),y-8.7,pct(total)-pct(first),17.4,shade)
        g.text(W-9,y,f'{total:.1f}%',10.25,shade,True,'right')
    g.text((start+end)/2,139,'Mean percentage of cancer cases recommended for recall',9.4,MUTE,ha='center')
    g.line(9,153,W-9,153,LIGHT,.9)
    g.head('B','Paired differences by reader panel',169)
    g.text(W-9,169,'One dot per ordered pair',9.2,MUTE,ha='right')
    px=lambda v: 95 + (v+20)*(477-95)/40
    g.scale(px,list(range(-20,21,5)),184,379)
    seen=0
    for idx,p in enumerate(data.panels):
        rows=[x for x in data.pairs if x['panel']==p['panel']]
        y=204+41*idx
        g.text(9,y-5,'Panel '+p['panel'],9.7,b=True)
        g.text(9,y+7,f"{len(rows)} pairs",9,MUTE)
        points=swarm([px(num(row,'d')) for row in rows],5.6)
        check(len(points)==int(p['estimable_pairs']) and max(abs(v) for _,v in points)<18,'pair strip')
        for x,off in points:
            g.dot(x,y+off,2.10,INK)
        seen+=len(points)
        g.line(9,y+20.5,W-9,y+20.5,LIGHT,.45)
    check(seen==int(m['pairs']),'pair dots')
    y=361
    g.text(9,y,'Mean (95% CI)',9.7,BLUE,True)
    g.interval(px,y,num(m,'lower'),num(m,'upper'),BLUE)
    g.diamond(px(num(m,'delta')),y,BLUE)
    lab=f"{signed(m['delta'])} ({signed(m['lower'])} to {signed(m['upper'])})"
    g.box(px(7.1),y-7,118,14,WHITE)
    g.text(px(7.4),y,lab,9.35,BLUE,True)
    g.text((px(-20)+px(20))/2,403,'A minus B (percentage points)',9.6,MUTE,ha='center')
    return g.save(dest,NAMES[1])


def sensitivity(data,dest):
    # Show fixed-sample differences separately from the various diagnostic ranges.
    g=Plot(426)
    x=lambda v:205+(v+2)*20.8
    m=data.main
    g.head('A','Matched recall across prespecified analyses',14)
    g.text(9,36,'Analysis',9.25,MUTE,True)
    g.text(165,36,'Cases (cancer)',9.2,MUTE,True,'center')
    g.text(309,36,'A minus B (percentage points)',9.25,MUTE,True,'center')
    g.text(W-10,36,'Estimate',9.25,MUTE,True,'right')
    g.line(9,46,W-9,46,MUTE,.6)
    g.box(8,47,W-16,23,PALE,z=.25)
    vals=[-2,0,2,4,6,8]
    g.scale(x,vals,47,260)
    entries=[
        (58,'main','Primary, fixed readers'),
        (84,'complete','Complete panel readings'),
        (104,'nozero','Omit nonrecalls scored 0'),
        (124,'noupper','Omit recalls scored 201'),
        (144,'ref365','365-day reference')]
    g.line(9,157,W-9,157,LIGHT)
    g.text(9,169,'Overlapping VIPER substudies',9.7,b=True)
    for i,name in enumerate(['screeningMedP','screeningHighP','challengeMedP','challengeHighP']):
        entries.append((187+i*20,name,name))
    check({r[1] for r in entries}==set(data.sc),'sensitivity omissions')
    for y,key,label in entries:
        row=data.sc[key]
        main=key=='main'
        c=BLUE if main else INK
        g.text(9,y,label,9.1,c,main)
        g.text(165,y,f"{row['cases']} ({row['cancers']})",9.3,c,main,'center')
        if main:
            g.interval(x,y,num(m,'lower'),num(m,'upper'),c)
            g.diamond(x(num(row,'delta')),y,c)
        else:
            g.dot(x(num(row,'delta')),y,2.8,c,fill=y<157)
        g.text(W-10,y,signed(row['delta']),9.7,c,main,'right')
    g.text(9,271,'Only the primary estimate has a 95% CI.',9,MUTE)
    g.line(9,285,W-9,285,LIGHT,.9)
    g.head('B','Descriptive ranges',301)
    g.text(309,301,'A minus B (percentage points)',9.25,MUTE,True,'center')
    g.text(W-10,301,'Limits',9.25,MUTE,True,'right')
    g.scale(x,vals,315,403)
    for i,(label,v,lo,hi) in enumerate([
            ('Extreme allocations of tied scores',m,'low','high'),
            ('Leave one reader out',data.inf['reader'],'min_delta','max_delta'),
            ('Leave one panel out',data.inf['panel'],'min_delta','max_delta'),
            ('Resample cases, reweight readers',data.diag,'joint_p025','joint_p975')]):
        y=326+i*21
        a,b=num(v,lo),num(v,hi)
        c=RUST if i==3 else INK
        g.text(9,y,label,9.4,c,i==3)
        g.interval(x,y,a,b,c,'--' if i==3 else '-')
        if i==3:
            g.dot(x(num(v,'joint_median')),y,2.75,c,False)
        g.text(W-10,y,f'{signed(a)} to {signed(b)}',9.05,c,i==3,'right')
    return g.save(dest,NAMES[2])


def flow_plot(data, dest):
    """Rebuild the study selection diagram using only aggregate denominators."""
    f = {k: int(v) for k, v in data.flow.items()}
    m = data.main
    outside = f['rows'] - f['primary_all_modality_rows']
    film = f['primary_all_modality_rows'] - f['primary_ffdm_rows']
    other = sum(int(data.sc[k]['readings']) for k in
                ('screeningMedP', 'screeningHighP', 'challengeMedP', 'challengeHighP'))
    check(f['ffdm_readings'] + f['sfm_readings'] == f['rows'], 'modality totals')
    check(outside == other + f['sfm_readings'] - film, 'substudy totals')
    check(int(m['readings']) == f['primary_ffdm_rows'] ==
          sum(int(p['readings']) for p in data.panels), 'readings')
    cases, cancer = int(m['cases']), int(m['cancers'])
    check(cases == f['primary_ffdm_cases'] == f['primary_paired_unique_cases']
          == f['primary_all_modality_cases'] - f['primary_only_sfm_cases'], 'cases')
    check(cancer == f['primary_paired_unique_cancers455'] ==
          cases - f['primary_paired_unique_noncancers455'], 'reference')
    check(int(m['pairs']) == 2 * f['primary_unordered_pairs'] ==
          f['primary_estimable_ordered_pairs'], 'reader pairs')
    check(len(data.panels) == f['panels'] == 4 and
          sum(int(p['readers']) for p in data.panels) == int(m['readers']), 'panels')
    g = Plot(351)
    def box(col, row, title, lines, highlight=False):
        x = 9 if col == 0 else W - 234
        y = 9 + row * 89
        g.box(x, y, 225, 66, BLUE if highlight else PALE)
        ink = WHITE if highlight else INK
        g.text(x + 112.5, y + 25 - 7*(len(lines)-1), title, 11.2, ink, True, 'center')
        for i, line in enumerate(lines):
            g.text(x + 112.5, y + 42 - 7*(len(lines)-1) + 14*i, line, 10.7, ink, ha='center')
    def arrow(x, y, x1, y1):
        g.ax.annotate('', xy=(x1, y1), xytext=(x, y), arrowprops=dict(
            arrowstyle='-|>', color=MUTE, lw=1, mutation_scale=10))
    for i in range(3):
        arrow(121.5, 75+89*i, 121.5, 98+89*i)
    for i in range(2):
        g.line(234, 42+89*i, W-234, 42+89*i, MUTE, 1, '--')
        arrow(234, 220+89*i, W-234, 220+89*i)
    box(0, 0, 'VIPER public dataset',
        [f"{f['rows']:,} interpretations, {f['case_ids']:,} case IDs"])
    box(1, 0, 'Other VIPER substudies', [f'{outside:,} interpretations excluded'])
    box(0, 1, 'screeningLowP substudy',
        [f"{f['primary_all_modality_rows']:,} interpretations, {f['primary_all_modality_cases']:,} case IDs"])
    film_only = f['primary_only_sfm_cases']
    box(1, 1, 'Screen-film mammography', [f'{film:,} interpretations excluded',
        f"{film_only:,} case ID{'s' if film_only != 1 else ''} with film readings only"])
    box(0, 2, 'Full-field digital mammography',
        [f'Included case IDs (n = {cases:,})', f"{int(m['readings']):,} interpretations"], True)
    box(1, 2, f"{m['days']}-day reference standard",
        [f'{cancer:,} cases with cancer', f'{cases-cancer:,} cases without cancer'])
    box(0, 3, 'Within-panel comparisons', [f"{m['readers']} readers in {f['panels']} panels",
        f"{f['primary_unordered_pairs']} distinct reader pairs"])
    box(1, 3, f"Ordered reader pairs (n = {m['pairs']})", ['Each pair evaluated in both orders'], True)
    return g.save(dest, NAMES[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    target = args.output.resolve()
    root = Path(__file__).resolve().parent
    check(not target.is_relative_to(root), 'Use an output directory outside the repository.')
    check(not target.is_relative_to(args.results.resolve()), 'Keep figures separate from results.')
    target.mkdir(parents=True, exist_ok=True)
    check(not any(target.iterdir()), 'Choose an empty output directory.')
    data = Data(args.results)
    with mpl.rc_context(FONT):
        for draw in (flow_plot, main_plot, sensitivity):
            draw(data, target)
    print('Rendered Figures 1–3 as PDF, SVG and 600 dpi PNG.')


if __name__ == '__main__':
    main()
