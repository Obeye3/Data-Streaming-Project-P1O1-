"""Figures and tables of the report, built only from the CSV files in results/.

Run from this folder: python figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import NullLocator
from scipy import stats

from runs import DATASETS, summary, v

for _d in ("fig", "tab"):
    Path(_d).mkdir(exist_ok=True)
_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ('Arial', 'Liberation Sans', 'DejaVu Sans') if f in _fonts)
ACC,BLU,INK,GR='#B34700','#3B6EA8','#1F2328','#8A929B'
plt.rcParams.update({'font.family':FONT,'font.size':10.5,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
 'axes.edgecolor':'#9AA1A9','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.8,'mathtext.fontset':'dejavusans'})
NAME=dict(annthyroid='Annthyroid',satellite='Satellite',mammography='Mammography',shuttle='Shuttle',smtp='SMTP')
AB=summary("ablation")
def diff(d,c):
    D=v(d,c)-v(d); h=stats.t.ppf(.975,29)*stats.sem(D); return D.mean(),h
def save(f,n): f.savefig(f'fig/{n}.pdf'); f.savefig(f'fig/{n}.png',dpi=170); plt.close(f)

# 1 depth limit
w=np.geomspace(256,8192,400); f,ax=plt.subplots(figsize=(4.6,3.05))
ax.plot(w,np.log2(w/32),color=BLU,lw=2); ax.plot(w,np.log2(w/32)/2,color=ACC,lw=2)
ax.step(w,np.floor(.5*np.log2(w/32)+1+1e-9),color=GR,lw=1.3,ls=(0,(4,2)),where='post')
ax.axvline(2048,color='#C9CED4',lw=1,zorder=0)
for y,c in((6,BLU),(3,ACC),(4,GR)): ax.plot(2048,y,'o',color=c,ms=6.5,mec='white')
ax.text(1000,5.95,'paper, $\\log_2(\\omega/\\eta)$',color=BLU,ha='right'); ax.text(2350,2.45,'code, $\\log_4(\\omega/\\eta)$',color=ACC)
ax.text(2250,4.72,'average depth\nderived in the paper',color='#6B737C',fontsize=9,va='center')
for y,c,t in((6,BLU,'6'),(3,ACC,'3'),(4,'#6B737C','4')): ax.text(1880,y+.12,t,color=c,ha='right',fontweight='bold')
ax.set_xscale('log',base=2); ax.set_xticks([256,512,1024,2048,4096,8192],['256','512','1024','2048','4096','8192']); ax.xaxis.set_minor_locator(NullLocator())
ax.set_ylim(0,8.4); ax.set_xlabel('Window size $\\omega$ (with $\\eta=32$)'); ax.set_ylabel('Tree depth'); ax.grid(axis='y',color='#ECEEF0'); ax.set_axisbelow(True)
f.tight_layout(pad=.4); save(f,'depth_limit')

# 2 paired effect of the depth formula
f,ax=plt.subplots(figsize=(4.6,2.9)); rng=np.random.default_rng(1)
for i,d in enumerate(DATASETS[::-1]):
    D=v(d,{'paper_depth':True})-v(d); m,h=diff(d,{'paper_depth':True}); sig=AB[d,'paper_depth','True']['significant']=='yes'
    ax.plot(D,i+rng.uniform(-.2,.2,30),'o',ms=3,color='#C3C9CF',mec='none'); ax.errorbar(m,i,xerr=h,color=ACC,lw=2,capsize=3.5,marker='o',ms=7,mfc=ACC if sig else 'white',mew=1.6)
    ax.text(.203,i,f'{m:+.3f}',va='center',ha='left',color=ACC if sig else '#6B737C',fontweight='bold' if sig else 'normal')
ax.axvline(0,color=INK,lw=.9); ax.set_yticks(range(5),[NAME[d] for d in DATASETS[::-1]]); ax.set_xlim(-.12,.2); ax.set_xlabel('AUC with $\\log_2$ minus AUC with $\\log_4$'); ax.tick_params(axis='y',length=0)
ax.grid(axis='x',color='#ECEEF0'); ax.set_axisbelow(True); f.tight_layout(pad=.4); f.subplots_adjust(right=.88); save(f,'depth_effect')

# 3 sensitivity
f,axs=plt.subplots(2,5,figsize=(8.9,4.15),sharey='col')
for row,(p,vals,dv,lab) in enumerate([('window_size',[256,512,1024,2048,4096,8192],2048,'Window size $\\omega$'),('max_leaf_samples',[8,16,32,64,128],32,'Leaf size $\\eta$')]):
    for j,d in enumerate(DATASETS):
        ax=axs[row,j]; M=[(0,0) if x==dv else diff(d,{p:x}) for x in vals]; x=np.arange(len(vals))
        ax.axhline(0,color=GR,lw=.9); ax.plot(x,[m for m,_ in M],color=BLU,lw=1.5)
        for xi,val,(m,h) in zip(x,vals,M):
            if val==dv: ax.plot(xi,0,'D',color=INK,ms=5.5,zorder=4); continue
            sg=AB[d,p,str(val)]['significant']=='yes'; c=ACC if sg else BLU
            ax.errorbar(xi,m,yerr=h,color=c,lw=1.4,capsize=2.5,marker='o',ms=6,mfc=c if sg else 'white',mew=1.3,zorder=3)
        ax.set_xticks(x,[str(a) for a in vals],fontsize=9,rotation=60 if row==0 else 0); ax.set_xlabel(lab,fontsize=10); ax.tick_params(axis='y',labelsize=9); ax.grid(axis='y',color='#ECEEF0'); ax.set_axisbelow(True)
        if row==0: ax.set_title(NAME[d],fontsize=11,fontweight='bold')
for a in axs[:,0]: a.set_ylabel('AUC change')
f.tight_layout(pad=.5,h_pad=1.1,w_pad=.45); save(f,'sensitivity')

# 4 threshold
f,axs=plt.subplots(1,5,figsize=(8.9,2.45)); O=[1024,1800,1948,2048,2200,2600,4096]
for ax,d in zip(axs,DATASETS):
    x=np.arange(len(O)); M=[(0,0) if o==2048 else diff(d,{'window_size':o}) for o in O]
    ax.axhline(0,color=GR,lw=.9); ax.axvline(2.5,color='#6B737C',lw=1,ls='--'); ax.plot(x,[m for m,_ in M],color=BLU,lw=1.5)
    for xi,o,(m,h) in zip(x,O,M): ax.plot(xi,0,'D',color=INK,ms=5.5,zorder=4) if o==2048 else ax.errorbar(xi,m,yerr=h,color=BLU,lw=1.2,capsize=2,marker='o',ms=4.5)
    m,h=diff(d,{'max_depth':3}); ax.errorbar(3.0,m,yerr=h,color=ACC,lw=1.7,capsize=3,marker='s',ms=6.5,mfc='white',mew=1.6,zorder=5)
    ax.set_title(NAME[d],fontsize=11,fontweight='bold'); ax.set_xticks(x,map(str,O),rotation=60,fontsize=8.5); ax.tick_params(axis='y',labelsize=9); ax.set_xlabel('Window size $\\omega$',fontsize=10); ax.grid(axis='y',color='#ECEEF0'); ax.set_axisbelow(True)
axs[0].set_ylabel('AUC change'); f.tight_layout(pad=.5,w_pad=.45); save(f,'threshold')

# tables
pub=dict(annthyroid=.685,satellite=.651,mammography=.854,shuttle=.992,smtp=.861)
def pf(p): p=float(p); return '$<$.001' if p<.001 else f'{p:.3f}'
with open('tab/depth.tex','w') as g:
    for d in DATASETS:
        a,b=v(d),v(d,{'paper_depth':True}); g.write(f"{NAME[d]} & {pub[d]:.3f} & {np.median(a):.3f} & {np.median(b):.3f} & {a.mean():.3f} & {b.mean():.3f} & {pf(AB[d,'paper_depth','True']['p_holm'])} \\\\\n")
    g.write('\\bottomrule\n')
with open('tab/trees.tex','w') as g:
    for d in DATASETS:
        c=lambda t:f"{float(AB[d,'num_trees',t]['mean_diff']):+.3f}".replace('-','$-$').replace('+','$+$')+('$^*$' if AB[d,'num_trees',t]['significant']=='yes' else '')
        g.write(f"{NAME[d]} & {c('8')} & {c('128')} & {v(d).std(ddof=1):.3f} & {v(d,{'num_trees':128}).std(ddof=1):.3f} \\\\\n")
    g.write('\\bottomrule\n')

# ---- benchmark (B) ----
import csv
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[2]
METHODS = ['oifor', 'asdifor', 'hst', 'rrcf', 'loda']
LABEL = dict(oifor='oIFOR', asdifor='asdIFOR', hst='HST', rrcf='RRCF', loda='LODA')
COL = dict(oifor=ACC, asdifor=BLU, hst='#4C8C6B', rrcf='#6B4E9B', loda='#8A929B'); MK = dict(oifor='o', asdifor='s', hst='^', rrcf='D', loda='X')
BD = ['satellite', 'annthyroid', 'nyc_taxi_shingle', 'mammography', 'shuttle', 'smtp', 'mulcross', 'fraud', 'forestcover', 'http', 'donors']
BN = dict(NAME, nyc_taxi_shingle='NYC Taxi', mulcross='Mulcross', fraud='Fraud', forestcover='ForestCover', http='Http', donors='Donors')
SIZE = dict(satellite=6435, annthyroid=7200, nyc_taxi_shingle=10273, mammography=11183, shuttle=49097, smtp=95156, mulcross=262144, fraud=284807, forestcover=286048, http=567498, donors=619326)
# Table 4 of the paper
PUB = {}
with (ROOT / 'results/stationary_reference_paper.csv').open(newline='') as h:
    _p = {(r['dataset'], r['method']): r for r in csv.DictReader(h)}
for d in BD:
    PUB[d] = [float(_p[d, m]['paper_median_auc']) for m in METHODS]
_a, _t = defaultdict(dict), defaultdict(dict)
with (ROOT / 'results/stationary_reproduction.csv').open(newline='') as h:
    for r in csv.DictReader(h):
        _a[r['dataset'], r['method']][int(r['seed'])] = float(r['auc']); _t[r['dataset'], r['method']][int(r['seed'])] = float(r['time'])
COMMON = {d: sorted(set.intersection(*[set(_a[d, m]) for m in METHODS])) for d in BD}
med = lambda t, d, m: float(np.median([t[d, m][s] for s in COMMON[d]]))

f, (ax, bx) = plt.subplots(1, 2, figsize=(8.9, 3.35), gridspec_kw=dict(width_ratios=[1, 1.35]))
ax.plot([0, 1.02], [0, 1.02], color='#C9CED4', lw=1, zorder=0)
for k, m in enumerate(METHODS):
    ax.plot([PUB[d][k] for d in BD], [med(_a, d, m) for d in BD], MK[m], color=COL[m], ms=6.5, mec='white', mew=.7, label=LABEL[m])
ax.set_xlabel('Published median AUC'); ax.set_ylabel('Our median AUC'); ax.set_xlim(-.02, 1.04); ax.set_ylim(-.02, 1.04); ax.legend(frameon=False, fontsize=9, loc='upper left', handletextpad=.1, borderpad=0)
ax.grid(color='#ECEEF0'); ax.set_axisbelow(True)
x = [SIZE[d] for d in BD]; off = dict(oifor=-.03, asdifor=.03, hst=-.10, rrcf=0, loda=.10)
for m in METHODS:
    y = [med(_t, d, m) for d in BD]; bx.plot(x, y, MK[m], color=COL[m], ms=7 if m == 'oifor' else 6, mec='white', mew=.7)
    bx.text(x[-1] * 1.1, y[-1] * 10 ** off[m], LABEL[m], color=COL[m], va='center', fontweight='bold' if m == 'oifor' else 'normal')
bx.set_xscale('log'); bx.set_yscale('log'); bx.set_xlim(5500, 1550000); bx.set_xlabel('Points in the dataset'); bx.set_ylabel('Time for the whole stream (s)')
bx.set_xticks([10000, 100000], ['10,000', '100,000']); bx.set_yticks([10, 100, 1000, 10000], ['10', '100', '1,000', '10,000']); bx.grid(color='#ECEEF0'); bx.set_axisbelow(True)
f.tight_layout(pad=.5, w_pad=1.6); save(f, 'benchmark')

with open('tab/benchmark.tex', 'w') as g:
    for d in BD:
        o = [med(_a, d, m) for m in METHODS]; best = max(o)
        cells = [(f'\\textbf{{{a:.3f}}}' if a == best else f'{a:.3f}') + f' & {p:.3f}' for a, p in zip(o, PUB[d])]
        g.write(f'{BN[d]} & {len(COMMON[d])} & ' + ' & '.join(cells) + ' \\\\\n')
    g.write('\\bottomrule\n')
with open('tab/time.tex', 'w') as g:
    for d in BD:
        o = [med(_t, d, m) for m in METHODS]; sec = sorted(o)[1]
        g.write(f'{BN[d]} & ' + ' & '.join(f'\\textbf{{{a:,.1f}}}' if a == min(o) else (f'{a:,.0f}' if a >= 1000 else f'{a:,.1f}') for a in o) + f' & {sec / o[0]:.1f}$\\times$ \\\\\n')
    g.write('\\bottomrule\n')

# ---- extension (C) ----
SET = ['default', 'short', 'long', 'mixed']; SC = dict(default='#6B737C', short='#4C8C6B', long=BLU, mixed=ACC); SN = dict(default='Default', short='Short', long='Long', mixed='Mixed')
def runs_of(path):
    out = defaultdict(dict)
    with (ROOT / path).open(newline='') as h:
        for r in csv.DictReader(h): out[r['dataset'], r['setting']][int(r['seed'])] = (float(r['global_auc']), float(r['mean_post_drift_auc'] or 'nan'))
    return out
E3 = runs_of('results/person_c/extension_runs.csv'); E30 = runs_of('results/extension_30seeds/extension_runs.csv')
EXT = {'insects': E3, 'synthetic_drift': E30, 'satellite': E30}
f, axs = plt.subplots(1, 4, figsize=(8.9, 2.75), gridspec_kw=dict(width_ratios=[.75, .75, .75, 2.3])); rng = np.random.default_rng(3)
for ax, (d, n) in zip(axs, [('insects', 'INSECTS (3 seeds)'), ('synthetic_drift', 'Synthetic (30)'), ('satellite', 'Satellite (30)')]):
    for i, s in enumerate(SET[::-1]):
        a = np.array([z[0] for z in EXT[d][d, s].values()]); ax.plot(a, i + rng.uniform(-.16, .16, len(a)), 'o', ms=3, color=SC[s], alpha=.35, mec='none')
        ax.plot(np.median(a), i, 'o', ms=7, color=SC[s], mec='white'); ax.annotate(f'{np.median(a):.3f}', (np.median(a), i), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8.5, color=SC[s])
    ax.set_yticks(range(4), [SN[s] for s in SET[::-1]] if d == 'insects' else []); ax.tick_params(axis='y', length=0); ax.set_ylim(-.5, 3.6); ax.set_title(n, fontsize=10, fontweight='bold'); ax.set_xlabel('AUC'); ax.tick_params(axis='x', labelsize=8.5)
    ax.grid(axis='x', color='#ECEEF0'); ax.set_axisbelow(True)
cur = defaultdict(list)
with (ROOT / 'results/person_c/extension_local_auc.csv').open(newline='') as h:
    for r in csv.DictReader(h):
        if r['dataset'] == 'insects': cur[r['setting']].append((int(r['sample_center']), float(r['median_auc'])))
ax = axs[3]
for s, lw in (('default', 1), ('long', 1.6), ('mixed', 1.6)):
    q = np.array(cur[s]); ax.plot(q[:, 0] / 1000, q[:, 1], color=SC[s], lw=lw, label=SN[s])
for p in (51.255, 74.381, 100.944, 142.291, 152.207): ax.axvline(p, color='#6B737C', lw=.8, ls=':')
ax.set_title('INSECTS, AUC over 5,000 points', fontsize=10, fontweight='bold'); ax.set_xlabel('Position in the stream (thousands of points)'); ax.set_ylim(.3, 1.02); ax.set_xlim(0, 213); ax.tick_params(labelsize=8.5)
ax.legend(frameon=False, fontsize=8.5, ncols=3, loc='lower right', borderpad=0, handlelength=1.4, columnspacing=1); ax.grid(axis='y', color='#ECEEF0'); ax.set_axisbelow(True)
f.tight_layout(pad=.4, w_pad=.6); save(f, 'extension')

def holm(p):
    o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate(np.array(p)[o] * np.arange(len(p), 0, -1))); return q
print('extension, mixed minus the other settings (30 seeds)')
for d in ('synthetic_drift', 'satellite'):
    for k, nm in ((0, 'global'), (1, 'after drift')):
        if d == 'satellite' and k: continue
        g = {s: np.array([E30[d, s][i][k] for i in range(30)]) for s in SET}
        ps = [stats.wilcoxon(g['mixed'], g[s]).pvalue for s in SET[:3]]
        print(d, nm, {s: (round(float(np.median(g[s])), 3), round(float(g[s].mean()), 3), round(float(g[s].std(ddof=1)), 3)) for s in SET}, [(s, round(float((g['mixed'] - g[s]).mean()), 4), int((g['mixed'] > g[s]).sum()), f'{q:.2g}') for s, q in zip(SET, holm(ps))])
        print('   long vs default', round(float((g['long'] - g['default']).mean()), 4), int((g['long'] > g['default']).sum()), stats.wilcoxon(g['long'], g['default']).pvalue)

# ---- INSECTS table (C) ----
import shutil
shutil.copy(ROOT / 'figures/person_c_figure7.pdf', 'fig/insects_figure7.pdf')
with (ROOT / 'results/person_c/insects_reference_comparison.csv').open(newline='') as h:
    I = {(r['model'], r['features']): r for r in csv.DictReader(h)}
with open('tab/insects.tex', 'w') as g:
    for m in LABEL.values():
        a, b = I[m, '10'], I[m, '33']; c = lambda r, k: f'{float(r[k]):.3f}'
        g.write(f"{m} & {c(a, 'median_archive_local_auc')} & {c(a, 'median_reproduced_local_auc')} & {c(b, 'median_reproduced_local_auc')} & {c(a, 'mean_absolute_curve_difference')} & {c(b, 'mean_absolute_curve_difference')} \\\\\n")
    g.write('\\bottomrule\n')
with open('tab/extension.tex', 'w') as g:
    q = lambda D, d, s, k: f'{np.median([z[k] for z in D[d, s].values()]):.3f}'
    cols = [(E3, 'insects', 0), (E3, 'insects', 1), (E30, 'synthetic_drift', 0), (E30, 'synthetic_drift', 1), (E30, 'satellite', 0)]
    best = [max(q(D, d, s, k) for s in SET) for D, d, k in cols]
    for s in SET:
        c = [q(D, d, s, k) for D, d, k in cols]; g.write(SN[s] + ' & ' + ' & '.join(f'\\textbf{{{x}}}' if x == b else x for x, b in zip(c, best)) + ' \\\\\n')
    g.write('\\bottomrule\n')

# ---- ranks (B) ----
with (ROOT / 'results/stationary_rank_summary.csv').open(newline='') as h, open('tab/ranks.tex', 'w') as g:
    R = {r['method']: r for r in csv.DictReader(h)}
    for m in sorted(R, key=lambda m: float(R[m]['mean_auc_rank'])):
        g.write(f"{LABEL[m]} & " + ' & '.join(f'{float(R[m][k]):.2f}' for k in ('mean_auc_rank', 'paper_mean_auc_rank', 'mean_time_rank', 'paper_mean_time_rank')) + ' \\\\\n')
    g.write('\\bottomrule\n')

# ---- start of asdIFOR ----
Q = defaultdict(list)
with (ROOT / 'results/startup_cost.csv').open(newline='') as h:
    for r in csv.DictReader(h):
        Q[r['dataset'], r['method']].append((float(r['start_seconds']), float(r['rest_seconds'])))
with open('tab/startup.tex', 'w') as g:
    for d in BD:
        if (d, 'asdifor') in Q:
            a, o = np.median(Q[d, 'asdifor'], axis=0), np.median(Q[d, 'oifor'], axis=0)
            g.write(f"{BN[d]} & " + ' & '.join(f'{x:.1f}' for x in (a[0], o[0], a[1], o[1])) + ' \\\\\n')
    g.write('\\bottomrule\n')
