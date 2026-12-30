"""Summarize paired stationary results; reproduce tables, rank tests and figures.

Usage from repository root: python -m src.analyze_stationary
One dataset is one statistical block. Seed medians are formed only from seeds
shared by all five methods; extra completed runs remain in the raw CSV.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS = ["satellite", "annthyroid", "nyc_taxi_shingle", "mammography", "shuttle", "smtp",
            "mulcross", "fraud", "forestcover", "http", "donors"]
METHODS = ["oifor", "asdifor", "hst", "rrcf", "loda"]
LABELS = {"oifor":"oIFOR", "asdifor":"asdIFOR", "hst":"HST", "rrcf":"RRCF", "loda":"LODA"}
D_LABELS = {"satellite":"Satellite", "annthyroid":"Annthyroid", "nyc_taxi_shingle":"NYC Taxi",
            "mammography":"Mammography", "shuttle":"Shuttle", "smtp":"SMTP", "mulcross":"Mulcross",
            "fraud":"Fraud", "forestcover":"Forestcover", "http":"HTTP", "donors":"Donors"}
COLORS = {"oifor":"#007f75", "asdifor":"#315d9e", "hst":"#c97221", "rrcf":"#873e9c", "loda":"#777777"}
MARKERS = dict(zip(METHODS, ["o", "s", "^", "D", "X"]))


def matched_results(raw):
    if raw.duplicated(["dataset", "method", "seed"]).any():
        raise ValueError("Duplicate dataset/method/seed keys")
    if set(raw.dataset) != set(DATASETS) or set(raw.method) != set(METHODS):
        raise ValueError("Expected all 11 datasets and five methods")
    if not np.isfinite(raw[["auc","time"]].to_numpy(dtype=float)).all() or not raw.auc.between(0, 1).all() or not (raw.time > 0).all():
        raise ValueError("Invalid AUC or runtime")
    chunks = []
    seed_plan = {}
    for ds in DATASETS:
        part = raw[raw.dataset == ds]
        seeds = set.intersection(*(set(part.loc[part.method == m, "seed"]) for m in METHODS))
        if not seeds:
            raise ValueError(f"No common seed for {ds}")
        seed_plan[ds] = sorted(int(s) for s in seeds)
        chunks.append(part[part.seed.isin(seeds)])
    return pd.concat(chunks, ignore_index=True), seed_plan


def friedman_nemenyi(matrix, metric, group, high_better, alpha=0.05):
    """Dataset-blocked Friedman and familywise Nemenyi pairwise tests."""
    n, k = matrix.shape
    values = matrix.to_numpy(dtype=float)
    stat, p = friedmanchisquare(*(values[:, j] for j in range(k)))
    ranks = matrix.rank(axis=1, method="average", ascending=not high_better)
    means = ranks.mean()
    se = np.sqrt(k * (k + 1) / (6 * n))
    cd = studentized_range.ppf(1-alpha, k, np.inf) / np.sqrt(2) * se
    pairs = []
    for first, second in itertools.combinations(matrix.columns, 2):
        diff = abs(means[first] - means[second])
        p_adj = float(studentized_range.sf(diff / se * np.sqrt(2), k, np.inf))
        pairs.append({"group":group,"metric":metric,"method_a":first,"method_b":second,
                      "abs_rank_difference":float(diff),"p_nemenyi":p_adj,"significant_0_05":p_adj < alpha})
    return {"group":group, "metric":metric,"n_datasets":n,"n_methods":k,
            "friedman_chi2":float(stat),"friedman_p":float(p),"critical_difference":float(cd),
            "mean_ranks":{m:float(v) for m,v in means.items()},"alpha":alpha,
            "interpretation":"Dataset blocks; asymptotic Friedman/Nemenyi. Timing inference is exploratory because hardware and concurrency differed."}, pairs


def save_figure(fig, figures, stem):
    fig.savefig(figures / f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(figures / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_auc(ours, paper, figures):
    fig, axes = plt.subplots(1,2, figsize=(12.2,7.1), sharey=True, layout="constrained")
    for ax, matrix, heading in zip(axes, (ours,paper),("Our reproduction", "Paper (Table 4)")):
        im=ax.imshow(matrix.to_numpy(),vmin=0,vmax=1,cmap="YlGnBu",aspect="auto")
        ax.set_title(heading,fontsize=13,weight="bold",pad=10)
        ax.set_xticks(range(len(METHODS)),[LABELS[m] for m in METHODS], rotation=30,ha="right")
        ax.set_yticks(range(len(DATASETS)),[D_LABELS[d] for d in DATASETS])
        for i in range(len(DATASETS)):
            for j in range(len(METHODS)):
                val=matrix.iloc[i,j]
                ax.text(j,i,f"{val:.3f}",ha="center",va="center",fontsize=9.5,color="white" if val>.68 else "#172b39")
        ax.tick_params(length=0)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.axhline(5.5,color="white",lw=2)
    fig.suptitle("Stationary detection performance: ROC-AUC",fontsize=16,weight="bold")
    fig.colorbar(im,ax=axes,shrink=.8,label="ROC-AUC (higher is better)")
    save_figure(fig,figures,"stationary_auc_comparison")


def plot_time(times, figures):
    fig, ax=plt.subplots(figsize=(11.4,6.8),layout="constrained")
    for m in METHODS:
        offset = {"hst":-.11, "loda":.11}.get(m,0)
        ax.scatter(times[m],np.arange(len(DATASETS))+offset,s=62,color=COLORS[m],marker=MARKERS[m],label=LABELS[m],zorder=3)
    ax.set_yticks(range(len(DATASETS)),[D_LABELS[d]+(" *" if d in ("http","donors") else "") for d in DATASETS])
    ax.invert_yaxis(); ax.set_xscale("log")
    ax.set_xlabel("Median elapsed learn-and-score time (seconds, log scale)")
    fig.suptitle("oIFOR is the fastest method on all 11 datasets",fontsize=15,weight="bold")
    ax.grid(axis="x",which="both",alpha=.22); ax.grid(axis="y",alpha=.11)
    ax.axhline(5.5,color="#999999",ls="--",lw=1)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=5,frameon=False)
    for spine in ("top","right","left"): ax.spines[spine].set_visible(False)
    ax.text(0,-.14,"* HTTP and Donors were run concurrently; large datasets used different CPU runtimes.",transform=ax.transAxes,fontsize=10,color="#595959")
    save_figure(fig,figures,"stationary_runtime")


def non_significant_groups(ordered, means, cd):
    groups=[]
    for i in range(len(ordered)):
        for j in range(i+1,len(ordered)):
            if means[ordered[j]]-means[ordered[i]] <= cd:
                groups.append(tuple(ordered[i:j+1]))
    return [g for g in groups if not any(set(g)<set(h) for h in groups)]


def plot_cd(result, figures):
    means=result["mean_ranks"]; cd=result["critical_difference"]
    ordered=sorted(means,key=means.get); groups=non_significant_groups(ordered,means,cd)
    fig,ax=plt.subplots(figsize=(10.5,4.6),layout="constrained")
    ax.set_xlim(.6,5.4); ax.set_ylim(-1.5,1.2); ax.axis("off")
    ax.plot([1,5],[0,0],color="#253748",lw=1.6)
    for x in range(1,6):
        ax.plot([x,x],[-.045,.045],color="#253748",lw=1.3); ax.text(x,-.1,str(x),ha="center",va="top",fontsize=11)
    for i,m in enumerate(ordered):
        x=means[m]; y=-.34-.18*i
        ax.plot([x,x],[-.15,y+.06],color=COLORS[m],lw=1.2,alpha=.75)
        ax.scatter([x],[0],s=45,color=COLORS[m],zorder=4)
        ax.text(x,y,f"{LABELS[m]} ({x:.2f})",ha="center",va="top",color=COLORS[m],fontsize=10.4,weight="bold")
    for i,g in enumerate(groups):
        y=.11+.11*i
        ax.plot([means[g[0]],means[g[-1]]],[y,y],color="#23303b",lw=4,solid_capstyle="round",alpha=.85)
    y=.74
    ax.plot([1,1+cd],[y,y],color="#23303b",lw=1.4); ax.plot([1,1],[y-.07,y+.07],color="#23303b"); ax.plot([1+cd,1+cd],[y-.07,y+.07],color="#23303b")
    ax.text(1+cd/2,y+.1,f"CD = {cd:.2f}",ha="center",fontsize=11)
    kind="ROC-AUC" if result["metric"]=="auc" else "Elapsed runtime"
    ax.set_title(f"{kind} — average ranks over 11 datasets",loc="left",fontsize=15,weight="bold",pad=12)
    ax.text(.65,1.04,f"Friedman p = {result['friedman_p']:.3g}  |  Nemenyi alpha = 0.05  |  rank 1 is best",fontsize=10.5,color="#405164")
    ax.text(.65,-1.45,"Horizontal bars connect groups not distinguished by the Nemenyi test.",fontsize=10,color="#555555")
    save_figure(fig,figures,"stationary_cd_"+result["metric"])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("results/stationary_reproduction.csv"))
    parser.add_argument("--reference",type=Path,default=Path("results/stationary_reference_paper.csv"))
    parser.add_argument("--out",type=Path,default=Path("results"))
    parser.add_argument("--figures",type=Path,default=Path("figures"))
    args=parser.parse_args(argv); args.out.mkdir(parents=True,exist_ok=True); args.figures.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(args.input); raw["seed"]=raw.seed.astype(int)
    paired, matched=matched_results(raw)
    summary=(paired.groupby(["dataset","method"],sort=False)
            .agg(n_runs=("auc","size"),median_auc=("auc","median"),std_auc=("auc","std"),median_time_s=("time","median")).reset_index())
    index=pd.MultiIndex.from_product([DATASETS,METHODS],names=["dataset","method"])
    summary=summary.set_index(["dataset","method"]).reindex(index).reset_index()
    reference=pd.read_csv(args.reference)
    comparison=summary.merge(reference,on=["dataset","method"],validate="one_to_one")
    if len(comparison)!=55: raise ValueError("Reference must contain all 55 dataset-method cells")
    comparison["auc_delta"]=comparison.median_auc-comparison.paper_median_auc
    comparison["auc_abs_delta"]=comparison.auc_delta.abs()
    comparison["paper_time_over_ours"]=comparison.paper_time_s/comparison.median_time_s
    auc=summary.pivot(index="dataset",columns="method",values="median_auc").reindex(index=DATASETS,columns=METHODS)
    times=summary.pivot(index="dataset",columns="method",values="median_time_s").reindex(index=DATASETS,columns=METHODS)
    reference_auc=reference.pivot(index="dataset",columns="method",values="paper_median_auc").reindex(index=DATASETS,columns=METHODS)
    reference_time=reference.pivot(index="dataset",columns="method",values="paper_time_s").reindex(index=DATASETS,columns=METHODS)
    ranking=pd.DataFrame({"mean_auc_rank":auc.rank(axis=1,ascending=False).mean(),"paper_mean_auc_rank":reference_auc.rank(axis=1,ascending=False).mean(),"mean_time_rank":times.rank(axis=1).mean(),"paper_mean_time_rank":reference_time.rank(axis=1).mean(),"median_auc_across_datasets":auc.median(),"median_time_across_datasets_s":times.median(),"mean_absolute_auc_delta":comparison.groupby("method").auc_abs_delta.mean()}).reindex(METHODS)
    speedups=pd.DataFrame({m:times[m]/times["oifor"] for m in METHODS if m!="oifor"}).rename_axis("dataset")
    tests=[]; pairs=[]
    for group, cols in [("all_methods",METHODS),("sensitivity_without_loda",METHODS[:-1])]:
        for metric,data,high_better in [("auc",auc,True),("time",times,False)]:
            test, pair=friedman_nemenyi(data[cols],metric,group,high_better)
            tests.append(test); pairs.extend(pair)
    results={"raw_runs":int(len(raw)),"matched_runs":int(len(paired)), "matched_seeds":matched,
        "auc_mae_all":float(comparison.auc_abs_delta.mean()),
        "auc_mae_without_loda":float(comparison.loc[comparison.method!="loda","auc_abs_delta"].mean()),
        "oifor_auc_mae":float(comparison.loc[comparison.method=="oifor","auc_abs_delta"].mean()),
        "oifor_fastest_datasets":int((times.idxmin(axis=1)=="oifor").sum()),
        "loda_auc_equals_half":int((raw.loc[raw.method=="loda","auc"]==.5).sum()),"loda_runs":int((raw.method=="loda").sum()),
        "tests":tests}
    for df, name in [(summary,"stationary_summary"),(comparison,"stationary_paper_comparison"),(pd.DataFrame(pairs),"stationary_nemenyi")]: df.to_csv(args.out/f"{name}.csv",index=False,float_format="%.9g")
    ranking.to_csv(args.out/"stationary_rank_summary.csv",index_label="method",float_format="%.9g")
    speedups.to_csv(args.out/"stationary_speedups.csv",float_format="%.9g")
    (args.out/"stationary_statistics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    plot_auc(auc,reference_auc,args.figures); plot_time(times,args.figures)
    for t in tests:
        if t["group"]=="all_methods": plot_cd(t,args.figures)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
