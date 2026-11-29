"""Build the three-page presentation handout and separately accessible figures.

Run: python3 analysis/presentation_results.py
Inputs: saved main-run CSVs and the previously audited paired bootstrap results.
"""
from pathlib import Path
import os
import json
import hashlib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ches-results-review-matplotlib")
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as PlotPath
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.ticker import ScalarFormatter
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results_review"
FIGDIR = OUT / "presentation_figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
DISKS = ["tight", "medium", "large"]
POLICIES = ["LRU", "LFU", "FIFO", "GDSF"]
METHODS = ["Agent", "Greedy_latency", "Greedy_resources", "Least_load", "Image_priority", "Random"]
BLUE, ORANGE, GREEN, INK, MUTED = "#2463a6", "#cf732d", "#18785e", "#17283b", "#586879"
PC = dict(zip(POLICIES, [BLUE, ORANGE, GREEN, "#785ac4"]))
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
    "text.color":INK, "axes.labelcolor":INK, "axes.spines.top":False,
    "axes.spines.right":False, "xtick.color":MUTED, "ytick.color":MUTED,
    "grid.alpha":.15, "figure.dpi":140, "savefig.dpi":210})
inputs = ["outputs/run/results.csv", "outputs/run/validation.csv",
          "outputs/run/validation_baselines.csv", "outputs/run/config.json",
          "outputs/results_review/rl_vs_greedy.csv", "agent.py", "env.py", "run.py"]
raw = pd.read_csv(ROOT / inputs[0])
val = pd.read_csv(ROOT / inputs[1])
base = pd.read_csv(ROOT / inputs[2])
config = json.loads((ROOT / inputs[3]).read_text())
matched = pd.read_csv(ROOT / inputs[4]).set_index(["disk","policy"]).loc[
    [(d,p) for d in DISKS for p in POLICIES]].reset_index()
means = raw.groupby(["disk","method"]).mean(numeric_only=True)
config_means = raw.groupby(["disk","policy","method"]).mean(numeric_only=True)
assert len(raw)==1536 and len(matched)==12
for _,r in matched.iterrows():
    assert np.isclose(r.agent_latency,config_means.loc[(r.disk,r.policy,"Agent"),"avg_latency"])
    assert np.isclose(r.baseline_latency,config_means.loc[(r.disk,r.policy,"Greedy_latency"),"avg_latency"])
assert config["args"]["episodes"]==800 and config["args"]["seeds"]==[0,1,2]

figures = []


def export(fig, stem, caption, note, original, sources):
    """Every figure shown in the PDF is also a real PNG and vector PDF file."""
    for ext in ["png","pdf"]:
        fig.savefig(FIGDIR/f"{stem}.{ext}",bbox_inches="tight",facecolor="white")
    plt.close(fig)
    number=len(figures)+1
    repository_original=original if original.startswith("outputs/run/figures/") else None
    original_notes={1:"None — new workflow diagram",2:"Full 800-episode view; per-policy curves",
        3:"Detailed results by policy",4:"Same matched comparisons",5:"Curves for individual policies",
        6:"None — new bootstrap uncertainty analysis"}
    if repository_original:assert (ROOT/repository_original).is_file()
    figures.append(dict(figure=number, png=str((FIGDIR/f"{stem}.png").relative_to(ROOT)),
        pdf=str((FIGDIR/f"{stem}.pdf").relative_to(ROOT)), meaning_and_importance=caption,
        calculation_note=note, related_original_figure=original,
        original_repository_figure=repository_original, original_repository_note=original_notes[number],
        remote_presence="Not verified", data_sources=sources))


# 1. Source-backed project diagram: distinguish the learned node choice from fixed eviction.
fig,ax=plt.subplots(figsize=(11,2.05));ax.set_xlim(0,11);ax.set_ylim(0,2.05);ax.axis("off")
boxes=[(.05,2.32,"Task + cluster state","20 nodes: 14 CPU / 6 GPU\n50 service images; finite disks"),
       (2.92,2.32,"CNN + GRU features","Spatial node relationships\nHistory: last 4 tasks"),
       (5.78,2.32,"Masked SAC actor","Choose a feasible node\nType, memory, jobs, disk mask"),
       (8.65,2.30,"Placement + eviction","Fixed LRU / LFU / FIFO / GDSF\nPer-node image pull queue")]
for x,w,title,body in boxes:
    ax.add_patch(FancyBboxPatch((x,.81),w,.97,boxstyle="round,pad=.02,rounding_size=.07",
        facecolor="#edf3f9",edgecolor="#a6bbcf",lw=1.0))
    ax.text(x+w/2,1.52,title,ha="center",va="center",fontsize=11,weight="bold")
    ax.text(x+w/2,1.15,body,ha="center",va="center",fontsize=9.3,linespacing=1.5)
for start,end in [(2.4,2.87),(5.27,5.73),(8.13,8.6)]:
    ax.add_patch(FancyArrowPatch((start,1.3),(end,1.3),arrowstyle="-|>",mutation_scale=13,color=BLUE,lw=1.5))
ax.add_patch(FancyArrowPatch(path=PlotPath([(9.75,.77),(9.75,.43),(6.93,.43),(6.93,.77)]),
    arrowstyle="-|>",mutation_scale=12,color=GREEN,lw=1.3,linestyle="--"))
ax.text(8.35,.18,"Training feedback: reward = (deadline allowance − latency) / 5",ha="center",fontsize=9,color=GREEN)
ax.text(.05,.25,"4 policies × 3 disk sizes × 3 seeds = 36 trained agents",fontsize=10,weight="bold",color=BLUE)
fig.tight_layout(pad=.3)
export(fig,"01_project_workflow",
    "CNN + GRU learns node placement under a fixed eviction rule; this makes disk capacity part of scheduling.",
    "SAC = soft actor-critic; the actor selects a node, while the simulator applies the configured eviction policy.",
    "New diagram derived from agent.py, env.py and run.py", "agent.py; env.py; run.py; outputs/run/config.json")

# 2. Early-training view: only actual checkpoints 0, 40 and 80 exist before 100.
fig,axes=plt.subplots(1,2,figsize=(11,2.25))
gref=base[base.method=="Greedy_latency"].groupby(["disk","policy"]).avg_latency.mean()
validation_ratios=val.join(gref.rename("greedy_latency"),on=["disk","policy"])
validation_ratios["ratio"]=validation_ratios.avg_latency/validation_ratios.greedy_latency
for d,color in zip(DISKS,[BLUE,GREEN,"#785ac4"]):
    # Average the four policies within each seed before calculating seed variation.
    z=(validation_ratios[validation_ratios.disk==d].groupby(["episode","seed"]).ratio.mean()
       .groupby("episode").agg(["mean","std"]))
    early=z[z.index<=100]
    assert early.index.tolist()==[0,40,80]
    axes[0].plot(early.index,early["mean"],color=color,lw=1.8,marker="o",ms=4,label=d.title()+" disk")
    zoom=early[early.index>0]
    axes[1].plot(zoom.index,zoom["mean"],color=color,lw=1.8,marker="o",ms=4)
    axes[1].fill_between(zoom.index,zoom["mean"]-zoom["std"],zoom["mean"]+zoom["std"],
                         color=color,alpha=.12,lw=0)
for ax in axes:
    ax.axhline(1,color=ORANGE,lw=1.2,ls="--")
    ax.set_xlabel("Training episodes / agent",fontsize=9);ax.grid(axis="y")
axes[0].set_yscale("log");axes[0].set_ylim(.85,10);axes[0].set_yticks([1,2,5,10])
axes[0].yaxis.set_major_formatter(ScalarFormatter())
axes[0].set_xlim(0,100);axes[0].set_xticks([0,40,80,100])
axes[0].set_title("Early learning: episodes 0–100 (log scale)",fontsize=10.5,weight="bold",pad=7)
axes[0].set_ylabel("Validation RL / greedy latency",fontsize=10)
axes[0].legend(fontsize=8.5,loc="upper right",frameon=False)
axes[1].set_xlim(35,100);axes[1].set_xticks([40,60,80,100]);axes[1].set_ylim(.90,1.06)
axes[1].set_title("Early comparison: episodes 40–100 (zoom)",fontsize=10.5,weight="bold",pad=7)
fig.tight_layout(pad=.5,w_pad=1.7)
export(fig,"02_early_learning_100",
    "Early learning (0–100 episodes) reveals the initial latency drop; this window does not establish long-term convergence.",
    "Validation RL / greedy; actual points: 0, 40, 80; mean of 4 policies × 3 seeds; band = seed SD; full training: 800 episodes.",
    "outputs/run/figures/convergence_vs_greedy.png", "outputs/run/validation.csv; outputs/run/validation_baselines.csv")

# 3. All baseline means, on a shared linear scale.
fig,axes=plt.subplots(1,3,figsize=(11,2.35),sharey=True)
names=["RL / CHES","Greedy latency","Greedy resources","Least load","Image priority","Random"]
for ax,d in zip(axes,DISKS):
    z=means.loc[d].loc[METHODS]
    ax.barh(range(6),z.avg_latency,height=.65,color=[BLUE,ORANGE]+["#b6c4d0"]*4,zorder=3)
    for i,v in enumerate(z.avg_latency):ax.text(v+.18,i,f"{v:.3f}",va="center",fontsize=8.5)
    a,g=z.loc["Agent","avg_latency"],z.loc["Greedy_latency","avg_latency"]
    ax.set_title(f"Test, {d}: RL {100*(g-a)/g:.2f}% lower vs greedy",fontsize=10,weight="bold",pad=9)
    ax.set_xlim(0,18.2);ax.set_xticks([0,5,10,15]);ax.set_xlabel("Test mean latency (slots)",fontsize=9)
    ax.set_yticks(range(6),names);ax.tick_params(axis="y",length=0,labelsize=9)
    ax.grid(axis="x",zorder=0);ax.spines["left"].set_visible(False)
axes[0].invert_yaxis();fig.tight_layout(pad=.5,w_pad=2)
export(fig,"03_latency_all_baselines",
    "Selected checkpoints cut test latency by 3.89% / 5.24% / 0.25% vs greedy on tight / medium / large disks; large is a practical tie.",
    "Latency = max(upload, image-ready wait) + compute; rejections use allowance + 5 slots; average includes all tasks.",
    "outputs/run/figures/results.png", "outputs/run/results.csv; env.py")

# 4. Direct comparison with strongest baseline by policy and disk, with units in titles.
fig,axes=plt.subplots(1,2,figsize=(11,2.25))
for ax,(key,title,lim) in zip(axes,[("latency_reduction_pct","Latency reduction vs greedy (%)",8),
                                 ("ontime_gain_pp","On-time gain vs greedy (pp)",1.6)]):
    m=np.array([[matched[(matched.disk==d)&(matched.policy==p)].iloc[0][key] for p in POLICIES] for d in DISKS])
    ax.imshow(m,cmap="Blues",vmin=0,vmax=lim,aspect="auto")
    for row in range(3):
        for col in range(4):ax.text(col,row,f"{m[row,col]:.2f}",ha="center",va="center",fontsize=11,
            weight="bold",color="white" if m[row,col]>.6*lim else INK)
    ax.set_xticks(range(4),POLICIES);ax.set_yticks(range(3),[d.title() for d in DISKS]);ax.tick_params(length=0)
    ax.set_title(title,fontsize=11,weight="bold",pad=8)
    for spine in ax.spines.values():spine.set_visible(False)
fig.tight_layout(pad=.5,w_pad=3)
export(fig,"04_improvement_by_configuration",
    "Medium/FIFO gives the largest latency reduction (7.52%); matched on-time gains show whether deadlines also improve.",
    "Reduction = 100 × (greedy − RL) / greedy latency; on-time gain (pp) = 100 × (RL − greedy deadline-success fraction).",
    "outputs/run/figures/improvement_vs_greedy.png", "outputs/run/results.csv; outputs/results_review/rl_vs_greedy.csv")

# 5. Operational mechanism, averages over policies. Avoid causal overstatement.
fig,axes=plt.subplots(1,2,figsize=(11,2.05))
for ax,(key,title,scale) in zip(axes,[("evictions","Images evicted / 2,000-task trace",1),
                                   ("hit_rate","Ready-image cache hit rate (%)",100)]):
    for method,color,label in [("Agent",BLUE,"RL / CHES"),("Greedy_latency",ORANGE,"Greedy latency")]:
        values=[means.loc[(d,method),key]*scale for d in DISKS]
        ax.plot(range(3),values,marker="o",lw=2,color=color,label=label)
    ax.set_xticks(range(3),["Tight (5%)","Medium (10%)","Large (100%)"])
    ax.set_title(title,fontsize=11,weight="bold",pad=8);ax.grid(axis="y");ax.tick_params(labelsize=9)
axes[0].legend(fontsize=8.5,frameon=False,loc="upper right")
fig.tight_layout(pad=.5,w_pad=3)
export(fig,"05_cache_and_evictions",
    "RL evicts 11.56% fewer images on tight disks and 18.34% on medium disks; higher hit rates are consistent with better placement.",
    "Evictions count removed images, not requests; hit rate counts ready-image hits / all tasks; large disks cause zero evictions.",
    "outputs/run/figures/eviction_pressure.png", "outputs/run/results.csv")

# 6. Paired uncertainty by configuration. Column headings keep the plot short but readable.
fig,ax=plt.subplots(figsize=(11,2.7))
for i,r in matched.iterrows():
    color=BLUE if r.crossed_ci_low_pct>0 else "#8a9bab"
    ax.errorbar(r.latency_reduction_pct,i,
        xerr=[[r.latency_reduction_pct-r.crossed_ci_low_pct],[r.crossed_ci_high_pct-r.latency_reduction_pct]],
        fmt="o",color=color,ecolor=color,ms=4,capsize=2.5,lw=1.3)
    ax.text(12.1,i,f"{r.latency_reduction_pct:.2f}%",va="center",fontsize=9,color=color)
ax.axvline(0,color=ORANGE,ls="--",lw=1.2)
for y in [3.5,7.5]:ax.axhline(y,color="#d5dde5",lw=.8)
ax.set_yticks(range(12),[f"{r.disk.title()} / {r.policy}" for _,r in matched.iterrows()]);ax.tick_params(labelsize=9,length=0)
ax.set_ylim(11.6,-.6);ax.set_xlim(-4.5,13.2);ax.set_xticks([-4,-2,0,2,4,6,8,10,12])
ax.grid(axis="x");ax.set_xlabel("Latency reduction vs same-policy Greedy_latency (%)",fontsize=10,labelpad=5)
fig.tight_layout(pad=.5)
export(fig,"06_latency_uncertainty",
    "Only 5/8 constrained-disk intervals are wholly positive; large-disk gains remain uncertain, so avoid claiming a universal RL win.",
    "Bars = pointwise 95% intervals from 20,000 paired seed/trace bootstrap draws; 16 traces, 3 seeds, one fixed world.",
    "outputs/results_review/charts/uncertainty_intervals.png", "outputs/results_review/rl_vs_greedy.csv")

# Assemble a concise handout. Every explanation and filename is selectable PDF text.
tp=TextToPath()
W,H=11.69,8.27


def line(fig,text,x,y,size=10,color=INK,bold=False,width=.90,url=None):
    prop=FontProperties(family="DejaVu Sans",size=size,weight="bold" if bold else "normal")
    pts=tp.get_text_width_height_descent(text,prop,ismath=False)[0]
    # Single-line labels must fit; scaling is limited to a readable minimum.
    size=min(size,size*(width*W*72)/max(pts,1))
    assert size>=8,(text,size)
    fig.text(x,y,text,fontsize=size,color=color,weight="bold" if bold else "normal",va="top",url=url)


def place_figure(fig,record,bottom,height,caption_y):
    path=ROOT/record["png"]
    with Image.open(path) as im:arr=np.asarray(im.convert("RGB"))
    ax=fig.add_axes([.05,bottom,.90,height]);ax.imshow(arr);ax.axis("off")
    line(fig,f"Figure {record['figure']}. "+record["meaning_and_importance"],.05,caption_y,size=10.2,bold=True)
    line(fig,record["calculation_note"],.05,caption_y-.029,size=9.2,color=MUTED)
    original=record["original_repository_figure"]
    if original:
        original_label="Original repo figure: "+original+" ("+record["original_repository_note"]+")"
        original_url=os.path.relpath(ROOT/original,OUT)
    else:
        original_label="Original repo figure: "+record["original_repository_note"]
        original_url=None
    line(fig,original_label,.05,caption_y-.055,size=8.5,color=INK,url=original_url)
    line(fig,"Local presentation export: "+record["png"],.05,caption_y-.080,size=8.4,color=BLUE,
         url="presentation_figures/"+Path(record["png"]).name)


pdf_path=OUT/"CHES_project_presentation.pdf"
with PdfPages(pdf_path,metadata={"Title":"CHES project and results — presentation figures",
    "Author":"CHES results review", "Subject":"Key figures, one-line interpretation and exact figure filenames"}) as pdf:
    for number,(title,sub) in enumerate([
        ("Project idea and learning behavior","Finite-disk scheduling on heterogeneous CPU/GPU nodes, using a CNN + GRU agent trained with masked SAC."),
        ("Main results: how much better, and against what?","Test: 16 unseen traces × 2,000 tasks; 4 policies; 3 RL seeds; checkpoints selected from full 800-episode runs."),
        ("Why the gains matter — and where they are uncertain","Greedy_latency is the strongest tested heuristic; every comparison holds the disk regime and eviction rule fixed."),
    ],1):
        fig=plt.figure(figsize=(W,H),facecolor="white")
        line(fig,"CHES  /  PRESENTATION FIGURES",.05,.965,size=10,color=BLUE,bold=True)
        line(fig,title,.05,.925,size=22,bold=True)
        line(fig,sub,.05,.878,size=10.5,color=MUTED)
        fig.add_artist(plt.Line2D([.05,.95],[.85,.85],transform=fig.transFigure,color="#c9d4df",lw=.8))
        if number==1:
            place_figure(fig,figures[0],.59,.235,.575)
            place_figure(fig,figures[1],.20,.255,.18)
            line(fig,"Setup: tight / medium / large = 5% / 10% / 100% of the catalogue per node; 36 agents, 800 episodes each.",.05,.068,size=9.3,color=MUTED)
        elif number==2:
            place_figure(fig,figures[2],.55,.285,.535)
            place_figure(fig,figures[3],.16,.27,.15)
            line(fig,"Fig. 2 shows early validation (0–100 episodes); Fig. 3 tests checkpoints selected from the full 800-episode training runs.",.05,.050,size=9.2,color=MUTED)
        else:
            place_figure(fig,figures[4],.61,.215,.595)
            place_figure(fig,figures[5],.20,.295,.18)
            line(fig,"Secondary metrics are descriptive; latency intervals are pointwise, unadjusted for multiple comparisons, and conditional on one world.",.05,.068,size=8.8,color=MUTED)
        line(fig,"21 November 2026  |  Paths relative to repo root; originals are counterparts, not identical exports. Remote status unverified.",.05,.025,size=8,color=MUTED)
        fig.text(.95,.025,f"{number} / 3",ha="right",va="top",fontsize=8,color=MUTED)
        pdf.savefig(fig);plt.close(fig)

pd.DataFrame(figures).to_csv(OUT/"presentation_figure_index.csv",index=False)
manifest={"presentation_pdf":str(pdf_path.relative_to(ROOT)),"date":"2026-11-21","pages":3,
    "early_training_view":{"axis_episode_limit":100,"observed_validation_episodes":[0,40,80],
        "full_training_episodes":800,"test_checkpoints_selected_from":"full 800-episode runs"},
    "figures":figures,"input_sha256":{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in inputs}}
(OUT/"presentation_manifest.json").write_text(json.dumps(manifest,indent=2))
print(f"Created {pdf_path}; 6 figures exported individually as PNG and PDF.")
