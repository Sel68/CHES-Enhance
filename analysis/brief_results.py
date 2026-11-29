"""Create a three-page figure-led summary of the saved CHES results.

Run: python3 analysis/brief_results.py
Uses the main test CSV and the uncertainty estimates from review_results.py.
"""
from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/ches-results-review-matplotlib")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from matplotlib.colors import Normalize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results_review"
DISKS = ["tight", "medium", "large"]
POLICIES = ["LRU", "LFU", "FIFO", "GDSF"]
METHODS = ["Agent", "Greedy_latency", "Greedy_resources", "Least_load", "Image_priority", "Random"]
LABELS = ["RL / CHES", "Greedy latency", "Greedy resources", "Least load", "Image priority", "Random"]
BLUE, ORANGE, INK, MUTED, GREEN = "#2463a6", "#cc702b", "#17283b", "#586879", "#18785e"
PAGE_W, PAGE_H = 11.69, 8.27
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.color": MUTED, "ytick.color": INK})
raw = pd.read_csv(ROOT / "outputs/run/results.csv")
matched = pd.read_csv(OUT / "rl_vs_greedy.csv")
assert len(raw) == 1536 and len(matched) == 12
disk_mean = raw.groupby(["disk", "method"]).mean(numeric_only=True)
config_mean = raw.groupby(["disk", "policy", "method"]).mean(numeric_only=True)
for _, r in matched.iterrows():
    assert np.isclose(config_mean.loc[(r.disk, r.policy, "Agent"), "avg_latency"], r.agent_latency)
    assert np.isclose(config_mean.loc[(r.disk, r.policy, "Greedy_latency"), "avg_latency"], r.baseline_latency)
matched = matched.set_index(["disk", "policy"]).loc[[(d,p) for d in DISKS for p in POLICIES]].reset_index()

text_path = TextToPath()


def line(fig, text, x, y, size=11, color=INK, bold=False, width=.89):
    """Fit a deliberate single line; fail rather than silently clip the caption."""
    prop = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
    measured = text_path.get_text_width_height_descent(text, prop, ismath=False)[0]
    assert measured <= width * PAGE_W * 72, (text, measured, width)
    fig.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal", va="top")


def page(title, subtitle, number, source):
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), facecolor="white")
    line(fig, "CHES  /  RESULTS AT A GLANCE", .055, .955, size=10, color=BLUE, bold=True)
    line(fig, title, .055, .912, size=23, bold=True)
    line(fig, subtitle, .055, .86, size=11, color=MUTED)
    fig.add_artist(plt.Line2D([.055,.945],[.835,.835],transform=fig.transFigure,color="#c9d4df",lw=.8))
    line(fig, source, .055, .045, size=8.5, color=MUTED)
    fig.text(.945, .045, f"{number} / 3", ha="right", va="top", fontsize=9, color=MUTED)
    return fig


pdf_path = OUT / "CHES_results_brief.pdf"
with PdfPages(pdf_path, metadata={"Title":"CHES results — three-page visual brief",
                                 "Subject":"Main experiment: latency, matched improvements and operational effects",
                                 "Author":"CHES results review"}) as pdf:
    fig = page("1. How RL compares with every baseline",
               "Main experiment only: 800 training episodes per agent; unseen test traces; lower latency is better.",
               1, "18 November 2026  |  Source: outputs/run/results.csv; env.py (latency model and task summary).")
    for i,d in enumerate(DISKS):
        ax = fig.add_axes([.17+i*.275,.37,.22,.385])
        z = disk_mean.loc[d].loc[METHODS]
        ax.barh(range(6), z.avg_latency, height=.62, color=[BLUE,ORANGE]+["#b4c2cf"]*4, zorder=3)
        for j,v in enumerate(z.avg_latency):
            ax.text(v+.26,j,f"{v:.2f}",va="center",fontsize=10)
        ax.set_xlim(0,18.5);ax.set_ylim(5.65,-.65)
        ax.set_yticks(range(6), LABELS if i==0 else [""]*6)
        ax.set_xticks([0,5,10,15]);ax.tick_params(axis="both",length=0,pad=7)
        ax.grid(axis="x",alpha=.18,zorder=0)
        ax.set_title(f"{d.title()} disk ({[5,10,100][i]}% catalogue)",fontsize=12,pad=15,weight="bold")
        ax.set_xlabel("Mean task latency (slots)",fontsize=10,labelpad=9)
        a,zg = z.loc["Agent","avg_latency"],z.loc["Greedy_latency","avg_latency"]
        ax.text(.5,1.16,f"RL vs greedy: {100*(zg-a)/zg:.2f}% lower",transform=ax.transAxes,
                ha="center",color=GREEN,fontsize=11,weight="bold")
    line(fig,"Figure 1. RL's useful latency advantage is on tight/medium disks; Greedy_latency is the strongest tested heuristic.",
         .055,.285,size=11,bold=True)
    line(fig,"Per-task latency = max(upload time, image-ready wait) + compute time; upload and image loading overlap.",
         .055,.225,size=11)
    line(fig,"Image-ready wait includes queued or in-flight pulls (0 for a ready hit); compute uses node type, speed and admission load.",
         .055,.185,size=10.5)
    line(fig,"Rejected tasks receive latency = deadline allowance + 5 slots; bars include these penalties, not just accepted tasks.",
         .055,.145,size=10.5)
    line(fig,"Means: 2,000 tasks/trace, 16 test traces, 4 policies, 3 RL seeds; slots are simulator units, not measured seconds.",
         .055,.105,size=10.5)
    pdf.savefig(fig);plt.close(fig)

    fig = page("2. Which RL improvements are convincing?",
               "Comparator: Greedy_latency with the same disk capacity and eviction policy; positive values favor RL.",
               2, "18 November 2026  |  Sources: outputs/run/results.csv; results_review/rl_vs_greedy.csv.")
    ax = fig.add_axes([.185,.325,.70,.455])
    y = np.arange(12)
    positive = matched.crossed_ci_low_pct.to_numpy()>0
    for i,r in matched.iterrows():
        color=BLUE if positive[i] else "#8799aa"
        ax.errorbar(r.latency_reduction_pct,i,
                    xerr=[[r.latency_reduction_pct-r.crossed_ci_low_pct],
                          [r.crossed_ci_high_pct-r.latency_reduction_pct]],
                    fmt="o",ms=5.5,color=color,ecolor=color,capsize=3,lw=1.6,zorder=3)
        ax.text(12.2,i,f"{r.latency_reduction_pct:.2f}%",va="center",fontsize=10,
                color=color,weight="bold" if positive[i] else "normal")
    ax.axvline(0,color=ORANGE,ls="--",lw=1.3)
    ax.axhline(3.5,color="#d5dde5",lw=.8);ax.axhline(7.5,color="#d5dde5",lw=.8)
    ax.set_yticks(y,[f"{r.disk.title()} / {r.policy}" for _,r in matched.iterrows()])
    ax.set_ylim(11.6,-.65);ax.set_xlim(-4.6,13.4)
    ax.set_xticks([-4,-2,0,2,4,6,8,10,12]);ax.tick_params(axis="both",length=0,pad=8)
    ax.grid(axis="x",alpha=.18)
    ax.set_xlabel("Mean latency reduction vs matching Greedy_latency (%)",fontsize=11,labelpad=10)
    line(fig,"Figure 2. Medium/FIFO gains 7.52%; intervals are positive in 5/8 constrained-disk cases and 0/4 large-disk cases.",
         .055,.255,size=10.5,bold=True)
    line(fig,"Reduction (%) = 100 × (greedy mean latency − RL mean latency) / greedy mean latency; points use ratios of means.",
         .055,.202,size=10.5)
    line(fig,"Lines: pointwise 95% bootstrap intervals from 20,000 paired trace/seed resamples (16 workloads; 3 trained seeds).",
         .055,.160,size=10.5)
    line(fig,"An interval crossing 0 leaves the latency benefit uncertain; only one topology/catalogue was tested, with no multiple-test adjustment.",
         .055,.118,size=10)
    pdf.savefig(fig);plt.close(fig)

    fig = page("3. What changes beyond mean latency?",
               "Matched against Greedy_latency: deadline success and eviction cost help interpret the constrained-disk advantage.",
               3, "18 November 2026  |  Source: outputs/run/results.csv; descriptive means, without intervals for these secondary metrics.")
    for i,(metric,title) in enumerate([
        ("ontime_gain_pp","On-time gain (percentage points)"),
        ("eviction_reduction_pct","Eviction reduction (%)"),
    ]):
        ax=fig.add_axes([.13+i*.455,.405,.335,.335])
        mat=np.array([[matched[(matched.disk==d)&(matched.policy==p)].iloc[0][metric]
                       for p in POLICIES] for d in DISKS])
        norm=Normalize(vmin=0,vmax=1.6 if i==0 else 24)
        cmap=plt.get_cmap("Blues").copy();cmap.set_bad("#e8edf1")
        ax.imshow(np.ma.masked_invalid(mat),cmap=cmap,norm=norm,aspect="auto")
        for row in range(3):
            for col in range(4):
                value=mat[row,col]
                label="0 vs 0" if np.isnan(value) else f"{value:+.2f}" if i==0 else f"{value:.2f}"
                ax.text(col,row,label,ha="center",va="center",fontsize=13,
                        weight="bold",color="white" if np.isfinite(value) and norm(value)>.6 else INK)
        ax.set_xticks(range(4),POLICIES);ax.set_yticks(range(3),[d.title() for d in DISKS])
        ax.tick_params(length=0,pad=9);ax.set_title(title,fontsize=12,weight="bold",pad=16)
    line(fig,"Figure 3. Tight/medium disks gain +0.61 to +1.55 pp on-time.",.055,.335,size=10.3,bold=True,width=.435)
    line(fig,"Figure 4. Constrained disks: 10.00–23.65% fewer evictions.",.51,.335,size=10.1,bold=True,width=.435)
    line(fig,"On-time rate = tasks finishing by deadline / all tasks.",.055,.282,size=10,width=.435)
    line(fig,"Reduction = 100 × (greedy − RL) / greedy evictions.",.51,.282,size=10,width=.435)
    line(fig,"Gain (pp) = 100 × (RL rate − greedy rate); late/rejected tasks fail.",.055,.242,size=9.5,width=.435)
    line(fig,"Counts are images removed per 2,000-task trace, not tasks.",.51,.242,size=9.5,width=.435)
    line(fig,"Rates average the same 16 traces and three RL training seeds.",.055,.202,size=9.5,width=.435)
    line(fig,"Large disks: neither method evicts; a reduction % is undefined.",.51,.202,size=9.5,width=.435)
    line(fig,"Interpretation: fewer evictions are consistent with useful cache placement; these means do not prove the causal mechanism.",
         .055,.130,size=10.5)
    line(fig,"Read the large-disk latency result as a practical tie; the strongest useful RL benefit appears when storage is constrained.",
         .055,.090,size=10.5,bold=True)
    pdf.savefig(fig);plt.close(fig)

print(pdf_path)
