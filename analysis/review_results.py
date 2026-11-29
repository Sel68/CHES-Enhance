"""Audit the saved CHES experiments and produce a review PDF and comparison workbook.

Run from any directory: python3 analysis/review_results.py
No training, simulator execution, network access, or checkpoint loading is required.
Dependencies: numpy, pandas, matplotlib, openpyxl, pillow.
"""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ches-results-review-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/results_review"
OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT / "charts"
FIG.mkdir(exist_ok=True)
DATE = "18 November 2026"
DISKS = ["tight", "medium", "large"]
POLICIES = ["LRU", "LFU", "FIFO", "GDSF"]
METHODS = ["Agent", "Greedy_latency", "Greedy_resources", "Least_load", "Image_priority", "Random"]
METRICS = ["avg_latency", "completion", "hit_rate", "evictions", "avg_wait", "rejection", "downloads", "dl_gb", "reward"]
RUNS = ["run", "run_v1_ent0.3", "check_ent0.1", "check_decomp", "check_g095", "check_g090", "smoke"]
BLUE, ORANGE, GREEN, INK, MUTED = "#2463a6", "#d27629", "#1e806a", "#17283b", "#586879"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
                     "axes.grid": True, "grid.alpha": .18, "savefig.dpi": 170})
sources: set[Path] = set()


def read_csv(path):
    p = ROOT / path
    sources.add(p)
    return pd.read_csv(p)


def read_json(path):
    p = ROOT / path
    sources.add(p)
    return json.loads(p.read_text())


def ratio(base, agent):
    return 100 * (base - agent) / base if base != 0 else np.nan


def fmt(x, digits=2):
    return "n/a" if pd.isna(x) else f"{x:.{digits}f}"


def ordered(df, keys):
    df = df.copy()
    for k, cats in [("disk", DISKS), ("policy", POLICIES), ("method", METHODS), ("baseline", METHODS[1:])]:
        if k in df:
            df[k] = pd.Categorical(df[k], categories=cats, ordered=True)
    return df.sort_values(keys).reset_index(drop=True)


test = read_csv("outputs/run/results.csv")
val = read_csv("outputs/run/validation.csv")
train = read_csv("outputs/run/training.csv")
vbase = read_csv("outputs/run/validation_baselines.csv")
config = read_json("outputs/run/config.json")
saved_summary = read_json("outputs/run/summary.json")
legacy = read_csv("outputs/gpu_benchmark/run/results.csv")
legacy_train_manifest = read_json("outputs/gpu_benchmark/run/train_manifest.json")
legacy_eval_manifest = read_json("outputs/gpu_benchmark/run/evaluation_manifest.json")
legacy_summary = read_json("outputs/gpu_benchmark/benchmark_summary.json")
read_json("outputs/gpu_benchmark/status.json")

# Validate actual row coverage, rather than assuming the README describes the files correctly.
assert len(test) == 1536 and test[METRICS].notna().all().all()
assert np.isfinite(test[METRICS]).all().all()
assert not test.duplicated(["method", "policy", "disk", "seed", "trace"]).any()
assert set(test.trace) == set(range(16))
assert set(test.method) == set(METHODS)
for (m, p, d), g in test.groupby(["method", "policy", "disk"]):
    assert len(g) == (48 if m == "Agent" else 16)
    assert set(g.seed) == ({0, 1, 2} if m == "Agent" else {0})
    for k, value in saved_summary[f"{m}|{p}|{d}"].items():
        assert np.isclose(g[k].mean(), value, atol=1e-10)
for k in ["completion", "hit_rate", "rejection"]:
    assert test[k].between(0, 1).all()
assert (test.loc[test.disk == "large", "evictions"] == 0).all()
allow_recovered = test.avg_latency + 5 * test.reward
reward_identity_error = float(allow_recovered.groupby(test.trace).agg(lambda x: x.max() - x.min()).max())
assert reward_identity_error < 1e-4

means = ordered(test.groupby(["disk", "policy", "method"], as_index=False)[METRICS].mean(), ["disk", "policy", "method"])
disk_means = ordered(test.groupby(["disk", "method"], as_index=False)[METRICS].mean(), ["disk", "method"])

# Crossed bootstrap: a single sampled set of traces is shared by agent and baseline;
# seeds are sampled independently, then all sampled seed x trace cells are averaged.
# This preserves repeated observations on the same workload and is not a 48-row iid CI.
NBOOT = 20000
rng = np.random.default_rng(20261118)
trace_samples = rng.integers(0, 16, (NBOOT, 16))
seed_samples = rng.integers(0, 3, (NBOOT, 3))
comparisons, paired, seed_rows = [], [], []
for d in DISKS:
    for p in POLICIES:
        ar = test[(test.method == "Agent") & (test.disk == d) & (test.policy == p)]
        av = ar.pivot(index="seed", columns="trace", values="avg_latency").sort_index().sort_index(axis=1).to_numpy()
        a = ar[METRICS].mean()
        for baseline in METHODS[1:]:
            br = test[(test.method == baseline) & (test.disk == d) & (test.policy == p)].sort_values("trace")
            bv = br.avg_latency.to_numpy()
            b = br[METRICS].mean()
            boot_a = av[seed_samples[:, :, None], trace_samples[:, None, :]].mean((1, 2))
            boot_b = bv[trace_samples].mean(1)
            cross_ci = np.quantile(100 * (boot_b - boot_a) / boot_b, [.025, .975])
            trace_ci = np.quantile(100 * (boot_b - av.mean(0)[trace_samples].mean(1)) / boot_b, [.025, .975])
            item = dict(disk=d, policy=p, baseline=baseline, agent_latency=a.avg_latency,
                        baseline_latency=b.avg_latency, latency_saved_slots=b.avg_latency - a.avg_latency,
                        latency_reduction_pct=ratio(b.avg_latency, a.avg_latency),
                        crossed_ci_low_pct=cross_ci[0], crossed_ci_high_pct=cross_ci[1],
                        trace_only_ci_low_pct=trace_ci[0], trace_only_ci_high_pct=trace_ci[1],
                        trace_wins=int((av.mean(0) < bv).sum()), trace_count=16,
                        seed_trace_wins=int((av < bv).sum()), seed_trace_count=48,
                        agent_ontime_pct=100*a.completion, baseline_ontime_pct=100*b.completion,
                        ontime_gain_pp=100*(a.completion-b.completion),
                        agent_hit_pct=100*a.hit_rate, baseline_hit_pct=100*b.hit_rate,
                        hit_gain_pp=100*(a.hit_rate-b.hit_rate),
                        agent_evictions=a.evictions, baseline_evictions=b.evictions,
                        eviction_reduction_pct=ratio(b.evictions, a.evictions),
                        agent_wait_slots=a.avg_wait, baseline_wait_slots=b.avg_wait,
                        wait_reduction_pct=ratio(b.avg_wait, a.avg_wait),
                        agent_rejection_pct=100*a.rejection, baseline_rejection_pct=100*b.rejection,
                        rejection_reduction_pp=100*(b.rejection-a.rejection),
                        agent_downloads=a.downloads, baseline_downloads=b.downloads,
                        download_reduction_pct=ratio(b.downloads, a.downloads),
                        agent_downloaded_gb=a.dl_gb, baseline_downloaded_gb=b.dl_gb,
                        traffic_reduction_pct=ratio(b.dl_gb, a.dl_gb),
                        seed_mean_wins=int((av.mean(1) < bv.mean()).sum()), seed_count=3,
                        interval_reading="positive interval" if cross_ci[0] > 0 else "includes zero")
            comparisons.append(item)
            for ti in range(16):
                paired.append(dict(disk=d, policy=p, baseline=baseline, trace=ti,
                                   agent_seed_mean_latency=av[:, ti].mean(), baseline_latency=bv[ti],
                                   latency_saved_slots=bv[ti]-av[:, ti].mean(),
                                   latency_reduction_pct=ratio(bv[ti], av[:, ti].mean())))
            for s in range(3):
                seed_rows.append(dict(disk=d, policy=p, baseline=baseline, seed=s,
                                      agent_latency=av[s].mean(), baseline_latency=bv.mean(),
                                      latency_reduction_pct=ratio(bv.mean(), av[s].mean()),
                                      trace_wins=int((av[s] < bv).sum()), trace_count=16))
comp = pd.DataFrame(comparisons)
greedy = comp[comp.baseline == "Greedy_latency"].reset_index(drop=True)
paired = pd.DataFrame(paired)
seed_rows = pd.DataFrame(seed_rows)
disk_comp_rows = []
for d in DISKS:
    a = disk_means[(disk_means.disk == d) & (disk_means.method == "Agent")].iloc[0]
    for bname in METHODS[1:]:
        b = disk_means[(disk_means.disk == d) & (disk_means.method == bname)].iloc[0]
        disk_comp_rows.append(dict(disk=d, baseline=bname, agent_latency=a.avg_latency,
                                   baseline_latency=b.avg_latency, latency_reduction_pct=ratio(b.avg_latency,a.avg_latency),
                                   ontime_gain_pp=100*(a.completion-b.completion),
                                   hit_gain_pp=100*(a.hit_rate-b.hit_rate),
                                   eviction_reduction_pct=ratio(b.evictions,a.evictions),
                                   traffic_reduction_pct=ratio(b.dl_gb,a.dl_gb)))
disk_comp = pd.DataFrame(disk_comp_rows)

folder_info = {
    "run": ("Main test evidence", "800 episodes; 36 agents; 16 test traces", "Use for headline performance comparisons."),
    "run_v1_ent0.3": ("Earlier training attempt", "288 training episodes; last validation at 280; 3 seeds", "Validation only; gamma 0.98, entropy 0.3. No saved test results."),
    "check_ent0.1": ("Entropy tuning check", "240 episodes; 12 agents; 1 seed", "gamma 0.98; entropy 0.1; older plain critic inferred from README."),
    "check_decomp": ("Critic tuning check", "240 episodes; 12 agents; 1 seed", "gamma 0.98; entropy 0.1; known-reward critic."),
    "check_g095": ("Discount tuning check", "240 episodes; 12 agents; 1 seed", "gamma 0.95; entropy 0.1; known-reward critic."),
    "check_g090": ("Discount tuning check", "240 episodes; 12 agents; 1 seed", "gamma 0.90; entropy 0.1; known-reward critic."),
    "smoke": ("Pipeline / mechanics check", "6 episodes; 12 agents; 2 test traces of 200 tasks", "Do not use as converged performance evidence."),
    "gpu_benchmark": ("Legacy GPU timing experiment", "10 episodes; LRU/tight; 1 seed; 8 test traces", "Different source / simulator / data format; assess separately."),
    "results_review": ("This generated review", "PDF, XLSX, CSV tables, charts, source hashes", "Derived from saved outputs; no new model evaluations."),
}
folder_rows, run_settings, ablation_rows, raw_train, raw_val, raw_base, convergence_rows = [], [], [], [], [], [], []
best_rows = []
for name in RUNS:
    c = read_json(f"outputs/{name}/config.json")
    t = read_csv(f"outputs/{name}/training.csv")
    v = read_csv(f"outputs/{name}/validation.csv")
    b = read_csv(f"outputs/{name}/validation_baselines.csv")
    raw_train.append(t.assign(run=name))
    raw_val.append(v.assign(run=name))
    raw_base.append(b.assign(run=name))
    args, hp = c["args"], c["hp"]
    run_settings.append(dict(run=name, gamma=hp["gamma"], entropy_ratio=hp["ent_ratio"],
                            critic="known reward" if hp.get("decompose") else "not recorded; older plain critic inferred",
                            seeds=",".join(map(str,args["seeds"])), agents=len(c["configs"]),
                            requested_episodes=args["episodes"], observed_training_episodes=int(t.episode.max()),
                            last_validation_episode=int(v.episode.max()), test_csv_present=(ROOT/f"outputs/{name}/results.csv").exists(),
                            train_traces=c["data_meta"]["counts"]["train"], validation_traces=c["data_meta"]["counts"]["val"],
                            test_traces=c["data_meta"]["counts"]["test"], tasks_per_trace=c["data_meta"]["cfg"]["tasks"],
                            models_present=(ROOT/f"outputs/{name}/models.pkl").exists()))
    gref = b[b.method == "Greedy_latency"].groupby(["disk","policy"]).avg_latency.mean()
    vv = v.join(gref.rename("greedy_latency"), on=["disk","policy"])
    vv["ratio_to_greedy"] = vv.avg_latency / vv.greedy_latency
    convergence_rows.extend(vv.assign(run=name).to_dict("records"))
    for d in DISKS:
        end = vv[(vv.disk == d) & (vv.episode == vv.episode.max())]
        start = vv[(vv.disk == d) & (vv.episode == 0)]
        tail = t[(t.disk == d) & (t.episode == t.episode.max())]
        ablation_rows.append(dict(run=name, disk=d, gamma=hp["gamma"], entropy_ratio=hp["ent_ratio"],
                                  last_validation_episode=int(v.episode.max()),
                                  last_validation_ratio=end.ratio_to_greedy.mean(),
                                  initial_validation_ratio=start.ratio_to_greedy.mean(),
                                  last_critic_loss=tail.critic_loss.mean(), last_alpha=tail.alpha.mean(),
                                  seeds=len(args["seeds"])))
    if name == "run":
        for (d,p,s), vg in vv.groupby(["disk","policy","seed"]):
            vg = vg.sort_values("episode")
            best = vg.loc[vg.reward.idxmax()]
            below = vg[vg.ratio_to_greedy < 1]
            sustained = [int(row.episode) for _,row in vg.iterrows()
                         if (vg[vg.episode >= row.episode].ratio_to_greedy < 1).all()]
            best_rows.append(dict(disk=d,policy=p,seed=s,best_validation_episode=int(best.episode),
                                  best_validation_latency=best.avg_latency,
                                  best_validation_ratio=best.ratio_to_greedy,
                                  last_validation_ratio=vg.iloc[-1].ratio_to_greedy,
                                  first_recorded_below_greedy_episode=int(below.episode.min()) if len(below) else np.nan,
                                  sustained_below_greedy_from_episode=min(sustained) if sustained else np.nan))
for name, (category, coverage, use) in folder_info.items():
    directory = ROOT / "outputs" / name
    existing_files = list(directory.rglob("*")) if directory.exists() and name != "results_review" else []
    folder_rows.append(dict(folder=f"outputs/{name}", category=category, coverage=coverage, interpretation=use,
                            source_files=sum(p.is_file() for p in existing_files),
                            source_size_mb=sum(p.stat().st_size for p in existing_files if p.is_file())/1e6))
folder_df = pd.DataFrame(folder_rows)
settings = pd.DataFrame(run_settings)
ablations = pd.DataFrame(ablation_rows)
convergence = pd.DataFrame(convergence_rows)
best = ordered(pd.DataFrame(best_rows), ["disk","policy","seed"])

legacy_means = legacy.groupby("method").mean(numeric_only=True).reindex(METHODS).reset_index()
legacy_comp = []
la = legacy_means[legacy_means.method == "Agent"].iloc[0]
for _, b in legacy_means[legacy_means.method != "Agent"].iterrows():
    legacy_comp.append(dict(baseline=b.method,agent_latency=la.avg_latency,baseline_latency=b.avg_latency,
                            latency_reduction_pct=ratio(b.avg_latency,la.avg_latency),
                            ontime_gain_pp=100*(la.completion_ratio-b.completion_ratio)))
legacy_comp = pd.DataFrame(legacy_comp)
legacy_micro = []
for m,g in legacy.groupby("method"):
    legacy_micro.append(dict(method=m, tasks=int(g.tasks.sum()),
                              task_weighted_latency=np.average(g.avg_latency,weights=g.tasks),
                              task_weighted_ontime_pct=100*np.average(g.completion_ratio,weights=g.tasks),
                              trace_mean_latency=g.avg_latency.mean(),
                              trace_mean_ontime_pct=100*g.completion_ratio.mean()))
legacy_micro = pd.DataFrame(legacy_micro)

replay_rows = []
for name in ["run", "smoke"]:
    paths = sorted((ROOT/f"outputs/{name}/replays").glob("*.json"))
    assert len(paths) == 72
    for path in paths:
        sources.add(path)
        j=json.loads(path.read_text())
        replay_rows.append(dict(run=name,file=str(path.relative_to(ROOT)),method=j["method"],policy=j["policy"],
                                disk=j["disk"],trace=j["trace"],tasks=len(j["tasks"]),slots=j["slots"],
                                capacity_gb=j["capacity"],disk_fraction=j["disk_frac"]))
replay_df = pd.DataFrame(replay_rows)
disk_cap = replay_df[replay_df.run == "run"].groupby("disk").capacity_gb.first().to_dict()

metric_defs = pd.DataFrame([
    ("avg_latency", "slots; lower", "Mean over all tasks, including rejected-task penalty: allowance + 5 slots. Not accepted-only latency."),
    ("completion", "fraction; higher", "Fraction of all tasks finishing by deadline. A late completed task is not counted here; rejection is also a failure."),
    ("hit_rate", "fraction; higher", "Ready-image hits / all tasks. Joining an in-flight pull is coalescing, not a cache hit."),
    ("evictions", "images / trace; lower", "Count of removed images, not requests causing eviction. One pull can evict several images."),
    ("avg_wait", "slots; lower", "Image-ready wait averaged over all tasks; zero on rejection. Overlaps upload, so it is not additive with total latency."),
    ("rejection", "fraction; lower", "Rejected tasks / all tasks; rejection is forced only when no feasible node exists."),
    ("downloads", "new pulls / trace; lower", "New image downloads; coalesced requests do not start another download."),
    ("dl_gb", "model GB / trace; lower", "Total model image sizes pulled. Units are simulator units, not measured production network traffic."),
    ("reward", "scaled slack; higher", "Mean (deadline allowance - latency) / 5. On the same traces this is an affine restatement of mean latency."),
    ("latency_reduction_pct", "relative percent; positive is better", "100 * (baseline mean latency - RL mean latency) / baseline mean latency; ratio of means."),
    ("ontime_gain_pp", "percentage points; positive is better", "100 * (RL completion fraction - baseline completion fraction). Different from relative percent."),
    ("crossed_ci_*", "percentile interval", "20,000 paired, crossed seed/trace bootstrap draws, random seed 20261118; pointwise 95%, not simultaneous."),
    ("trace_only_ci_*", "percentile interval", "Paired trace resampling with the three trained agents held fixed; narrower scope than crossed intervals."),
    ("trace_wins", "count / 16", "Number of traces on which RL mean over 3 seeds has lower latency than the same-trace baseline."),
],columns=["metric","units_direction","definition"])

audits = pd.DataFrame([
    ("Main results completeness", "Verified", "1,536 unique rows: 576 agent rows and 192 per baseline; all 12 configurations covered."),
    ("Saved summary consistency", "Verified", "Recomputed means match outputs/run/summary.json (floating-point tolerance)."),
    ("RL beats every heuristic in 12 configurations", "Supported for means", "All 60 configuration/baseline mean-latency comparisons favor RL; this does not imply all seeds or traces win."),
    ("All 36 agents beat greedy within ~80 episodes", "Overstated", "At the saved 80-episode validation point, 22/36 are below greedy; all 12 large-disk agents are above it. Validation is sampled every 40 episodes."),
    ("Large-disk advantage", "Qualify", "Only 0.10-0.50% mean reduction by policy; all four crossed latency intervals include zero."),
    ("Tight/medium gains are certain in every policy", "Not established", "5/8 constrained-disk crossed intervals are wholly positive; tight LRU/LFU and medium GDSF include zero."),
    ("Heuristics collapse as disks shrink", "Overgeneralized", "Greedy_resources latency rises from tight 4.44 to medium 6.81; Random latency is largest on large disks. Disk effects are non-monotonic."),
    ("Higher hit rate implies better scheduling", "Contradicted as a general rule", "Image_priority has higher hit rate than RL on tight/medium disks yet much worse latency and on-time performance."),
    ("RL evicts 10-23% fewer images", "Supported with rounding", "Same-policy tight/medium reductions are 10.00-23.65%; large disk has no evictions for either method."),
    ("LRU replay represents average improvement", "Does not represent all seeds/traces", "Trace-0 seed-0 is an illustration; the aggregate uses 16 traces and 3 seeds. Replay values are rounded."),
    ("Reproduce saved main evaluation immediately", "Artifacts missing", "Main data directory and models.pkl are absent in this checkout. CSV analysis is reproducible; checkpoint inference cannot be rerun from saved files alone."),
    ("Legacy evaluation episodes=400", "Metadata caveat", "Evaluation manifest contains a 400-episode CLI default; training manifest and CSV show 10 actual episodes, selected checkpoint episode 10."),
    ("Paired main reward identity", "Verified", f"latency + 5*reward is constant by trace across methods/configurations within {reward_identity_error:.2g} slots."),
],columns=["claim_or_check","assessment","evidence"])

tables = {
    "Folder guide":folder_df, "Run settings":settings, "Metric dictionary":metric_defs,
    "Main config means":means, "Disk method means":disk_means, "RL vs greedy":greedy,
    "RL vs all baselines":comp, "Disk comparisons":disk_comp, "Per seed comparisons":seed_rows,
    "Paired trace comparisons":paired, "Selected checkpoints":best, "Tuning validation":ablations,
    "Legacy method means":legacy_means, "Legacy comparisons":legacy_comp, "Legacy weighting":legacy_micro,
    "Evidence audit":audits, "Replay inventory":replay_df, "Raw main test":test,
    "Raw legacy test":legacy, "Raw smoke test":read_csv("outputs/smoke/results.csv"),
    "Validation ratios":convergence, "Raw training all":pd.concat(raw_train,ignore_index=True),
    "Raw validation all":pd.concat(raw_val,ignore_index=True), "Raw val baselines all":pd.concat(raw_base,ignore_index=True),
}

# Export plain CSVs as well as a styled workbook. Comparison formulas remain editable in Excel.
for name,df in tables.items():
    df.to_csv(OUT/(name.lower().replace(" ","_")+".csv"),index=False)
notes = pd.DataFrame([
    ("Scope", "Saved local results only; main evidence is outputs/run/results.csv. Created " + DATE),
    ("Start here", "RL vs greedy gives 12 matched configurations. RL vs all baselines gives all 60 comparisons."),
    ("Aggregation", "Main results: equal-weight trace and seed means; disk tables also average four policies equally."),
    ("Independent units", "16 test workloads and 3 trained seeds per configuration; 48 agent rows are repeated observations on those workloads."),
    ("Formulas", "Latency reduction, on-time gain, hit gain and eviction reduction are Excel formulas in both RL comparison sheets."),
    ("Intervals", "Crossed seed/trace bootstrap percentile intervals; 20,000 draws; pointwise 95%; only 3 seeds and a fixed world."),
    ("Positive values", "Positive latency reduction or on-time gain favors RL. Negative values favor the named baseline."),
    ("Undefined reductions", "Eviction reduction is blank when baseline evictions are zero; zero divided by zero is not 0% improvement."),
    ("Raw validation baselines", "Main validation baseline rows repeat identical values across training-seed labels; do not count these as independent runs."),
    ("Legacy", "Separate 10-episode simulator; do not pool with main results. Legacy weighting sheet distinguishes trace vs task means."),
    ("Rebuild", "python3 analysis/review_results.py; no JAX/GPU or network required."),
],columns=["topic","explanation"])
with pd.ExcelWriter(OUT/"CHES_results_comparison.xlsx",engine="openpyxl") as writer:
    notes.to_excel(writer,sheet_name="Read me",index=False)
    for name,df in tables.items():
        df.to_excel(writer,sheet_name=name,index=False)
    wb=writer.book
    for ws in wb:
        ws.freeze_panes="A2"
        ws.auto_filter.ref=ws.dimensions
        ws.sheet_view.zoomScale=85
        ws.row_dimensions[1].height=32
        for cell in ws[1]:
            cell.fill=PatternFill("solid",fgColor="173A5E")
            cell.font=Font(color="FFFFFF",bold=True)
            cell.alignment=Alignment(wrap_text=True,vertical="center")
        for col in ws.columns:
            header=col[0].value
            sample=[str(c.value) for c in list(col)[1:101] if c.value is not None]
            width=min(52,max(14,len(str(header))+2,min(max(map(len,sample),default=10)+2,42)))
            ws.column_dimensions[col[0].column_letter].width=width
            for cell in list(col)[1:]:
                cell.alignment=Alignment(vertical="top",wrap_text=isinstance(cell.value,str))
                if isinstance(cell.value,float):cell.number_format="0.0000"
        if ws.max_row<200:
            for row in range(2,ws.max_row+1):
                max_lines=max((len(str(c.value or ""))//max(int(ws.column_dimensions[c.column_letter].width)-2,1)+1) for c in ws[row])
                ws.row_dimensions[row].height=min(100,max(22,15*max_lines))
        if ws.title in ["RL vs greedy","RL vs all baselines"]:
            cols={c.value:c.column_letter for c in ws[1]}
            def ref(k,r):return f"{cols[k]}{r}"
            for rr in range(2,ws.max_row+1):
                for out,a,b,expr in [
                    ("latency_reduction_pct","baseline_latency","agent_latency","100*({a}-{b})/{a}"),
                    ("ontime_gain_pp","agent_ontime_pct","baseline_ontime_pct","{a}-{b}"),
                    ("hit_gain_pp","agent_hit_pct","baseline_hit_pct","{a}-{b}"),
                    ("eviction_reduction_pct","baseline_evictions","agent_evictions",'IF({a}=0,"",100*({a}-{b})/{a})')]:
                    ws[ref(out,rr)]="="+expr.format(a=ref(a,rr),b=ref(b,rr))
                ws[ref("latency_reduction_pct",rr)].number_format="0.00"
            for key in ["latency_reduction_pct","ontime_gain_pp","crossed_ci_low_pct"]:
                ws.conditional_formatting.add(f"{cols[key]}2:{cols[key]}{ws.max_row}",
                    ColorScaleRule(start_type="min",start_color="F9D6CF",mid_type="percentile",mid_value=50,
                                   mid_color="FFFFFF",end_type="max",end_color="BDE3D2"))
    # Formulas recalculate on open. CSV copies carry ready-to-read numeric results.
    wb.calculation.fullCalcOnLoad=True

# Keep formulas editable while supplying numeric caches for read-only spreadsheet
# previews. openpyxl writes formulas without caches; the CSV calculations supply
# the exact cached values here without invoking another spreadsheet application.
xlsx_path=OUT/"CHES_results_comparison.xlsx"
sheet_names=["Read me"]+list(tables)
ns={"s":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
cache_paths={f"xl/worksheets/sheet{sheet_names.index(name)+1}.xml":tables[name]
             for name in ["RL vs greedy","RL vs all baselines"]}
cached_path=OUT/"comparison_cached.tmp"
with zipfile.ZipFile(xlsx_path) as zin, zipfile.ZipFile(cached_path,"w",zipfile.ZIP_DEFLATED) as zout:
    for info in zin.infolist():
        payload=zin.read(info.filename)
        if info.filename in cache_paths:
            data=cache_paths[info.filename]
            tree=ET.fromstring(payload)
            for cell in tree.findall(".//s:c",ns):
                if cell.find("s:f",ns) is None:continue
                address=cell.attrib["r"]
                column="".join(c for c in address if c.isalpha())
                row=int("".join(c for c in address if c.isdigit()))
                ci=0
                for letter in column:ci=ci*26+ord(letter)-ord("A")+1
                value=data.iloc[row-2,ci-1]
                v=cell.find("s:v",ns)
                if v is None:v=ET.SubElement(cell,"{"+ns["s"]+"}v")
                if pd.isna(value):
                    cell.set("t","str");v.text=""
                else:
                    cell.attrib.pop("t",None);v.text=repr(float(value))
            payload=ET.tostring(tree,encoding="utf-8",xml_declaration=True)
        zout.writestr(info,payload)
cached_path.replace(xlsx_path)


def save_chart(fig,name):
    path=FIG/(name+".png")
    fig.savefig(path,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return path


charts={}
fig,axes=plt.subplots(1,3,figsize=(12,3.6))
for ax,d in zip(axes,DISKS):
    z=disk_means[disk_means.disk==d].set_index("method").loc[METHODS]
    ax.barh(range(6),z.avg_latency,color=[BLUE]+[ORANGE]+["#adb9c6"]*4)
    for i,x in enumerate(z.avg_latency):ax.text(x+.12,i,f"{x:.2f}",va="center",fontsize=9)
    ax.set_yticks(range(6),["RL / CHES","Greedy latency","Greedy resources","Least load","Image priority","Random"])
    ax.invert_yaxis();ax.set_xlim(0,18);ax.set_title(d.title()+" disk");ax.set_xlabel("Mean latency (slots)")
fig.tight_layout();charts["all_methods"]=save_chart(fig,"all_methods")

fig,ax=plt.subplots(figsize=(11,4.8))
y=np.arange(12);g=greedy
ax.errorbar(g.latency_reduction_pct,y,xerr=[g.latency_reduction_pct-g.crossed_ci_low_pct,g.crossed_ci_high_pct-g.latency_reduction_pct],
            fmt="o",color=BLUE,ecolor="#8baac9",capsize=4)
ax.axvline(0,color=ORANGE,ls="--");ax.set_yticks(y,[f"{r.disk} / {r.policy}" for _,r in g.iterrows()]);ax.invert_yaxis()
ax.set_xlabel("Latency reduction vs same-policy Greedy_latency (%)\nPoint = ratio of means; line = 95% crossed seed/trace bootstrap interval")
fig.tight_layout();charts["intervals"]=save_chart(fig,"uncertainty_intervals")

fig,axes=plt.subplots(1,3,figsize=(12,3.5),sharey=True)
for ax,d in zip(axes,DISKS):
    z=convergence[(convergence.run=="run")&(convergence.disk==d)&(convergence.episode>0)]
    for p in POLICIES:
        a=z[z.policy==p].groupby("episode").ratio_to_greedy.agg(["mean","std"])
        ax.plot(a.index,a["mean"],label=p)
        ax.fill_between(a.index,a["mean"]-a["std"],a["mean"]+a["std"],alpha=.1)
    ax.axhline(1,color=ORANGE,ls="--");ax.set_title(d.title());ax.set_xlabel("Training episodes / agent")
axes[0].set_ylabel("Validation latency / greedy latency");axes[-1].legend(ncol=2,fontsize=8)
fig.tight_layout();charts["convergence"]=save_chart(fig,"main_convergence")

fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True)
for ax,d in zip(axes,DISKS):
    z=seed_rows[(seed_rows.baseline=="Greedy_latency")&(seed_rows.disk==d)]
    for s,marker in [(0,"o"),(1,"s"),(2,"^")]:
        zz=z[z.seed==s].set_index("policy").loc[POLICIES]
        ax.plot(range(4),zz.latency_reduction_pct,marker=marker,label=f"seed {s}")
    ax.axhline(0,color=ORANGE,ls="--");ax.set_xticks(range(4),POLICIES);ax.set_title(d.title())
axes[0].set_ylabel("Latency reduction vs greedy (%)");axes[-1].legend()
fig.tight_layout();charts["seeds"]=save_chart(fig,"seed_sensitivity")

fig,axes=plt.subplots(1,3,figsize=(12,3.5))
for ax,d in zip(axes,DISKS):
    z=paired[(paired.baseline=="Greedy_latency")&(paired.disk==d)]
    for p in POLICIES:
        zz=z[z.policy==p];ax.scatter(zz.baseline_latency,zz.agent_seed_mean_latency,label=p,s=22,alpha=.75)
    lo=min(z.baseline_latency.min(),z.agent_seed_mean_latency.min())*.95
    hi=max(z.baseline_latency.max(),z.agent_seed_mean_latency.max())*1.03
    ax.plot([lo,hi],[lo,hi],ls="--",color=ORANGE);ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)
    ax.set_title(d.title());ax.set_xlabel("Greedy latency (slots)")
axes[0].set_ylabel("RL latency (seed mean, slots)");axes[-1].legend(fontsize=8)
fig.tight_layout();charts["trace_scatter"]=save_chart(fig,"paired_traces")

fig,axes=plt.subplots(1,3,figsize=(12,3.6))
for ax,d in zip(axes,DISKS):
    for name in ["run_v1_ent0.3","check_ent0.1","check_decomp","check_g095","check_g090"]:
        z=convergence[(convergence.run==name)&(convergence.disk==d)&(convergence.episode>0)].groupby("episode").ratio_to_greedy.mean()
        ax.plot(z.index,z,label=name.replace("run_v1_","v1 ").replace("check_",""))
    ax.axhline(1,color="black",ls="--",lw=.8);ax.set_title(d.title());ax.set_xlabel("Episodes / agent")
axes[0].set_ylabel("Mean validation latency / greedy");axes[-1].legend(fontsize=7)
fig.tight_layout();charts["tuning"]=save_chart(fig,"tuning_checks")


text_path = TextToPath()


@lru_cache(maxsize=30000)
def text_width(text, size, bold=False):
    return text_path.get_text_width_height_descent(
        text, FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal"),
        ismath=False)[0]


def wrap_measured(text, width_points, size, bold=False):
    lines, current = [], ""
    for word in str(text).split():
        candidate = (current + " " + word).strip()
        if current and text_width(candidate, size, bold) > width_points:
            lines.append(current)
            current = word
        else:
            current = candidate
    return lines + ([current] if current else []) or [""]


class ReviewPDF:
    def __init__(self,path):
        self.pdf=PdfPages(path,metadata={"Title":"CHES results: categorized evidence and RL comparison",
            "Author":"CHES results review", "Subject":"Saved-output audit, baseline comparisons, uncertainty and limitations"})
        self.page_number=0
    def page(self,title,subtitle=""):
        self.page_number+=1
        self.fig=plt.figure(figsize=(11.69,8.27),facecolor="white")
        self.ax=self.fig.add_axes([0,0,1,1]);self.ax.set_xlim(0,1);self.ax.set_ylim(0,1);self.ax.axis("off")
        self.ax.text(.055,.955,"CHES  /  RESULTS REVIEW",fontsize=9,fontweight="bold",color=BLUE,va="top")
        title_size=min(22,22*(.89*11.69*72)/text_width(title,22,True))
        self.ax.text(.055,.912,title,fontsize=title_size,fontweight="bold",va="top")
        if subtitle:self.ax.text(.055,.865,subtitle,fontsize=10,color=MUTED,va="top")
        self.ax.plot([.055,.945],[.842,.842],color="#c9d4df",lw=.8)
        self.ax.text(.055,.035,f"{DATE}  |  Saved local outputs; time is in simulator slots unless stated otherwise.",fontsize=8,color=MUTED)
        self.ax.text(.945,.035,str(self.page_number),fontsize=9,color=MUTED,ha="right")
    def para(self,text,y=.81,size=11,color=INK,width=.89,bold=False):
        lines=wrap_measured(text,width*11.69*72,size,bold)
        lineh=size/595*1.5
        self.ax.text(.055,y,"\n".join(lines),fontsize=size,va="top",color=color,
                     linespacing=1.5,fontweight="bold" if bold else "normal")
        assert y-len(lines)*lineh > .065, ("paragraph overflow",self.page_number,y,len(lines),size)
        return y-len(lines)*lineh-.019
    def table(self,headers,rows,y=.8,widths=None,size=9):
        widths=widths or [1/len(headers)]*len(headers)
        xs=np.r_[.055,.055+np.cumsum(np.array(widths)*.89)]
        lineh=size/595*1.35
        for ri,row in enumerate([headers]+list(rows)):
            cells=[wrap_measured(value,(w*.89-.014)*11.69*72,size,ri==0) for w,value in zip(widths,row)]
            height=max(map(len,cells))*lineh+.019
            assert y-height>.065,(self.page_number,ri,y,height)
            self.ax.add_patch(Rectangle((.055,y-height),.89,height,facecolor=INK if ri==0 else ("#edf3f8" if ri%2 else "#ffffff"),edgecolor="none"))
            for ci,lines in enumerate(cells):
                self.ax.text(xs[ci]+.007,y-.009,"\n".join(lines),fontsize=size,va="top",linespacing=1.35,
                             color="white" if ri==0 else INK,fontweight="bold" if ri==0 else "normal")
            y-=height
        return y-.025
    def picture(self,path,bottom=.12,height=.52):
        ax=self.fig.add_axes([.055,bottom,.89,height]);ax.imshow(plt.imread(path));ax.axis("off")
    def end(self):
        self.pdf.savefig(self.fig);plt.close(self.fig)
    def close(self):self.pdf.close()


pdf=ReviewPDF(OUT/"CHES_results_analysis.pdf")
pdf.page("Where RL helps, and how strong the evidence is", "Review of all experiment folders, with a matched baseline for every improvement claim")
y=pdf.para("The completed main experiment supports a modest latency advantage for the learned CHES scheduler when storage is constrained. Against Greedy_latency, the strongest tested heuristic, average latency falls 3.89% on tight disks and 5.24% on medium disks. Large disks show only a 0.25% difference, which is best treated as a practical tie.",size=12)
headline=disk_comp[disk_comp.baseline=="Greedy_latency"]
y=pdf.table(["Disk","RL latency","Greedy latency","Reduction","On-time gain"],
    [[r.disk,fmt(r.agent_latency,3),fmt(r.baseline_latency,3),fmt(r.latency_reduction_pct)+"%",fmt(r.ontime_gain_pp)+" pp"] for _,r in headline.iterrows()],y=y)
y=pdf.para("Across the 12 disk/policy configurations, RL has a better mean latency than every baseline. However, all four large-disk latency intervals include zero; three of the eight constrained-disk intervals also include zero. The strongest matched evidence is tight FIFO/GDSF and medium LRU/LFU/FIFO. These are pointwise exploratory intervals, not a family-wide significance claim.",y)
y=pdf.para("The biggest relative gain against Greedy_latency is medium/FIFO: 7.52% lower latency (1.406 vs 1.521 slots), with +1.43 percentage points on-time. The lowest tight-disk RL mean is GDSF: 2.179 slots. This does not establish a statistically certain ranking between eviction policies.",y)
pdf.para("Deliverables: this PDF explains the evidence; CHES_results_comparison.xlsx contains 25 review/data sheets; CSV copies expose numeric values without spreadsheet recalculation. All figures and tables are derived from the saved artifacts, with no new training or test runs.",y,size=10)
pdf.end()

pdf.page("What every folder in outputs means", "Folder names identify experiment runs, not performance categories or train/test splits")
pdf.table(["Folder under outputs/","Purpose and coverage","How to use it"],
    [[name,folder_info[name][0]+". "+folder_info[name][1],folder_info[name][2]] for name in folder_info],
    widths=[.18,.40,.42],size=9)
pdf.end()

pdf.page("Inside each run: artifacts and reading order", "The main experiment is outputs/run; its child folders are presentation artifacts")
y=pdf.table(["File or child folder","Meaning","Review use"],[
    ["config.json","Training arguments, hyperparameters, 12/36 configuration list, dataset metadata and device.","Check workload, gamma, entropy, seeds and episode budget before comparing."],
    ["training.csv","One row per iteration and trained network; rollout metrics and losses.","Training behavior; these are sampled, exploratory rollouts, not test performance."],
    ["validation.csv","One row per checkpoint and trained network, already averaged over validation traces.","Convergence and checkpoint selection; per-validation-trace values are not retained."],
    ["validation_baselines.csv","Heuristic validation references; main run repeats identical references under 3 seed labels.","Deduplicate or average duplicates; do not count them as three independent evaluations."],
    ["results.csv / summary.json","Per-test-trace metrics / means over traces and agent seeds.","Primary evidence / convenient summary; summary alone cannot show variation."],
    ["replays/","72 JSON logs per complete run: 6 methods x 4 policies x 3 disks, trace 0, agent seed 0.","Illustrate events, placement, pulls and eviction. Not a separate experiment."],
    ["figures/","Saved PDF/PNG plots plus self-contained HTML and MP4 replay presentations.","A visual view of the same CSVs and replay JSON, not independent evidence."],
    ["progress.log and *_console.log","Timing, progress, validation printouts and postprocessing logs.","Confirm observed completion and compute time; logs may contain historical absolute paths."],
    ["models.pkl / data/","Expected checkpoint and compact NPZ data; absent from this checkout.","Required for replaying inference exactly. The review can still reproduce all CSV analyses."],
],widths=[.22,.41,.37],size=8.7)
pdf.para("Legacy gpu_benchmark has its own run/ (CSV metrics and manifests), data_full/ (world JSON plus train/val/test JSON traces), and scripts/logs for installation, GPU monitoring and timing. Its .lock and *_pid.txt files are process bookkeeping. The source API used by benchmark.py differs from the current code.",y,size=10)
pdf.end()

pdf.page("How results are categorized", "Method x eviction policy x disk regime x training seed x workload trace")
y=pdf.table(["Axis","Values and interpretation"],[
    ["Scheduling method","RL Agent / CHES; Greedy_latency; Greedy_resources; Least_load; Image_priority; Random."],
    ["Eviction policy","LRU: least recent access. LFU: fewest resident references, LRU tie-break. FIFO: oldest insertion. GDSF: size/frequency/download-cost score with inflation."],
    ["Disk regime",f"Per-node capacity as fraction of the fixed catalogue: tight 5% ({disk_cap['tight']:.2f} GB); medium 10% ({disk_cap['medium']:.2f} GB); large 100% ({disk_cap['large']:.2f} GB)."],
    ["Training seed","Main RL uses seeds 0, 1, 2: 4 policies x 3 disks x 3 seeds = 36 separately trained networks. Heuristic test rows use seed label 0 only."],
    ["Split / trace","256 training, 8 validation and 16 disjoint test traces; 2,000 tasks per trace in main metadata. One fixed 20-node topology and 50-image catalogue."],
    ["Checkpoint / episode","800 training episodes per network, 8 parallel environments per iteration, 100 iterations. Validation every 40 episodes plus episode 0."],
],widths=[.20,.80],size=10)
y=pdf.para("One result row represents one method/configuration/seed evaluated over one full test trace. Main results contain 576 RL rows (12 x 3 x 16) and 960 heuristic rows (5 x 12 x 16), totaling 1,536. The independent test workloads remain 16; the seed and policy repeats do not create thousands of independent workloads.",y)
pdf.para("Every policy/disk RL entry has its own trained network. Therefore comparisons between RL policies measure the combined learned scheduler and eviction setting. They do not isolate eviction policy while holding an identical trained scheduler fixed. Large-disk heuristic results are identical across policies because no eviction occurs.",y)
pdf.end()

pdf.page("What each baseline actually does", "All main methods use the same feasibility mask, simulator and test traces")
y=pdf.table(["Method","Decision rule in current source","What the comparison tests"],[
    ["Agent / CHES","CNN + GRU actor, masked discrete SAC; selects actor argmax at test time. Known immediate reward plus learned future-value critic during training.","Whether learned sequential placement improves on rules under the same eviction regime."],
    ["Greedy_latency","Choose feasible node with minimum predicted current-task latency, including pull queue, transfer and compute.","Main comparator: best tested heuristic in all 12 configurations; isolates added value beyond immediate-latency optimization."],
    ["Greedy_resources","Choose high node speed x free-memory fraction / (current jobs + 1).","Value of image-aware scheduling vs a resource rule."],
    ["Least_load","Fewest current jobs; small random noise breaks ties.","Value beyond load balancing without estimating pull latency."],
    ["Image_priority","Prefer an already-present image (including in-flight); among those use estimated latency, otherwise random feasible placement.","Why image locality alone does not guarantee low total latency."],
    ["Random","Uniform random score on feasible nodes; fixed evaluation PRNG stream.","A weak reference; large improvements over this baseline do not establish superiority to greedy."],
],widths=[.17,.46,.37],size=9.5)
pdf.para("The agent is not selecting the eviction algorithm dynamically. The selected algorithm is fixed per experiment; RL chooses a node, and the simulator applies that node's configured eviction rule when necessary. All methods reject only if no node is feasible.",y)
pdf.end()

pdf.page("Metric definitions and fair comparison formulas", "A percentage-point gain and a relative-percent reduction are different quantities")
y=pdf.table(["Metric","Definition and direction"],[[r.metric,r.units_direction+". "+r.definition] for _,r in metric_defs.iloc[:9].iterrows()],widths=[.18,.82],size=9)
y=pdf.para("Latency reduction (%) = 100 x (baseline mean - RL mean) / baseline mean. On-time gain (pp) = 100 x (RL fraction - baseline fraction). For example, 0.94 to 0.95 is +1 percentage point, or +1.06% relative; this review reports percentage points for rates.",y,size=10)
pdf.para("For each policy/disk, average RL over its three seeds and 16 traces; average a heuristic over the same 16 traces. Disk summaries then equally average four policies. All main traces have equal length, so task and trace weighting agree. The ratio of mean latencies differs from the mean of per-trace percentage changes; headline percentages use the ratio of means.",y,size=10)
pdf.end()

pdf.page("All tested methods: absolute main results", "Means over four eviction policies; RL also averages three training seeds")
pdf.table(["Disk","Method","Latency","On-time %","Hit %","Reject %","Evictions/trace"],
    [[r.disk,r.method,fmt(r.avg_latency,3),fmt(100*r.completion),fmt(100*r.hit_rate),fmt(100*r.rejection),fmt(r.evictions,1)] for _,r in disk_means.iterrows()],
    widths=[.09,.22,.13,.14,.13,.13,.16],size=8.3)
pdf.end()

pdf.page("How much better RL is, against each baseline", "Positive latency reduction means RL is better; each number names its comparator")
y=pdf.table(["Disk","Baseline","Latency reduction %","On-time gain pp","Traffic reduction %"],
    [[r.disk,r.baseline,fmt(r.latency_reduction_pct),fmt(r.ontime_gain_pp),fmt(r.traffic_reduction_pct)] for _,r in disk_comp.iterrows()],
    widths=[.10,.27,.23,.20,.20],size=9)
pdf.para("RL's much larger reductions against Random, Image_priority and load/resource rules should be reported separately from its smaller gain against Greedy_latency. Negative traffic reduction can coexist with better latency: pulling fewer images is not a complete scheduling objective.",y,size=10)
pdf.end()

for d,interpretation in [
    ("tight","RL reduces average latency by 2.25-5.18% across policies and raises on-time rate by 0.61-1.55 pp. GDSF has the best RL mean latency; FIFO shows the largest relative gain against its own greedy baseline. LRU and LFU crossed intervals include zero, so the mean advantage is less secure for those pairings."),
    ("medium","This is the strongest average latency improvement: 3.05-7.52% by policy, with +0.98-1.43 pp on-time. FIFO has the biggest relative improvement; LRU has the lowest absolute RL mean. LRU, LFU and FIFO intervals are positive; GDSF includes zero."),
    ("large","With no evictions, the mean gain is only 0.10-0.50%. Every latency interval includes zero, and some seeds are worse than greedy. On-time mean rises by 0.23-0.44 pp, but this review does not calculate on-time intervals. The data support treating latency as a practical tie, not a robust large-disk RL advantage."),
]:
    pdf.page(d.title()+" disks: RL vs same-policy Greedy_latency", f"Capacity per node: {disk_cap[d]:.2f} model GB; 16 matched test traces, three RL seeds")
    z=greedy[greedy.disk==d]
    y=pdf.table(["Policy","RL latency","Greedy latency","Reduction %","95% crossed interval %","Trace wins"],
        [[r.policy,fmt(r.agent_latency,4),fmt(r.baseline_latency,4),fmt(r.latency_reduction_pct),f"[{r.crossed_ci_low_pct:.2f}, {r.crossed_ci_high_pct:.2f}]",f"{r.trace_wins}/16"] for _,r in z.iterrows()],
        widths=[.10,.16,.17,.16,.26,.15],size=10)
    y=pdf.para(interpretation,y,size=11)
    y=pdf.table(["Policy","RL on-time %","Greedy on-time %","Gain pp","Hit gain pp","Eviction reduction %"],
        [[r.policy,fmt(r.agent_ontime_pct),fmt(r.baseline_ontime_pct),fmt(r.ontime_gain_pp),fmt(r.hit_gain_pp),fmt(r.eviction_reduction_pct)] for _,r in z.iterrows()],
        y=y,widths=[.10,.19,.21,.13,.16,.21],size=9.5)
    if d=="large":
        pdf.para("Large-disk policies produce the same greedy latency (1.166719 slots). Differences between their RL results therefore reflect independently learned networks; they cannot be attributed to actual eviction behavior. Few trace wins despite a slightly better mean show that some larger wins offset many small losses.",y,size=10)
    else:
        pdf.para("Each comparison holds the disk regime and eviction rule fixed. These are mean effects for one fixed topology/catalogue and this workload generator. Separate seed results and every matched trace are included in the workbook, so difficult cases remain visible.",y,size=10)
    pdf.end()

pdf.page("Storage and network costs behind the latency gain", "Secondary metrics vs Greedy_latency; reductions are relative to the same policy/disk")
y=pdf.table(["Disk/policy","RL / greedy evictions","RL / greedy pulls","RL / greedy GB","Wait reduction %","Reject reduction pp"],
    [[f"{r.disk}/{r.policy}",f"{r.agent_evictions:.1f} / {r.baseline_evictions:.1f}",f"{r.agent_downloads:.1f} / {r.baseline_downloads:.1f}",
      f"{r.agent_downloaded_gb:.0f} / {r.baseline_downloaded_gb:.0f}",fmt(r.wait_reduction_pct),fmt(r.rejection_reduction_pp,3)] for _,r in greedy.iterrows()],
    widths=[.17,.20,.17,.18,.14,.14],size=9)
y=pdf.para("For tight and medium disks, RL evicts 10.00-23.65% fewer images than greedy, and generally needs fewer pulls and downloaded GB. Higher hit rates and less image wait are consistent with better placement preserving useful images. These correlations support a mechanism; they do not prove which network feature or loss component causes the gain.",y,size=10)
pdf.para("A cache hit is not the same as a coalesced pull. Also, Image_priority achieves higher cache hit rate than RL under tight/medium disks, yet much worse latency. Compute heterogeneity, congestion and task placement still matter. Avoid optimizing or interpreting hit rate in isolation.",y,size=10)
pdf.end()

pdf.page("Uncertainty: average wins are not universal wins", "Crossed resampling keeps workload pairing and distinguishes training seeds from traces")
pdf.para("Intervals resample 16 trace IDs jointly for agent and baseline and resample 3 trained seeds independently, averaging the crossed seed-by-trace cells. The report uses 20,000 draws with random seed 20261118. Workbook trace-only intervals hold the three trained agents fixed. Neither estimates variation across new topologies or catalogues.",size=10.5)
pdf.picture(charts["intervals"],bottom=.17,height=.50)
pdf.para("Five of eight constrained-disk intervals are wholly positive; all four large-disk intervals include zero. Intervals are exploratory, pointwise 95% and unadjusted for 12 comparisons. With only three seeds, seed uncertainty remains weakly estimated. An interval including zero is not proof of equivalence.",y=.135,size=9.5)
pdf.end()

pdf.page("Sensitivity to the trained seed", "Same-policy baseline, all 16 test traces; each point represents one trained network")
pdf.picture(charts["seeds"],bottom=.43,height=.38)
negative=seed_rows[(seed_rows.baseline=="Greedy_latency")&(seed_rows.latency_reduction_pct<0)]
y=pdf.para(f"All 24 tight/medium trained networks beat their matched greedy baseline in mean test latency. On large disks, {len(negative)} of 12 networks lose to greedy. This is why 'all 12 configurations win on average' should not be restated as 'every trained agent wins'.",y=.40)
pdf.table(["Large disk policy","Seed 0 reduction %","Seed 1 reduction %","Seed 2 reduction %"],
    [[p]+[fmt(seed_rows[(seed_rows.baseline=="Greedy_latency")&(seed_rows.disk=="large")&(seed_rows.policy==p)&(seed_rows.seed==s)].iloc[0].latency_reduction_pct,3) for s in range(3)] for p in POLICIES],
    y=y,widths=[.25,.25,.25,.25],size=10)
pdf.end()

pdf.page("Matched workloads and the replay caveat", "Points below the diagonal favor RL; each point averages RL's three seeds on one trace")
pdf.picture(charts["trace_scatter"],bottom=.40,height=.41)
y=pdf.para("Trace difficulty changes the outcome. For tight GDSF, the seed-mean agent beats greedy on 16/16 test traces; tight FIFO wins 15/16. Medium policy win counts range from 10/16 to 14/16. Large-disk win counts are only 3/16 to 7/16 despite slightly favorable overall means.",y=.37)
a0=test[(test.method=="Agent")&(test.policy=="LRU")&(test.disk=="tight")&(test.seed==0)&(test.trace==0)].iloc[0]
g0=test[(test.method=="Greedy_latency")&(test.policy=="LRU")&(test.disk=="tight")&(test.trace==0)].iloc[0]
y=pdf.para(f"The LRU/tight showcase uses seed 0 and test trace 0: RL latency {a0.avg_latency:.3f} vs greedy {g0.avg_latency:.3f} slots, so RL is worse in that animation. This is compatible with the full seed/trace mean gain. The 72 replay files cover only trace 0 and the first training seed, not every test case.",y)
pdf.para("Replay values are rounded for visualization; use results.csv for exact summary comparisons. A showcase should be labeled as one case and accompanied by aggregate statistics. Selecting a favorable animation is not additional test evidence.",y,size=10)
pdf.end()

pdf.page("Main training: learning is rapid, superiority is conditional", "Held-out validation mean over three seeds; band = seed standard deviation, not a confidence interval")
pdf.picture(charts["convergence"],bottom=.38,height=.43)
v80=convergence[(convergence.run=="run")&(convergence.episode==80)]
y=pdf.para(f"At the recorded 80-episode point, {(v80.ratio_to_greedy<1).sum()}/36 agents beat greedy on validation: all 12 tight-disk agents, 10/12 medium-disk agents and 0/12 large-disk agents. Therefore the README's 'all 36 below the best heuristic within ~80 episodes' claim is not supported by the saved checkpoints.",y=.35)
y=pdf.para("Training continues to episode 800. The final validation ratio averaged over policies/seeds is approximately 0.953 on tight, 0.969 on medium and 1.013 on large disks. A ratio above 1 means worse than greedy. Stable learning curves and low critic loss do not themselves establish superiority over a strong baseline.",y)
pdf.para("Main progress.log reaches iteration 100/100 and 800 episodes, with elapsed 59m29s. This is wall time for the batched training loop, including periodic work recorded in that loop; it is not single-task inference latency, nor a controlled CPU/GPU speed benchmark.",y,size=10)
pdf.end()

pdf.page("Checkpoint selection: best validation vs last model", "Evaluation code uses best_actor selected by mean validation reward, separately for every network")
rows=[]
for d in DISKS:
    for p in POLICIES:
        z=best[(best.disk==d)&(best.policy==p)].sort_values("seed")
        rows.append([f"{d}/{p}",", ".join(str(int(e)) for e in z.best_validation_episode),
                     fmt(z.best_validation_ratio.mean(),4),fmt(z.last_validation_ratio.mean(),4),
                     ", ".join("never" if pd.isna(e) else str(int(e)) for e in z.first_recorded_below_greedy_episode)])
y=pdf.table(["Config","Best episode (seeds 0/1/2)","Best val ratio mean","Last val ratio mean","First below greedy (0/1/2)"],
    rows,widths=[.16,.25,.18,.18,.23],size=8.8)
y=pdf.para("On fixed validation traces, reward is an affine inverse of latency, so maximizing mean reward selects the minimum mean validation latency. Ties keep the earlier checkpoint. Best episodes above are inferred from validation.csv using the same rule; absent models.pkl prevents verifying the exact serialized parameters.",y,size=10)
pdf.para("Test performance can differ from validation and is computed using selected checkpoints, not necessarily episode 800. The reported test results are not evidence of test-based checkpoint selection. Frequent validation model selection can still overfit a small validation set; retain an untouched test suite for future revisions.",y,size=10)
pdf.end()

pdf.page("What the tuning folders show", "Validation-only exploratory comparisons; the runs do not have equal seeds, duration or checkpoint cadence")
rows=[]
for name in ["run_v1_ent0.3","check_ent0.1","check_decomp","check_g095","check_g090","run"]:
    z=ablations[ablations.run==name].set_index("disk")
    se=settings[settings.run==name].iloc[0]
    rows.append([name,fmt(se.gamma),fmt(se.entropy_ratio),f"{se.observed_training_episodes} / {se.last_validation_episode}",
                 *[fmt(z.loc[d,"last_validation_ratio"],4) for d in DISKS],fmt(z.last_critic_loss.mean(),3)])
y=pdf.table(["Run","Gamma","Entropy","Last train / val ep","Tight ratio","Medium ratio","Large ratio","Last critic loss"],rows,
    widths=[.22,.08,.09,.15,.12,.12,.12,.10],size=8.6)
y=pdf.para("Ratios are agent validation latency / matching greedy latency, averaged equally over policies and available seeds. The earlier gamma 0.98 runs drift upward on large disks; reducing gamma to 0.9 keeps large-disk ratios much closer to 1 and lowers final critic loss. This supports a stability choice, not a universal proof that gamma 0.9 is optimal.",y,size=10.5)
y=pdf.para("check_ent0.1 lacks an explicit critic-decomposition flag; the README identifies it as the older plain critic. check_decomp introduces the known-reward critic. The gamma 0.95 and 0.90 checks use that critic. The first full attempt requests 800 episodes but only 288 training and 280 validation episodes are present; no test CSV is saved for that run.",y,size=10.5)
pdf.para("The checks have one seed and 240 episodes each; the final run has three seeds and 800 episodes. Causal claims about hyperparameters require matched multi-seed runs with a common budget and selection rule. Do not pool these validation numbers with final test metrics.",y,size=10.5)
pdf.end()

pdf.page("Tuning trajectories", "The same qualitative stability story appears across the saved checkpoints")
pdf.picture(charts["tuning"],bottom=.34,height=.47)
y=pdf.para("The early high-discount variants gain on tight disks while degrading gradually on large disks. The gamma 0.9 check sacrifices some constrained-disk validation gain for a more stable large-disk trajectory. The best policy is therefore conditional on the performance objective and storage regime.",y=.30)
pdf.para("These plots average validation ratios over policies and the seeds available in each folder. The first variant has three seeds; the short checks have one. Temporal dependence makes checkpoint-to-checkpoint points unsuitable as independent replicates for significance tests. Use new seeds and workload worlds as replicates.",y)
pdf.end()

pdf.page("Legacy GPU benchmark: a separate result", "outputs/gpu_benchmark/run has an earlier simulator, one LRU/tight seed and only 10 training episodes")
y=pdf.table(["Method","Mean latency (legacy units)","On-time %","Hit %","Evictions / trace"],
    [[r.method,fmt(r.avg_latency,3),fmt(100*r.completion_ratio),fmt(100*r.hit_rate),fmt(r.evictions,1)] for _,r in legacy_means.iterrows()],
    widths=[.25,.24,.17,.16,.18],size=10)
lg=legacy_comp[legacy_comp.baseline=="Greedy_latency"].iloc[0]
y=pdf.para(f"Against greedy in this legacy benchmark, RL has {abs(lg.latency_reduction_pct):.2f}% higher latency ({lg.agent_latency:.3f} vs {lg.baseline_latency:.3f}) and {abs(lg.ontime_gain_pp):.2f} pp lower on-time performance. It also loses to Image_priority in mean latency. These files do not demonstrate a converged RL advantage.",y)
y=pdf.para(f"The timing summary reports {legacy_summary['training_seconds']:.1f} seconds for training and {legacy_summary['evaluation_seconds']:.1f} seconds for evaluation. Training includes warm start and validation. The manifest records 100 behavior-cloning updates, potential reward, history 8 and a different source hash. Current main training uses history 4, a different reward/critic setup and compiled batched rollouts.",y,size=10)
pdf.para("Do not compare absolute latency or speedup across the two simulators as a controlled improvement experiment. Legacy traces vary in task count, so its published summary is an unweighted trace mean; task-weighted means are supplied separately in the workbook. Its evaluation manifest's episodes=400 is a CLI default, not the actual training budget.",y,size=10)
pdf.end()

pdf.page("Evidence audit: claims to retain and qualify", "Checks refer to the supplied artifacts and current source, not an independent rerun of training")
pdf.table(["Claim / check","Assessment","Evidence"],[[r.claim_or_check,r.assessment,r.evidence] for _,r in audits.iloc[:9].iterrows()],
          widths=[.27,.19,.54],size=9)
pdf.end()

pdf.page("Limits of the evidence and practical interpretation", "Scope, mechanism and statistical strength should accompany any headline improvement")
y=.81
for text in [
    "Workload scope: the main metadata describe synthetic request traces on one fixed topology and catalogue. New trace seeds test new sequences within that world; they do not demonstrate generalization across clusters, demand models, catalogue sizes or real deployments.",
    "Simulator scope: admitted task compute time is fixed using concurrency at admission, with no later re-sharing. There is no image layer sharing, shared registry congestion or cloud offload. Predicted current-action latency equals realized model latency, making Greedy_latency unusually well informed. Slots are normalized time units; this review does not convert them to production seconds.",
    "Metric scope: average latency includes a synthetic rejection penalty, and completion means on-time ratio. Main results.csv does not retain p95/p99 latency, energy, scheduling inference time or measured network contention. Replay trace 0 cannot establish tail performance across all traces and seeds.",
    "Statistical scope: only three trained seeds and 16 workload traces. The crossed bootstrap respects repeated workloads but cannot manufacture missing world-level replication. Intervals are unadjusted for multiple comparisons. On-time, hit and cost changes here are descriptive; only latency receives intervals.",
    "Attribution: higher hits, fewer evictions and less image wait are consistent with RL learning useful placement decisions. The saved runs do not isolate temporal features, victim-popularity features, CNN locality or critic decomposition under a matched multi-seed test design. Describe mechanisms as supported interpretations, not proven causal effects.",
    "Reproducibility: raw CSVs, configurations, logs, summaries and rounded replay logs are present. Main NPZ data and checkpoints are absent, and older tuning folders do not record complete source snapshots. This review can reproduce the saved-number analysis but cannot independently confirm checkpoint inference or original workload generation.",
]:y=pdf.para(text,y,size=10.5)
pdf.end()

pdf.page("Review decisions and recommended next experiments", "Prioritize the strongest baseline and storage regimes where a practical gain exists")
y=pdf.table(["Review question","Assessment / next action"],[
    ["Is RL better than a strong heuristic?","Mean latency: yes on the supplied test suite, with the useful advantage concentrated on tight/medium disks. Always name Greedy_latency, the same disk and the same eviction policy."],
    ["Where is the strongest gain?","Medium FIFO: 7.52% lower mean latency vs Greedy_latency/FIFO. Tight GDSF offers the lowest tight-disk RL latency and wins all 16 traces after seed averaging."],
    ["Does RL justify extra complexity on large disks?","Not demonstrated here: 0.25% average latency difference, intervals spanning zero, no measured scheduler overhead or operational cost. Greedy is a strong practical candidate in this regime."],
    ["What should the comparison headline say?","On one fixed synthetic world, RL reduces mean latency vs same-policy greedy by 2.25-5.18% on tight disks and 3.05-7.52% on medium disks; large-disk mean differences are 0.10-0.50%."],
    ["First additional evidence to collect","Run more training seeds and independently generated world/catalogue seeds; preserve pairing of all baselines. Predeclare the main comparator and metrics; reserve new test worlds for final review."],
    ["Measure practical benefit","Record p95/p99 accepted-task latency, on-time/rejection intervals, CPU/GPU scheduling time, memory and training cost. Compare against a tuned greedy rule and simple cache-aware lookahead."],
    ["Test mechanism and preserve artifacts","Use matched CNN/GRU/feature/critic ablations with equal episode budgets. Archive checkpoints, exact data, source commit/hash, dependency lock and selected checkpoint IDs."],
],widths=[.29,.71],size=9.5)
pdf.para("The comparison workbook is intended for review: filter by disk or policy, inspect the named baseline and interval, then check the per-seed and paired-trace tabs before turning a mean difference into a general claim.",y,size=10)
pdf.end()

pdf.page("Source trail and how to reproduce this review", "All source inputs are local to this repository; no outside performance claims were imported")
y=pdf.table(["Evidence","Source paths relative to repository"],[
    ["Main performance","outputs/run/results.csv; summary.json; config.json"],
    ["Convergence / model selection","outputs/run/validation.csv; validation_baselines.csv; training.csv; progress.log; run.py train/evaluate"],
    ["Tuning comparisons","outputs/run_v1_ent0.3/ and outputs/check_*/: config.json, training.csv, validation.csv, validation_baselines.csv"],
    ["Legacy evidence","outputs/gpu_benchmark/run/{results.csv,train_manifest.json,evaluation_manifest.json}; benchmark_summary.json; benchmark.py"],
    ["Metric and baseline definitions","env.py: view, step, heuristic, summarize; data.py: CFG, DISKS, dataset split generator"],
    ["Documentation audit","README.md: Outputs, Results, convergence fixes and limitations. Documentation was checked against CSVs rather than accepted as ground truth."],
    ["Replay coverage","outputs/run/replays/*.json; outputs/smoke/replays/*.json; 144 JSON files inventoried, one trace/seed per config."],
    ["Generated evidence package","outputs/results_review/: comparison XLSX, PDF, CSVs, charts, analysis_summary.json and source_manifest.csv"],
    ["Analysis implementation","analysis/review_results.py. Run: python3 analysis/review_results.py. Requires numpy, pandas, matplotlib, openpyxl and pillow; no JAX or GPU."],
],widths=[.25,.75],size=9.4)
pdf.para("Automated checks cover row uniqueness, method/config/trace/seed coverage, finite and bounded metrics, zero large-disk evictions, agreement with saved summary means, reward/latency consistency, replay inventory counts and PDF table bounds. Source SHA-256 hashes and artifact sizes are exported to identify the exact files reviewed.",y,size=10)
pdf.end()
pdf.close()

for p in ["analysis/review_results.py","README.md","data.py","env.py","agent.py","run.py","plots.py","outputs/run/progress.log",
          "outputs/run/post_console.log","outputs/gpu_benchmark/benchmark.py"]:
    sources.add(ROOT/p)
manifest=pd.DataFrame([dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,
                             sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(sources)])
manifest.to_csv(OUT/"source_manifest.csv",index=False)
summary=dict(review_date=DATE,main_test_rows=len(test),main_agent_rows=int((test.method=="Agent").sum()),
             policies=POLICIES,disks=DISKS,test_traces=16,training_seeds=[0,1,2],bootstrap_draws=NBOOT,
             bootstrap_rng_seed=20261118,bootstrap_method="paired crossed resampling of seeds and traces; percentile 95%; pointwise",
             headline_disk_comparisons=headline.replace({np.nan:None}).to_dict("records"),
             constrained_positive_intervals=int(((greedy.disk!="large")&(greedy.crossed_ci_low_pct>0)).sum()),
             below_greedy_at_validation_episode_80=int((v80.ratio_to_greedy<1).sum()),
             pdf_pages=pdf.page_number,workbook_sheets=len(tables)+1,source_files=len(manifest),
             validation_checks="passed",reward_identity_max_error=reward_identity_error)
(OUT/"analysis_summary.json").write_text(json.dumps(summary,indent=2))
(OUT/"README.md").write_text("# CHES results review\n\nCreated "+DATE+" from saved local artifacts.\n\n"
    "- **CHES_results_analysis.pdf**: detailed folder guide, all main baseline comparisons, uncertainty, tuning checks, legacy results, claim audit and limitations.\n"
    "- **CHES_results_comparison.xlsx**: styled workbook with formulas, filters, raw data and metric definitions. Excel recalculates comparison formulas on open. CSV copies contain ready-to-read numeric results.\n"
    "- **analysis_summary.json**: machine-readable headline results and verification status.\n"
    "- **source_manifest.csv**: exact reviewed input paths, sizes and SHA-256 hashes.\n"
    "- **charts/**: newly generated review charts.\n\n"
    "Rebuild from the repository root with `python3 analysis/review_results.py`. No training or network access is required. "
    "Main model checkpoints and NPZ data are absent in this checkout; this reproduces saved-result analysis, not inference. "
    "The legacy GPU benchmark is deliberately assessed separately because its simulator and data format differ.\n")
print(json.dumps(summary,indent=2))
