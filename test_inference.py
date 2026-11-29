"""Studio contracts, replay integrity, and parity with the original CLI evaluator."""
import json
import pickle
import threading
import time
from argparse import Namespace

import pytest

from inference import InputError, Studio, integer, replay_metrics


def test_catalog_finds_real_run_and_replays():
    catalog = Studio().catalog()
    run = next(r for r in catalog["runs"] if r["id"] == "run")
    assert len(run["configs"]) == 36
    assert len(run["replays"]) == 72
    assert catalog["default_run"] == "run"
    assert [r["id"] for r in catalog["runs"]] == ["run"]
    assert len(catalog["dataset_presets"]) == 4


def test_progress_contains_just_two_truthful_stages_and_report_methods():
    result = Studio().progress()
    assert [s["episode"] for s in result["stages"]] == [40, 800]
    assert all(s["seeds"] == 3 for s in result["stages"])
    assert len(result["benchmarks"]) == 6
    assert all(b["traces"] == 16 for b in result["benchmarks"])
    assert "Early weights and task replays are not available" in result["note"]
    assert result["stages"][0]["metrics"]["avg_latency"] > result["stages"][1]["metrics"]["avg_latency"]
    with pytest.raises(InputError):
        Studio().progress(policy="unknown")


def test_recorded_comparison_can_use_any_heuristic():
    studio = Studio()
    for method in ("Random", "Image_priority", "Least_load", "Greedy_resources", "Greedy_latency"):
        result = studio.submit({"baseline_method": method})["result"]
        assert result["baseline"]["replay"]["method"] == method
        assert [t[:4] for t in result["primary"]["replay"]["tasks"]] == [t[:4] for t in result["baseline"]["replay"]["tasks"]]


def test_generated_workloads_are_bounded_and_expire_cleanly():
    studio = Studio()
    first = studio.generate({"tasks": 12})
    studio.dataset_in_use = first["id"]
    second = studio.generate({"tasks": 12, "seed": 1})
    for seed in range(2, 15):
        studio.generate({"tasks": 12, "seed": seed})
    assert len(studio.datasets) == 12
    assert first["id"] in studio.datasets
    assert second["id"] not in studio.datasets
    with pytest.raises(InputError, match="expired"):
        studio.validate({"source": "live", "method": "Random", "dataset": second["id"]})
    with pytest.raises(InputError, match="live inference"):
        studio.validate({"dataset": first["id"]})


def test_generated_workload_is_executed_and_compared_without_training(monkeypatch):
    import agent as A
    def forbid_training(*args, **kwargs):
        pytest.fail("Inference must not train the actor")
    monkeypatch.setattr(A, "sac_update", forbid_training)
    studio = Studio()
    generated = studio.generate({"tasks": 12, "preset": "cpu_only", "seed": 17})
    settings = studio.validate({"source": "live", "method": "Random", "baseline_method": "Least_load", "tasks": 12, "dataset": generated["id"]})
    result = studio.live(settings)
    assert result["primary"]["metrics"]["tasks"] == 12
    assert result["baseline"]["replay"]["method"] == "Least_load"
    assert result["provenance"].startswith("Generated workload")
    tasks = result["primary"]["replay"]["tasks"]
    assert [t[3] for t in tasks] == generated["dataset"]["trace"]["img"]
    assert [t[1] for t in tasks] == generated["dataset"]["trace"]["slot"]
    assert all(t[2] == 0 for t in tasks)
    assert all(t[4] < 14 for t in tasks)


@pytest.mark.parametrize("method", ["Agent", "Greedy_latency", "Image_priority", "Least_load", "Greedy_resources", "Random"])
@pytest.mark.parametrize("policy", ["LRU", "LFU", "FIFO", "GDSF"])
@pytest.mark.parametrize("disk", ["tight", "medium", "large"])
def test_recorded_configurations_have_real_metrics_and_matched_baselines(method, policy, disk):
    studio = Studio()
    result = studio.submit(dict(method=method, policy=policy, disk=disk))["result"]
    primary = result["primary"]
    replay, metrics = primary["replay"], primary["metrics"]
    assert metrics["tasks"] == len(replay["tasks"]) == 2000
    assert 0 <= metrics["completion"] <= 1
    assert 0 <= metrics["hit_rate"] <= 1
    assert metrics["avg_latency"] > 0
    assert replay["method"] == method
    if method == "Greedy_latency":
        assert result["baseline"] is None
    else:
        baseline = result["baseline"]["replay"]
        assert (baseline["policy"], baseline["disk"], baseline["trace"]) == (policy, disk, replay["trace"])
        assert [t[:4] for t in baseline["tasks"]] == [t[:4] for t in replay["tasks"]]


def test_rejected_requests_are_included_in_latency():
    replay = {"images": [{"size": 4}], "tasks": [
        [0, 0, 0, 0, -1, 0, [], None, None, None, 0, 10, 20, 3],
        [1, 1, 0, 0, 0, 3, [2], 1, 2, 3, 1, 10, 20, 5],
    ]}
    metrics = replay_metrics(replay)
    assert metrics["avg_latency"] == 5  # (3 + rejection penalty 5 + latency 2) / 2
    assert metrics["rejection"] == .5
    assert metrics["completion"] == .5
    assert metrics["evictions"] == 1
    assert metrics["dl_gb"] == 4


@pytest.mark.parametrize("payload", [
    {"run": "../../"}, {"policy": "not-a-policy"}, {"method": "arbitrary-code"},
    {"source": "unknown"}, {"tasks": 0}, {"tasks": 5001}, {"tasks": True},
    {"tasks": 2.5}, {"trace": -1}, {"trace": 1}, {"seed": 1},
    {"split": "train"}, {"checkpoint": "last"}, {"compare": "yes"}, {"run": []}, [],
])
def test_invalid_requests_are_rejected(payload):
    with pytest.raises(InputError):
        Studio().submit(payload)


def test_missing_weights_never_fall_back_to_a_random_actor(tmp_path):
    run = tmp_path / "missing"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"configs": [["LRU", "tight", 0]]}))
    with pytest.raises(InputError, match="weights are missing"):
        Studio(outputs=tmp_path).submit({"run": "missing", "source": "live"})


def test_unknown_job_has_a_clear_error():
    with pytest.raises(InputError, match="expired"):
        Studio().job("missing")


def test_background_jobs_report_progress_and_prevent_overlapping_runs(monkeypatch):
    studio = Studio()
    entered, release = threading.Event(), threading.Event()
    def execute(settings, progress):
        progress("Executing test scheduler")
        entered.set()
        assert release.wait(5)
        return {"verified": True}
    monkeypatch.setattr(studio, "live", execute)
    payload = {"source": "live", "method": "Greedy_latency"}
    first = studio.submit(payload)
    try:
        assert entered.wait(2)
        assert studio.job(first["id"])["message"] == "Executing test scheduler"
        with pytest.raises(InputError, match="already in progress"):
            studio.submit(payload)
    finally:
        release.set()
    until = time.monotonic() + 2
    while studio.job(first["id"])["status"] == "running" and time.monotonic() < until:
        time.sleep(.01)
    assert studio.job(first["id"])["result"] == {"verified": True}
    assert not studio.busy


def test_failed_background_job_releases_the_engine(monkeypatch):
    studio = Studio()
    def execute(settings, progress):
        raise InputError("The selected dataset is missing.")
    monkeypatch.setattr(studio, "live", execute)
    job = studio.submit({"source": "live", "method": "Greedy_latency"})
    until = time.monotonic() + 2
    while studio.job(job["id"])["status"] == "running" and time.monotonic() < until:
        time.sleep(.01)
    assert studio.job(job["id"])["error"] == "The selected dataset is missing."
    assert not studio.busy


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None, "2.5", "-1", True])
def test_integer_validation(value):
    with pytest.raises(InputError):
        integer(value, "Task limit", 0, 10)


def test_live_actor_matches_original_cli_evaluator(tmp_path):
    """Test-only initialized weights exercise checkpoint selection, not learning quality."""
    import os
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    import numpy as np
    import agent as A
    import env as E
    import run as cli
    from data import CFG, make_world, make_trace

    path = tmp_path / "parity"
    path.mkdir()
    cfg = dict(CFG, tasks=24)
    hp = dict(A.HP, width=8, gru=8, history=2)
    configs = [("LRU", "tight", 0), ("LRU", "tight", 1)]
    actors = [A.init_net(jax.random.PRNGKey(i + 5), E.F, 8, 8) for i in range(4)]
    best = jax.tree.map(lambda a, b: np.stack([a, b]), *actors[:2])
    last = jax.tree.map(lambda a, b: np.stack([a, b]), *actors[2:])
    (path / "config.json").write_text(json.dumps({"configs": configs, "hp": hp, "data_meta": {"cfg": cfg}}))
    with (path / "models.pkl").open("wb") as f:
        pickle.dump({"configs": configs, "hp": hp, "best_actor": best, "last": {"actor": last}}, f)
    studio = Studio(outputs=tmp_path)
    world = make_world(cfg)
    trace = {k: jnp.asarray(v, dtype=jnp.float32 if v.dtype == np.float64 else v.dtype) for k, v in make_trace(world, "test", 0, cfg).items()}
    args = Namespace(width=8, history=2, batch=8, gamma=.9, ent_ratio=.1, plain_critic=False)
    original = cli.build(world, 24, args)
    cap = E.capacity(world, .05)
    for checkpoint, actor in [("best", actors[1]), ("last", actors[3])]:
        settings = studio.validate({"run": "parity", "source": "live", "seed": 1, "tasks": 24, "checkpoint": checkpoint})
        result = studio.live(settings)
        expected = jax.device_get(original["record_agent"](actor, cap, 0, trace, jax.random.PRNGKey(11)))
        actual = result["primary"]
        assert [t[4] for t in actual["replay"]["tasks"]] == np.asarray(expected["node"]).tolist()
        assert actual["metrics"]["avg_latency"] == pytest.approx(float(expected["latency"].mean()), abs=1e-5)
        assert actual["metrics"]["tasks"] == 24
        assert result["baseline"]["replay"]["method"] == "Greedy_latency"
        assert result["provenance"].startswith("Deterministic trace")
