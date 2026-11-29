"""Generated workloads preserve the report world and deterministic input semantics."""
import copy
import json
import math

import numpy as np
import pytest

from data import CFG, make_world
from studio_data import PRESETS, GenerationError, generate_dataset


@pytest.mark.parametrize("preset", [p["id"] for p in PRESETS])
def test_presets_are_deterministic_and_match_the_training_world(preset):
    cfg = copy.deepcopy(CFG)
    settings = dict(preset=preset, tasks=48, seed=42, rate=4, deadline=4)
    dataset = generate_dataset(settings, cfg)
    assert dataset == generate_dataset(settings, cfg)
    assert cfg == CFG
    json.dumps(dataset, allow_nan=False)
    for key, expected in make_world().items():
        np.testing.assert_array_equal(np.asarray(dataset["world"][key]), expected)
    trace = dataset["trace"]
    assert all(len(v) == 48 for v in trace.values())
    assert trace["slot"] == sorted(trace["slot"])
    assert trace["slot"][0] == 0
    assert all(type(value) is int for value in trace["slot"] + trace["img"])
    for key in ("work", "mem", "data", "x", "y", "allow"):
        assert all(math.isfinite(value) for value in trace[key])
    assert all(0 <= value <= 100 for value in trace["x"] + trace["y"])
    assert all(1 <= value <= 10 for value in trace["allow"])
    for index, row in enumerate(dataset["examples"]):
        assert row["id"] == index
        assert row["image"] == trace["img"][index]
        assert row["slot"] == trace["slot"][index]
        assert (row["type"] == "GPU") == dataset["world"]["img_gpu"][row["image"]]


def test_presets_expose_distinct_workloads():
    datasets = {p["id"]: generate_dataset({"preset": p["id"], "tasks": 120}, CFG) for p in PRESETS}
    assert datasets["cpu_only"]["summary"]["gpu_tasks"] == 0
    assert datasets["gpu_burst"]["summary"]["gpu_tasks"] == 102
    assert datasets["balanced"]["summary"]["gpu_tasks"] == 36
    assert datasets["cache_reuse"]["summary"]["unique_images"] <= 3
    assert datasets["balanced"]["summary"]["unique_images"] > 3
    assert datasets["gpu_burst"]["trace"]["slot"] != datasets["balanced"]["trace"]["slot"]
    assert generate_dataset({"seed": 42}, CFG)["trace"] != generate_dataset({"seed": 43}, CFG)["trace"]


@pytest.mark.parametrize("payload", [
    [], {"preset": "missing"}, {"preset": []}, {"tasks": 4}, {"tasks": 501}, {"tasks": True},
    {"tasks": 5.0}, {"seed": -1}, {"seed": 2**31}, {"seed": False}, {"rate": 0}, {"rate": 25},
    {"rate": "4"}, {"rate": math.nan}, {"rate": math.inf}, {"deadline": 0}, {"deadline": 11},
    {"deadline": math.nan}, {"deadline": True}, {"seed": 10**1000},
])
def test_invalid_generator_values_are_rejected(payload):
    with pytest.raises(GenerationError):
        generate_dataset(payload, CFG)


@pytest.mark.parametrize("count,rate,deadline", [(5, 1, 1), (500, 24, 10)])
def test_generator_bounds(count, rate, deadline):
    dataset = generate_dataset(dict(tasks=count, rate=rate, deadline=deadline), CFG)
    assert dataset["summary"]["tasks"] == count
    assert dataset["summary"]["duration_slots"] == dataset["trace"]["slot"][-1] + 1
    assert len(dataset["examples"]) == count
