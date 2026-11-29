"""Small, deterministic inference workloads on the existing training world."""
import math
from numbers import Integral, Real

PRESETS = [
    {"id": "balanced", "label": "Balanced mix", "description": "A varied CPU and GPU workload with regular arrivals."},
    {"id": "cache_reuse", "label": "Cache reuse", "description": "Repeated requests for a small set of popular images."},
    {"id": "gpu_burst", "label": "GPU bursts", "description": "GPU-heavy demand arriving in distinct bursts."},
    {"id": "cpu_only", "label": "CPU only", "description": "CPU services with a steady stream of arrivals."},
]


class GenerationError(ValueError):
    """Invalid workload settings."""


def _value(payload, key, default, minimum, maximum, integer=False):
    value = payload.get(key, default)
    kind = Integral if integer else Real
    if isinstance(value, bool) or not isinstance(value, kind) or not minimum <= value <= maximum or not math.isfinite(value):
        noun = "integer" if integer else "number"
        raise GenerationError(f"{key} must be a finite {noun} between {minimum} and {maximum}.")
    return int(value) if integer else float(value)


def generate_dataset(payload, cfg):
    """Return an exportable workload without loading weights or training."""
    if not isinstance(payload, dict) or not isinstance(cfg, dict):
        raise GenerationError("Generation settings and training configuration must be objects.")
    presets = {p["id"]: p for p in PRESETS}
    preset = payload.get("preset", "balanced")
    if not isinstance(preset, str) or preset not in presets:
        raise GenerationError("Choose a valid workload preset.")
    seed = _value(payload, "seed", 42, 0, 2**31 - 1, integer=True)
    count = _value(payload, "tasks", 48, 5, 500, integer=True)
    rate = _value(payload, "rate", 4, 1, 24)
    deadline = _value(payload, "deadline", 4, 1, 10)
    import json
    import numpy as np
    from data import make_world
    world = make_world(cfg)
    rng = np.random.default_rng(seed)
    gpu_mask = world["img_gpu"]
    cpu_images, gpu_images = np.flatnonzero(~gpu_mask), np.flatnonzero(gpu_mask)
    if not len(cpu_images) or not len(gpu_images):
        raise GenerationError("The training world must include CPU and GPU services.")
    if preset == "cache_reuse":
        cpu_images = rng.choice(cpu_images, size=min(2, len(cpu_images)), replace=False)
        gpu_images = rng.choice(gpu_images, size=1, replace=False)
    gpu_count = round(count * {"balanced": .3, "cache_reuse": .2, "gpu_burst": .85, "cpu_only": 0}[preset])
    use_gpu = np.arange(count) < gpu_count
    rng.shuffle(use_gpu)
    images = np.empty(count, np.int32)
    for mask, pool in ((use_gpu, gpu_images), (~use_gpu, cpu_images)):
        images[mask] = rng.choice(pool, size=int(mask.sum()))
    if preset == "gpu_burst":
        burst_size = max(5, min(24, round(rate * 2)))
        burst_gap = max(2, math.ceil(burst_size / rate * 1.6))
        slots = np.arange(count) // burst_size * burst_gap + rng.binomial(1, .18, count)
    elif preset == "cpu_only":
        slots = np.floor((np.arange(count) + rng.uniform(0, .35, count)) / rate)
    else:
        slots = np.floor(np.cumsum(rng.exponential(1 / rate, count)))
    slots = np.sort(slots.astype(np.int32))
    slots -= slots[0]
    trace = dict(slot=slots, img=images,
                 work=world["img_work"][images] * rng.uniform(.85, 1.15, count),
                 mem=world["img_mem"][images] * rng.uniform(.9, 1.1, count),
                 data=rng.uniform(.1, 1, count), x=rng.uniform(0, 100, count), y=rng.uniform(0, 100, count),
                 allow=np.clip(deadline * rng.uniform(.8, 1.2, count), 1, 10))
    trace = {k: v.tolist() for k, v in trace.items()}
    examples = [dict(id=i, slot=trace["slot"][i], type="GPU" if use_gpu[i] else "CPU", image=trace["img"][i],
                     work=trace["work"][i], memory=trace["mem"][i], data=trace["data"][i],
                     x=trace["x"][i], y=trace["y"][i], deadline=trace["allow"][i]) for i in range(count)]
    return dict(version=1, name=f"{presets[preset]['label']} · {count} tasks · seed {seed}", preset=preset, seed=seed,
                cfg=json.loads(json.dumps(cfg)), world={k: v.tolist() for k, v in world.items()}, trace=trace,
                summary=dict(tasks=count, cpu_tasks=count - gpu_count, gpu_tasks=gpu_count,
                             unique_images=len(set(trace["img"])), duration_slots=int(slots[-1]) + 1,
                             mean_deadline=float(np.mean(trace["allow"])), rate=rate), examples=examples)
