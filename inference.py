"""Local CHES inference studio. Run: python3 inference.py [--port 8080].

The HTTP interface needs only the standard library. Live scheduling uses the
project's JAX dependencies; recorded replay playback works without them.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import mimetypes
import os
import pickle
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
POLICIES = ("LRU", "LFU", "FIFO", "GDSF")
DISKS = {"tight": 0.05, "medium": 0.10, "large": 1.0}
METHODS = {
    "Agent": "CHES · learned policy",
    "Greedy_latency": "Greedy latency",
    "Image_priority": "Image priority",
    "Least_load": "Least load",
    "Greedy_resources": "Greedy resources",
    "Random": "Random",
}
LOG = logging.getLogger("ches.studio")


class InputError(ValueError):
    """A request that cannot be executed as specified."""


def integer(value, name, low, high):
    if isinstance(value, bool):
        raise InputError(f"{name} must be an integer between {low} and {high}.")
    try:
        result = int(value)
    except (ValueError, TypeError, OverflowError):
        raise InputError(f"{name} must be an integer between {low} and {high}.") from None
    if str(result) != str(value) or not low <= result <= high:
        raise InputError(f"{name} must be an integer between {low} and {high}.")
    return result


def replay_metrics(replay):
    tasks = replay["tasks"]
    n = len(tasks)
    if not n:
        raise InputError("This replay has no scheduling events.")
    # Rejected tasks carry the simulator's deadline allowance + PEN latency.
    latency = [(t[9] - t[1]) if t[9] is not None else (t[13] - t[1] + 5) for t in tasks]
    return {
        "tasks": n, "avg_latency": sum(latency) / n,
        "completion": sum(t[10] for t in tasks) / n,
        "hit_rate": sum(t[5] == 1 for t in tasks) / n,
        "rejection": sum(t[4] < 0 for t in tasks) / n,
        "evictions": sum(len(t[6]) for t in tasks),
        "downloads": sum(t[5] == 3 for t in tasks),
        "dl_gb": sum(replay["images"][t[3]]["size"] for t in tasks if t[5] == 3),
    }


class Studio:
    def __init__(self, root=ROOT, outputs=None, data=None, device="cpu"):
        self.root = Path(root).resolve()
        self.outputs = Path(outputs or self.root / "outputs").resolve()
        self.data = Path(data).resolve() if data else None
        self.device = device
        self.runs = {}
        self.jobs = OrderedDict()
        self.datasets = OrderedDict()
        self.dataset_in_use = None
        self.lock = threading.Lock()
        self.busy = False
        self.scan()

    def scan(self):
        """Only register this repository's checkpoint/replay format."""
        runs = {}
        for path in sorted(self.outputs.glob("*/config.json")):
            try:
                config = json.loads(path.read_text())
                configs = config["configs"]
                if not configs or any(len(c) != 3 or c[0] not in POLICIES or c[1] not in DISKS for c in configs):
                    continue
                run = path.parent
                replays = []
                for method in METHODS:
                    for policy in POLICIES:
                        for disk in DISKS:
                            if (run / "replays" / f"{method}_{policy}_{disk}_test0.json").is_file():
                                replays.append([method, policy, disk])
                runs[run.name] = {
                    "path": run, "config": config, "id": run.name,
                    "label": "Report model" if run.name == "run" else run.name,
                    "checkpoint": (run / "models.pkl").is_file(),
                    "configs": configs, "replays": replays,
                    "seeds": sorted({int(c[2]) for c in configs}),
                    "episodes": config.get("args", {}).get("episodes", 0),
                }
            except (OSError, ValueError, KeyError, TypeError):
                LOG.warning("Skipping invalid run configuration: %s", path)
        self.runs = runs

    def catalog(self):
        self.scan()
        from studio_data import PRESETS
        deps = all(importlib.util.find_spec(m) is not None for m in ("numpy", "jax", "optax"))
        # The public workspace follows the report experiment. Tuning and smoke
        # folders remain readable internally, without cluttering model selection.
        visible = [self.runs["run"]] if "run" in self.runs else list(self.runs.values())[:1]
        return {
            "runs": [{k: v for k, v in r.items() if k not in ("path", "config")} for r in visible],
            "methods": [{"id": k, "label": v} for k, v in METHODS.items()],
            "policies": list(POLICIES), "disks": DISKS,
            "live_available": deps, "device": self.device,
            "default_run": "run" if "run" in self.runs else next(iter(self.runs), None),
            "dataset_presets": PRESETS,
            "data_available": importlib.util.find_spec("numpy") is not None,
        }

    def progress(self, run_id="run", policy="LRU", disk="tight"):
        if run_id not in self.runs or policy not in POLICIES or disk not in DISKS:
            raise InputError("Select an available report configuration.")
        run = self.runs[run_id]
        def rows(name):
            path = run["path"] / name
            if not path.is_file():
                return []
            with path.open(newline="") as stream:
                return [r for r in csv.DictReader(stream) if r["policy"] == policy and r["disk"] == disk]
        validation = rows("validation.csv")
        episodes = sorted({int(r["episode"]) for r in validation if int(r["episode"]) > 0})
        if len(episodes) < 2:
            raise InputError("This run does not contain two saved validation stages for comparison.")
        metric_keys = ("avg_latency", "completion", "hit_rate", "evictions", "rejection")
        def aggregate(items):
            return {key: sum(float(r[key]) for r in items) / len(items) for key in metric_keys}
        stages = []
        for stage, ep in (("early", episodes[0]), ("final", episodes[-1])):
            group = [r for r in validation if int(r["episode"]) == ep]
            stages.append(dict(id=stage, episode=ep, seeds=len({r["seed"] for r in group}), metrics=aggregate(group)))
        test = rows("results.csv")
        benchmarks = []
        for method in METHODS:
            group = [r for r in test if r["method"] == method]
            if group:
                benchmarks.append(dict(method=method, label=METHODS[method], metrics=aggregate(group),
                                       seeds=len({r["seed"] for r in group}), traces=len({r["trace"] for r in group})))
        return dict(run=run_id, policy=policy, disk=disk, stages=stages, benchmarks=benchmarks,
                    validation_traces=run["config"].get("data_meta", {}).get("counts", {}).get("val"),
                    provenance=f"{run_id}/validation.csv · {run_id}/results.csv",
                    note="The two stages use the same validation split. Final-stage validation is measured at the end of training. The report test results use the best validation checkpoint for each model; these are different measurements. Early weights and task replays are not available.")

    def generate(self, payload):
        from studio_data import generate_dataset, GenerationError
        if not isinstance(payload, dict):
            raise InputError("Request must be a JSON object.")
        run_id = payload.get("run", "run" if "run" in self.runs else next(iter(self.runs), None))
        if not isinstance(run_id, str) or run_id not in self.runs:
            raise InputError("Select an available training world.")
        try:
            from data import CFG
            cfg = dict(CFG, **self.runs[run_id]["config"].get("data_meta", {}).get("cfg", {}))
            dataset = generate_dataset(payload, cfg)
        except ImportError as error:
            raise InputError("Install numpy to generate test workloads.") from error
        except GenerationError as error:
            raise InputError(str(error)) from error
        dataset_id = uuid.uuid4().hex
        with self.lock:
            self.datasets[dataset_id] = {"dataset": dataset, "run": run_id}
            while len(self.datasets) > 12:
                oldest = next(key for key in self.datasets if key != self.dataset_in_use)
                del self.datasets[oldest]
        return dict(id=dataset_id, dataset=dataset)

    def validate(self, payload):
        if not isinstance(payload, dict):
            raise InputError("Request must be a JSON object.")
        run_id = payload.get("run", "run")
        if not isinstance(run_id, str) or run_id not in self.runs:
            raise InputError("Select an available training run.")
        result = dict(run=run_id)
        choices = {"source": ("replay", "live"), "method": tuple(METHODS), "policy": POLICIES,
                   "disk": tuple(DISKS), "split": ("test", "val"), "checkpoint": ("best", "last")}
        defaults = dict(source="replay", method="Agent", policy="LRU", disk="tight", split="test", checkpoint="best")
        for name, allowed in choices.items():
            value = payload.get(name, defaults[name])
            if value not in allowed:
                raise InputError(f"Invalid {name}. Choose one of: {', '.join(allowed)}.")
            result[name] = value
        result["seed"] = integer(payload.get("seed", 0), "Model seed", 0, 2**31 - 1)
        result["trace"] = integer(payload.get("trace", 0), "Trace index", 0, 9999)
        result["tasks"] = integer(payload.get("tasks", 2000), "Task limit", 1, 5000)
        compare = payload.get("compare", True)
        if not isinstance(compare, bool):
            raise InputError("Compare must be true or false.")
        result["compare"] = compare
        baseline_method = payload.get("baseline_method", "Greedy_latency")
        if baseline_method not in tuple(METHODS)[1:]:
            raise InputError("Select an available heuristic comparison method.")
        result["baseline_method"] = baseline_method
        dataset_id = payload.get("dataset")
        if dataset_id is not None:
            if result["source"] != "live":
                raise InputError("Generated workloads require live inference.")
            if not isinstance(dataset_id, str):
                raise InputError("Select a generated workload.")
            with self.lock:
                stored = self.datasets.get(dataset_id)
            if stored is None:
                raise InputError("This generated workload has expired. Generate it again in Test data.")
            if stored["run"] != run_id:
                raise InputError("This workload belongs to another training world. Generate a new one for this model.")
            result["dataset"] = dataset_id
        run = self.runs[run_id]
        if result["source"] == "replay":
            if [result["method"], result["policy"], result["disk"]] not in run["replays"]:
                raise InputError("No recorded replay exists for this configuration. Choose another run or live inference.")
            if result["split"] != "test" or result["trace"] != 0 or result["seed"] != run["configs"][0][2] or result["checkpoint"] != "best":
                raise InputError("Recorded replays use test trace 0 and the first model seed's best checkpoint.")
            # Recorded episodes are played in full; task limits apply only to fresh inference.
        elif result["method"] == "Agent":
            if not run["checkpoint"]:
                raise InputError(f"Learned weights are missing. Restore {run_id}/models.pkl, or choose recorded replay.")
            if [result["policy"], result["disk"], result["seed"]] not in [list(c) for c in run["configs"]]:
                raise InputError("No trained model matches this strategy, size, and seed.")
        return result

    def recorded(self, settings):
        run = self.runs[settings["run"]]
        def read(method):
            path = run["path"] / "replays" / f"{method}_{settings['policy']}_{settings['disk']}_test0.json"
            replay = json.loads(path.read_text())
            if replay.get("version") != 2:
                raise InputError("This replay format is not supported by the studio.")
            return {"replay": replay, "metrics": replay_metrics(replay)}
        primary = read(settings["method"])
        baseline = None
        comparison = settings.get("baseline_method", "Greedy_latency")
        if settings["compare"] and settings["method"] != comparison:
            if [comparison, settings["policy"], settings["disk"]] in run["replays"]:
                baseline = read(comparison)
        return dict(primary=primary, baseline=baseline, settings=settings, source="replay",
                    provenance="Recorded test trace · metrics cover the events in this replay", duration_seconds=0)

    def live(self, settings, progress=lambda message: None):
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        if self.device != "auto":
            os.environ["JAX_PLATFORMS"] = "cuda" if self.device == "gpu" else "cpu"
        try:
            import numpy as np
            import jax
            import jax.numpy as jnp
            import agent as A
            import env as E
            from data import CFG, make_world, make_trace, load
        except ImportError as error:
            raise InputError("Install the live inference dependencies: pip install -r requirements.txt") from error
        started = time.perf_counter()
        run = self.runs[settings["run"]]
        config = run["config"]
        cfg = dict(CFG, **config.get("data_meta", {}).get("cfg", {}))
        for key in ("max_jobs", "gpu_lambda", "gpu_alpha", "dl_div"):
            if cfg[key] != CFG[key]:
                raise InputError(f"Run setting {key} does not match this simulator version.")
        data_path = self.data
        if data_path is None:
            saved_path = Path(config.get("args", {}).get("data", "data"))
            data_path = saved_path if saved_path.is_absolute() else self.root / saved_path
        progress("Preparing request trace")
        split, trace_index = settings["split"], settings["trace"]
        if settings.get("dataset"):
            with self.lock:
                stored = self.datasets.get(settings["dataset"])
            if stored is None:
                raise InputError("This generated workload has expired. Generate it again in Test data.")
            dataset = stored["dataset"]
            world = {k: np.asarray(v, dtype=bool if k in ("node_gpu", "img_gpu") else np.float32) for k, v in dataset["world"].items()}
            trace = {k: np.asarray(v, dtype=np.int32 if k in ("slot", "img") else np.float32) for k, v in dataset["trace"].items()}
            provenance = f"Generated workload · {dataset['name']} · seed {dataset['seed']}"
        elif (data_path / "world.npz").is_file():
            world, traces, meta = load(data_path, split)
            if trace_index >= traces["img"].shape[0]:
                raise InputError(f"This dataset has {traces['img'].shape[0]} {split} traces. Choose a smaller trace index.")
            if meta.get("cfg") != cfg:
                raise InputError("Dataset configuration does not match the selected training run.")
            trace = {k: v[trace_index] for k, v in traces.items()}
            provenance = "Saved dataset"
        elif self.data:
            raise InputError("The selected data directory has no world.npz. Check --data.")
        else:
            # Same generator, world seed, split seed and trace index as training.
            world = make_world(cfg)
            trace = make_trace(world, split, trace_index, cfg)
            trace = {k: v.astype(np.float32 if v.dtype == np.float64 else v.dtype) for k, v in trace.items()}
            provenance = "Deterministic trace regenerated from the training configuration"
        trace = {k: v[:settings["tasks"]] for k, v in trace.items()}
        T, N = len(trace["img"]), len(world["node_x"])
        W = E.to_jax(world)
        tr = {k: jnp.asarray(v) for k, v in trace.items()}
        cap = E.capacity(world, DISKS[settings["disk"]])
        pid = POLICIES.index(settings["policy"])
        actor, history = None, int(config.get("hp", {}).get("history", 4))
        if settings["method"] == "Agent":
            progress("Loading trained actor")
            # Only a trusted, local training artifact selected from the run registry.
            with (run["path"] / "models.pkl").open("rb") as stream:
                ck = pickle.load(stream)
            target = (settings["policy"], settings["disk"], settings["seed"])
            try:
                index = [tuple(c) for c in ck["configs"]].index(target)
            except (KeyError, ValueError):
                raise InputError("The checkpoint does not contain the requested model configuration.") from None
            params = ck["best_actor"] if settings["checkpoint"] == "best" else ck["last"]["actor"]
            actor = jax.tree.map(lambda x: jnp.asarray(x[index]), params)
            history = int(ck["hp"]["history"])
            if actor["e1"].shape[0] != E.F:
                raise InputError("Checkpoint observation features do not match this simulator.")
        progress("Compiling scheduler · the first run can take a moment")

        def execute(method):
            heuristic = E.make_heuristic(W, method) if method != "Agent" else None
            def episode():
                def body(carry, key):
                    state, hist, valid = carry
                    view = E.view(W, cap, pid, state, tr)
                    if method == "Agent":
                        obs = E.observe(W, cap, state, view)
                        hist = jnp.concatenate([hist[1:], obs[None]])
                        valid = jnp.concatenate([valid[1:], jnp.ones(1, bool)])
                        action = jnp.argmax(jnp.where(E.mask_of(view), A.net(actor, hist, valid), -jnp.inf))
                    else:
                        action = heuristic(view, key)
                    state, _, info = E.step(W, pid, state, view, action)
                    return (state, hist, valid), info
                (state, _, _), infos = jax.lax.scan(body,
                    (E.init_state(W), jnp.zeros((history, N, E.F)), jnp.zeros(history, bool)),
                    jax.random.split(jax.random.PRNGKey(11), T))
                return E.summarize(infos, state, tr["allow"]), infos
            metrics, infos = jax.device_get(jax.jit(episode)())
            metrics = {k: float(v) for k, v in metrics.items()}
            metrics["tasks"] = T
            trace_name = f"generated_{dataset['preset']}_s{dataset['seed']}" if settings.get("dataset") else f"{split}_{trace_index:04d}"
            meta = dict(method=method, policy=settings["policy"], disk=settings["disk"], capacity=float(cap),
                        disk_frac=DISKS[settings["disk"]], trace=trace_name, slot_unit="slot")
            replay = E.replay_json(world, trace, infos, meta, slots=int(trace["slot"].max()) + 1)
            return dict(metrics=metrics, replay=replay)
        primary = execute(settings["method"])
        baseline = None
        comparison = settings.get("baseline_method", "Greedy_latency")
        if settings["compare"] and settings["method"] != comparison:
            progress(f"Evaluating {METHODS[comparison]} on the same trace")
            baseline = execute(comparison)
        return dict(primary=primary, baseline=baseline, settings=settings, source="live", provenance=provenance,
                    duration_seconds=round(time.perf_counter() - started, 3), device=str(jax.devices()[0]))

    def submit(self, payload):
        settings = self.validate(payload)
        if settings["source"] == "replay":
            return {"status": "complete", "result": self.recorded(settings)}
        with self.lock:
            if self.busy:
                raise InputError("A live run is already in progress. Wait for it to finish before starting another.")
            if settings.get("dataset") and settings["dataset"] not in self.datasets:
                raise InputError("This generated workload has expired. Generate it again in Test data.")
            self.dataset_in_use = settings.get("dataset")
            self.busy = True
            job_id = uuid.uuid4().hex
            self.jobs[job_id] = {"id": job_id, "status": "running", "message": "Starting inference"}
            while len(self.jobs) > 8:
                self.jobs.popitem(last=False)
        def work():
            def progress(message):
                with self.lock:
                    self.jobs[job_id]["message"] = message
            try:
                result = self.live(settings, progress)
                final = {"id": job_id, "status": "complete", "result": result}
            except Exception as error:
                LOG.exception("Inference job failed")
                message = str(error) if isinstance(error, InputError) else "Inference could not finish. Check the server log and the selected run's checkpoint and dataset."
                final = {"id": job_id, "status": "failed", "error": message}
            with self.lock:
                self.jobs[job_id] = final
                self.busy = False
                self.dataset_in_use = None
        threading.Thread(target=work, daemon=True).start()
        return {"id": job_id, "status": "running", "message": "Starting inference"}

    def job(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise InputError("This run has expired. Start another inference run.")
            return dict(self.jobs[job_id])


def make_handler(studio):
    static = (ROOT / "studio").resolve()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            LOG.info(format, *args)

        def reply(self, status, body, content_type="application/json; charset=utf-8"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body, allow_nan=False, separators=(",", ":")).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "same-origin")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                if url.path == "/api/catalog":
                    return self.reply(200, studio.catalog())
                if url.path == "/api/progress":
                    query = parse_qs(url.query)
                    return self.reply(200, studio.progress(query.get("run", ["run"])[0], query.get("policy", ["LRU"])[0], query.get("disk", ["tight"])[0]))
                if url.path.startswith("/api/jobs/"):
                    return self.reply(200, studio.job(url.path.rsplit("/", 1)[-1]))
                assets = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css", "/favicon.svg": "favicon.svg", "/generator.js": "generator.js", "/generator.css": "generator.css", "/workspace.css": "workspace.css"}
                name = assets.get(url.path)
                if name is None:
                    return self.reply(404, {"error": "Not found."})
                path = static / name
                return self.reply(200, path.read_bytes(), (mimetypes.guess_type(name)[0] or "application/octet-stream") + "; charset=utf-8")
            except InputError as error:
                self.reply(400, {"error": str(error)})
            except Exception:
                LOG.exception("Request failed")
                self.reply(500, {"error": "Unable to load this resource. Check the server log."})

        def do_POST(self):
            endpoint = urlsplit(self.path).path
            if endpoint not in ("/api/run", "/api/generate"):
                return self.reply(404, {"error": "Not found."})
            # Reject cross-origin browser submissions to this local inference service.
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                return self.reply(403, {"error": "Cross-origin requests are not allowed."})
            try:
                length = integer(self.headers.get("Content-Length", "0"), "Request size", 1, 16384)
                payload = json.loads(self.rfile.read(length))
                self.reply(200, studio.generate(payload) if endpoint == "/api/generate" else studio.submit(payload))
            except (InputError, ValueError, TypeError) as error:
                self.reply(400, {"error": str(error) if isinstance(error, InputError) else "Send a valid JSON request."})
            except Exception:
                LOG.exception("Run request failed")
                self.reply(500, {"error": "Unable to start inference. Check the server log."})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs", help="Directory containing training run folders")
    parser.add_argument("--data", type=Path, help="Explicit dataset directory; otherwise use the run's configuration")
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    studio = Studio(outputs=args.outputs, data=args.data, device=args.device)
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(studio))
    except OSError as error:
        parser.exit(1, f"Unable to start the studio at {args.host}:{args.port}: {error.strerror}. Try another --port.\n")
    print(f"\n  CHES Inference Studio  →  http://{args.host}:{server.server_port}\n  Press Ctrl+C to stop.\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStudio stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
