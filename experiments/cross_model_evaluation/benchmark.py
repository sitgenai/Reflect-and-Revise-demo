"""Run the isolated, 10-essay Venus A/B/C Ollama benchmark."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import aiohttp
import inference
import experiment_paths
import llm_router
import reliability
from utils import MANIFEST, prepare_asap2_dataset

MODELS = ("llama3.1:8b", "gemma3:12b")
HASHES = ("629a38efaed3d96a9ab42000789a8ae2870deb1b7afd1231539049a89e1ff54a",
          "5b0a7f2a9e3b74f2bde955ba7cd6af4189624be48339930b83cf13d21d56f965")
SERVER_SETTINGS = {"OLLAMA_MAX_LOADED_MODELS": "2", "OLLAMA_NUM_PARALLEL": "1",
                   "OLLAMA_KEEP_ALIVE": "10m", "OLLAMA_DEBUG": "1"}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def inputs():
    run = experiment_paths.run_path("qwen2p5-7b", "optimization", experiment_paths.QWEN_HISTORY)
    initial, final = run / "round_000/initial_rubric.txt", run / "best_rubric.txt"
    values = tuple(reliability.rubric_version(path.read_text(encoding="utf-8")) for path in (initial, final))
    if values != HASHES:
        raise ValueError("Historical Rubric mismatch")
    config = read_json(final.with_name("run_config.json"))
    checkpoint = read_json(final.with_name("checkpoint.json"))
    if (checkpoint["config"] != config or checkpoint["next_round"] != 6
            or reliability.rubric_version(checkpoint["best_rubric"]) != HASHES[1]
            or config["split_sha256"] != digest(MANIFEST.read_bytes())
            or config["scoring_params"] != reliability.SCORING_PARAMS):
        raise ValueError("Historical checkpoint, split, or scoring configuration mismatch")
    for name, expected in config["code_sha256"].items():
        # Verify historical implementation against its immutable Git object.
        original = subprocess.check_output(["git", "show", config["git_head"] + ":" + name], cwd=ROOT)
        if digest(original.decode("utf-8").replace("\r\n", "\n").encode()) != expected:
            raise ValueError(f"Historical code mismatch: {name}")
    train, _, _ = prepare_asap2_dataset()
    with initial.with_name("scoring.jsonl").open(encoding="utf-8") as stream:
        old = [(row["essay_id"], row["human_score"]) for row in map(json.loads, stream)]
    if old != [(essay["essay_id"], essay["answer"]) for essay in train]:
        raise ValueError("Historical scoring IDs or human labels differ from the pinned split")
    return initial, final, config, train[:10], train[10:11]


def gpu_sample():
    cmd = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
           "--format=csv,noheader,nounits"]
    row = subprocess.check_output(cmd, text=True, timeout=4, creationflags=NO_WINDOW).splitlines()[0]
    name, driver, total, used, utilization = [part.strip() for part in row.split(",")]
    return dict(name=name, driver=driver, total_mib=int(total), used_mib=int(used),
                utilization_pct=int(utilization) if utilization.isdecimal() else None)


async def api(session, base, route, payload=None):
    method = "GET" if payload is None else "POST"
    async with session.request(method, base + route, json=payload,
                               timeout=aiohttp.ClientTimeout(total=90)) as response:
        response.raise_for_status()
        return await response.json()


def check_port(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", port))


async def offload_check(session, base, models):
    entries = (await api(session, base, "/api/ps"))["models"]
    by_name = {entry["name"]: entry for entry in entries}
    reasons = []
    for model in models:
        entry = by_name.get(model)
        if not entry:
            reasons.append(f"{model} missing from /api/ps")
        elif not entry.get("size") or entry.get("size_vram") is None:
            reasons.append(f"{model} GPU residency unavailable")
        elif entry["size_vram"] < entry["size"]:
            reasons.append(f"{model} CPU offload: {entry['size_vram']}/{entry['size']} bytes on GPU")
    return entries, reasons


async def unload(session, base):
    for entry in (await api(session, base, "/api/ps"))["models"]:
        await api(session, base, "/api/generate",
                  {"model": entry["name"], "keep_alive": 0, "stream": False})
    for _ in range(20):
        if not (await api(session, base, "/api/ps"))["models"]:
            return
        await asyncio.sleep(0.25)
    raise RuntimeError("Models did not unload")


class ObservedSession:
    """Preserve the original Ollama transport and record each HTTP attempt."""

    def __init__(self, session, base, directory, requests, stop, phase, essay_id):
        self.session = session
        self.base = base
        self.directory = directory
        self.requests = requests
        self.stop = stop
        self.phase = phase
        self.essay_id = essay_id

    @asynccontextmanager
    async def post(self, url, **kwargs):
        if self.stop:
            raise RuntimeError(self.stop[0])
        payload = kwargs["json"]
        model = payload["model"]
        start = time.perf_counter()
        row = {"phase": self.phase, "essay_id": self.essay_id, "model": model,
               "request_sha256": digest(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()),
               "start": start}
        try:
            async with self.session.post(self.base + "/v1/chat/completions", **kwargs) as response:
                row["http_status"] = response.status
                if response.ok:
                    body = await response.json()
                    choice = (body.get("choices") or [{}])[0]
                    value = choice.get("message", {}).get("content")
                    score, status = reliability.parse_venus_score(value)
                    row.update(response=body, parse_status=status, predicted_score=score)
                    if status != "ok" and self.phase == "timed" and self.directory.name == "C":
                        self.stop.append(f"Parallel parsing abnormality: {model} {status}")
                else:
                    row["error"] = await response.text()
                    if not self.stop:
                        self.stop.append(f"{model} HTTP {response.status}: {row['error'][:400]}")
                yield response
        except BaseException as exc:
            row.setdefault("error", f"{type(exc).__name__}: {exc}")
            if isinstance(exc, asyncio.TimeoutError) and not self.stop:
                self.stop.append(f"{model} inference request timeout")
            raise
        finally:
            row["end"] = time.perf_counter()
            row["elapsed_s"] = row["end"] - start
            self.requests.append(row)
            reliability.append_records(self.directory / f"{model.replace(':', '_')}.http.jsonl", [row])


async def condition(session, base, output, name, models, data, warmup, rubric, run_name, serial_s=None):
    directory = output / name
    directory.mkdir()
    await unload(session, base)
    stop, requests, samples, evidence, loads = [], [], [], [], {}
    stage = "load"
    timed_start = None
    baseline = await asyncio.to_thread(gpu_sample)
    stage_start = time.perf_counter()

    async def watch():
        while True:
            try:
                sample = await asyncio.to_thread(gpu_sample)
                sample.update(phase=stage, time=time.perf_counter())
                samples.append(sample)
                if serial_s and timed_start and time.perf_counter() - timed_start > 1.5 * serial_s and not stop:
                    stop.append("Parallel scoring exceeded 1.5 times the serial baseline")
                if stage in ("warmup", "timed") and not stop:
                    entries, failures = await offload_check(session, base, models)
                    evidence.append({"phase": stage, "time": time.perf_counter(), "entries": entries})
                    if failures:
                        stop.extend(failures)
            except Exception as exc:
                if not stop:
                    stop.append(f"Monitoring failed: {exc}")
            await asyncio.sleep(0.35)

    async def grade(model, essays, phase):
        batch = [dict(essay) for essay in essays]
        params = dict(reliability.SCORING_PARAMS,
                      user=f"ASAP2_{model.replace(':', '_')}_{run_name}")

        async def send(messages_list, model_name, config, concurrency):
            result = []
            for messages in messages_list:
                essay = next(item for item in batch if item["messages"] is messages)
                observed = ObservedSession(session, base, directory, requests, stop, phase, essay["essay_id"])
                try:
                    reply = await llm_router.get_llm_response_async(
                        messages, model_name, config, session=observed, timeout=90,
                        max_retries=3, concurrency=concurrency)
                except Exception as exc:
                    if not stop:
                        stop.append(f"{model} request failed: {exc}")
                    if phase == "warmup":
                        raise
                    reply = None
                result.append(reply)
            return result

        return batch, params, send

    async def score(essays, phase):
        jobs = {model: await grade(model, essays, phase) for model in models}

        async def dispatch(messages_list, model_name, config, concurrency):
            return await jobs[model_name][2](messages_list, model_name, config, concurrency)

        with patch.object(inference, "get_llm_responses_batch_async", dispatch):
            return await asyncio.gather(*(inference.evaluate_on_rubric(
                model, params, batch, rubric, None, "ASAP2",
                log_path=directory / f"{model.replace(':', '_')}.{phase}.jsonl"
            ) for model, (batch, params, _) in jobs.items()), return_exceptions=True)

    monitor = asyncio.create_task(watch())
    warm_s = timed_s = None
    load_s = None
    try:
        for model in models:
            start = time.perf_counter()
            loaded = await api(session, base, "/api/generate",
                               {"model": model, "keep_alive": "10m", "stream": False})
            loads[model] = {"wall_s": time.perf_counter() - start, "response": loaded}
        load_s = time.perf_counter() - stage_start
        entries, failures = await offload_check(session, base, models)
        evidence.append({"phase": stage, "entries": entries, "time": time.perf_counter()})
        stop.extend(failures)
        samples.append(dict(await asyncio.to_thread(gpu_sample), phase="load", time=time.perf_counter()))
        if not stop:
            stage = "warmup"
            start = time.perf_counter()
            replies = await score(warmup, "warmup")
            warm_s = time.perf_counter() - start
            stop.extend(str(reply) for reply in replies if isinstance(reply, BaseException))
            if name == "C" and any(r.get("parse_status") != "ok" for r in requests):
                stop.append("Parallel warm-up contained invalid scoring output")
        if not stop:
            stage = "timed"
            start = time.perf_counter()
            timed_start = start
            replies = await score(data, "timed")
            timed_s = time.perf_counter() - start
            stop.extend(str(reply) for reply in replies if isinstance(reply, BaseException))
            entries, failures = await offload_check(session, base, models)
            evidence.append({"phase": stage, "entries": entries, "time": time.perf_counter()})
            stop.extend(failures)
    except Exception as exc:
        stop.append(f"{type(exc).__name__}: {exc}")
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
        write_json(directory / "gpu_samples.json", samples)
        write_json(directory / "residency.json", evidence)
        await unload(session, base)

    timed = [r for r in requests if r["phase"] == "timed"]
    valid = {(r["model"], r["essay_id"]) for r in timed if r.get("parse_status") == "ok"}
    by_task = {}
    for row in timed:
        by_task.setdefault((row["model"], row["essay_id"]), row)
    failures = [row for row in timed if row.get("parse_status") != "ok"]
    times = [row["elapsed_s"] for row in timed]
    usages = [row["utilization_pct"] for row in samples if row["phase"] == "timed"
              and row["utilization_pct"] is not None]
    concurrency = False
    if len(models) == 2:
        left = [row for row in timed if row["model"] == models[0]]
        right = [row for row in timed if row["model"] == models[1]]
        concurrency = any(max(a["start"], b["start"]) < min(a["end"], b["end"])
                          for a in left for b in right)
    result = dict(name=name, models=models, target=10 * len(models), valid=len(valid),
                  attempted=len(by_task), first_valid=sum(row.get("parse_status") == "ok" for row in by_task.values()),
                  failed_http_attempts=len(failures), loads=loads, load_s=load_s,
                  warm_s=warm_s, timed_s=timed_s, median_request_s=statistics.median(times) if times else None,
                  valid_min=60 * len(valid) / timed_s if timed_s else None,
                  end_to_end_s=sum((load_s, warm_s, timed_s)) if None not in (load_s, warm_s, timed_s) else None,
                  baseline=baseline, peak_mib=max([baseline["used_mib"]] + [r["used_mib"] for r in samples]),
                  timed_mean_util=statistics.mean(usages) if usages else None, stop=stop,
                  client_overlap=concurrency, loads_observed=evidence[0]["entries"] if evidence else [])
    write_json(directory / "summary.json", result)
    return result


async def main(output, port):
    initial, final, historical, data, warmup = inputs()
    rubric = initial.read_text(encoding="utf-8")
    output.mkdir(parents=True)
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ, **SERVER_SETTINGS)
    env["OLLAMA_HOST"] = f"127.0.0.1:{port}"
    executable = shutil.which("ollama")
    if not executable:
        raise FileNotFoundError("ollama")
    execution = historical["execution"]
    async with aiohttp.ClientSession() as session:
        check_port(port)
        with (output / "ollama_server.log").open("xb") as server_log:
            process = subprocess.Popen([executable, "serve"], env=env, stdout=server_log,
                                       stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
            try:
                for _ in range(80):
                    if process.poll() is not None:
                        raise RuntimeError("Dedicated Ollama server exited during startup")
                    try:
                        version = await asyncio.wait_for(api(session, base, "/api/version"), timeout=2)
                        break
                    except (aiohttp.ClientConnectorError, asyncio.TimeoutError):
                        await asyncio.sleep(0.25)
                else:
                    raise RuntimeError("Dedicated Ollama server did not start")
                tags = (await api(session, base, "/api/tags"))["models"]
                models = {entry["name"]: entry for entry in tags if entry["name"] in MODELS}
                if len(models) != len(MODELS):
                    raise RuntimeError(f"Models missing: {set(MODELS) - models.keys()}")
                details = {model: await api(session, base, "/api/show", {"model": model}) for model in MODELS}
                write_json(output / "metadata.json", dict(
                    experiment={"layout_version": 2, "provider": "ollama", "model_id": output.parent.parent.name,
                                "run_id": output.name, "request_models": list(MODELS)},
                    benchmark_code_sha256=digest(Path(__file__).read_bytes()),
                    ollama=version, server_pid=process.pid, settings=SERVER_SETTINGS, host=base,
                    models=models, show=details, parameters=historical["scoring_params"],
                    execution={"batch_size": execution["batch_size"], "concurrency": execution["concurrency"]},
                    initial=str(initial), final=str(final), rubric_hashes=HASHES,
                    essays=[{"essay_id": item["essay_id"], "human_score": item["answer"],
                             "text_sha256": digest(item["response"].encode())} for item in data + warmup]))
                results = []
                with patch.object(inference, "ASYNC_BATCH_SIZE", execution["batch_size"]), \
                     patch.object(inference, "ASYNC_CONCURRENCY", execution["concurrency"]):
                    for name, subset in (("A", MODELS[:1]), ("B", MODELS[1:]), ("C", MODELS)):
                        if name == "C" and not all(r["valid"] == r["target"] and not r["stop"] for r in results):
                            results.append({"name": "C", "target": 20, "valid": 0,
                                            "stop": ["A or B did not complete cleanly; C skipped"]})
                            break
                        result = await condition(session, base, output, name, subset, data,
                                                 warmup, rubric, initial.parent.parent.name,
                                                 sum(r["timed_s"] for r in results) if name == "C" else None)
                        results.append(result)
                        print(f"{name}: {result['valid']}/{result['target']} valid; {result['stop']}", flush=True)
                a, b, c = results
                ratio = cold_ratio = None
                if all(r["valid"] == r["target"] and not r["stop"] for r in results):
                    ratio = (a["timed_s"] + b["timed_s"]) / c["timed_s"]
                    cold_ratio = (a["end_to_end_s"] + b["end_to_end_s"]) / c["end_to_end_s"]
                write_json(output / "benchmark_summary.json", dict(
                    conditions=results, warm_speedup=ratio, end_to_end_speedup=cold_ratio))
            finally:
                if process.poll() is None:
                    try:
                        await unload(session, base)
                    finally:
                        process.terminate()
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", default="_multi")
    parser.add_argument("--provider", choices=experiment_paths.PROVIDERS, default="ollama")
    parser.add_argument("--run_id")
    parser.add_argument("--port", type=int, default=11436)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        initial, _, _, data, warmup = inputs()
        print(f"Verified {initial} with {len(data)} timed essays and {len(warmup)} warm-up essay")
    elif args.run_id:
        experiment_paths.require_local_provider(args)
        experiment_paths.validate_run_id(args.run_id, args.provider)
        asyncio.run(main(experiment_paths.run_path(args.model_id, "benchmark", args.run_id), args.port))
    else:
        parser.error("--run_id is required for benchmark execution")
