"""Run the pinned Venus optimizer with durable, phase-local request replay."""
import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sqlite3
import sys
import time
import traceback
from unittest.mock import patch
from urllib.request import Request, urlopen

from benchmark import ROOT, HASHES, inputs, read_json
import checkpoint
import inference
import experiment_paths
import llm_router
import reliability
from utils import prepare_asap2_dataset

MODELS = ("llama3.1:8b", "gemma3:12b")
HOST = "http://localhost:11434"
BUDGET = 22356


class SafeStop(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    checkpoint.atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def api(route, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(HOST + route, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=90 if payload else 5) as response:
        return json.load(response)


def runtime(model, preload=False):
    entry = next(row for row in api("/api/tags")["models"] if row["name"] == model)
    benchmark = read_json(experiment_paths.run_path("_multi", "benchmark", experiment_paths.BENCHMARK_HISTORY) / "metadata.json")
    reference = benchmark["models"][model]
    if (entry["digest"] != reference["digest"]
            or entry["details"]["quantization_level"] != reference["details"]["quantization_level"]):
        raise RuntimeError("Model digest or quantization differs from Benchmark")
    if preload:
        api("/api/generate", {"model": model, "stream": False, "keep_alive": "10m"})
    resident = residency(model, entry["digest"])
    return dict(model=model, digest=entry["digest"], details=entry["details"],
                ollama_version=api("/api/version")["version"],
                context_length=resident["context_length"], runner=resident.get("runner"))


def residency(model, digest):
    models = api("/api/ps")["models"]
    item = next((row for row in models if row["name"] == model), None)
    if (not item or item["digest"] != digest or not item.get("size")
            or item.get("size_vram") != item["size"] or not item.get("context_length")):
        raise RuntimeError(f"Expected exact model fully resident on GPU: {model}")
    if len(models) != 1:
        raise RuntimeError("Another model is resident on the Ollama service")
    return item


def historical_inputs(model, path):
    initial, _, config, _, _ = inputs()
    train, _, _ = prepare_asap2_dataset()
    rubric = initial.read_text(encoding="utf-8")
    if (reliability.rubric_version(rubric) != HASHES[0]
            or config["revision_params"] != reliability.REVISION_PARAMS):
        raise RuntimeError("Historical rubric or revision parameters changed")
    args = argparse.Namespace(**config["arguments"])
    args.model_name = model
    args.trial = path.name
    args.run_id = path.name
    args.provider = "ollama"
    args.model_id = experiment_paths.model_id(model)
    args.preflight_run_id = path.name
    params = reliability.SCORING_PARAMS.copy()
    params["user"] = f"ASAP2_{model.replace(':', '_')}_qwen2.5_7b"
    return config, args, params, train, rubric


class Journal:
    def __init__(self, filename):
        self.db = sqlite3.connect(filename)
        self.db.executescript("""
            PRAGMA synchronous = FULL;
            CREATE TABLE IF NOT EXISTS responses
                (round_no INTEGER, ordinal INTEGER, fingerprint TEXT, role TEXT,
                 response TEXT, valid INTEGER, elapsed REAL,
                 PRIMARY KEY(round_no, ordinal));
            CREATE TABLE IF NOT EXISTS failures
                (round_no INTEGER, ordinal INTEGER, fingerprint TEXT, role TEXT,
                 error TEXT, stamp TEXT);
        """)

    def prior(self, round_no, ordinal, fingerprint):
        row = self.db.execute(
            "SELECT fingerprint,response FROM responses WHERE round_no=? AND ordinal=?",
            (round_no, ordinal)).fetchone()
        if row and row[0] != fingerprint:
            raise RuntimeError(f"Resume request mismatch at round {round_no}, request {ordinal}")
        return row[1] if row else None

    def success(self, round_no, ordinal, fingerprint, role, response, valid, elapsed):
        with self.db:
            self.db.execute("INSERT INTO responses VALUES(?,?,?,?,?,?,?)",
                            (round_no, ordinal, fingerprint, role, response, bool(valid), elapsed))

    def failure(self, round_no, ordinal, fingerprint, role, error):
        with self.db:
            self.db.execute("INSERT INTO failures VALUES(?,?,?,?,?,?)",
                            (round_no, ordinal, fingerprint, role, str(error), now()))

    def counts(self):
        count, valid = self.db.execute("SELECT count(*),coalesce(sum(valid),0) FROM responses").fetchone()
        errors = self.db.execute("SELECT count(*) FROM failures").fetchone()[0]
        return count + errors, valid, count - valid + errors


def parse_revision(response):
    return inference.parse_new_rubric(response) if isinstance(response, str) else None


def find_metric(run, number, train, rubric, qwk, accuracy, parent_count):
    folder = run / f"round_{number:03d}"
    rows = [json.loads(line) for line in (folder / "scoring.jsonl").read_text(encoding="utf-8").splitlines()]
    blocks = [rows[i:i + len(train)] for i in range(0, len(rows), len(train))]
    candidates = len(list((folder / "rubric_evolutions").glob("*.txt"))) + parent_count
    if number:
        blocks = blocks[-candidates:]
    expected = [(x["essay_id"], x["answer"]) for x in train]
    for block in blocks:
        if [(r["essay_id"], r["human_score"]) for r in block] != expected:
            raise ValueError("Scoring block is incomplete or misaligned")
        if any(r["rubric_version"] != reliability.rubric_version(rubric) for r in block):
            continue
        pairs = [(r["human_score"], r["predicted_score"]) for r in block
                 if r["predicted_score"] is not None]
        kappa = reliability.venus_qwk(pairs, len(train))
        errors = [p - y for y, p in pairs]
        if kappa is None or not math.isclose(kappa, qwk, abs_tol=1e-12):
            continue
        agreement = errors.count(0) / len(errors)
        if not math.isclose(agreement, accuracy, abs_tol=1e-12):
            continue
        freq = Counter(p for _, p in pairs)
        return dict(round=number, qwk=kappa, exact_agreement=agreement, n_valid=len(errors),
                    valid_rate=len(errors) / len(train), mae=sum(map(abs, errors)) / len(errors),
                    rmse=math.sqrt(sum(x*x for x in errors) / len(errors)),
                    signed_error=sum(errors) / len(errors),
                    human_mean=sum(y for y, _ in pairs) / len(pairs),
                    predicted_mean=sum(p for _, p in pairs) / len(pairs),
                    distribution={x: freq[x] for x in range(1, 7)},
                    rubric_sha256=reliability.rubric_version(rubric),
                    first_row=rows.index(block[0]) + 1 if not number else
                    len(rows) - len(blocks)*len(train) + next(i for i,b in enumerate(blocks) if b is block)*len(train)+1)
    raise ValueError(f"Cannot match the selected candidate to its scoring block in round {number}")


async def preflight(model, output):
    _, args, params, train, rubric = historical_inputs(model, output)
    output.mkdir(parents=True)
    info = await asyncio.to_thread(runtime, model, True)
    save_json(output / "runtime.json", info)
    save_json(output / "run_config.json", {
        "experiment": dict(experiment_paths.run_identity(args), type="preflight"),
        "runtime": info, "scoring_params": reliability.SCORING_PARAMS,
        "revision_params": reliability.REVISION_PARAMS,
    })
    try:
        sample = train[:16]
        with patch.object(inference, "ASYNC_BATCH_SIZE", 4), patch.object(inference, "ASYNC_CONCURRENCY", 1):
            responses, accuracy, qwk = await inference.evaluate_on_rubric(
                model, params, sample, rubric, None, "ASAP2", log_path=output / "scoring.jsonl")
        await asyncio.to_thread(residency, model, info["digest"])
        if qwk is None:
            raise ValueError("Preflight scoring coverage or QWK invalid")
        mistakes = [(essay, response) for essay, response in zip(sample, responses)
                    if isinstance(response, str) and inference.scoring(response, essay["answer"], "ASAP2") == 0]
        if len(mistakes) < 4:
            raise ValueError("Preflight requires at least four misgraded essays to test revision")
        for size in (4, 8, 12):
            indices = reliability.sample_errors([e for e, _ in mistakes], size,
                                                random.Random(1000000 + size), "original")
            essays, replies = zip(*(mistakes[i] for i in indices))
            examples = inference.make_examples_for_rubric_evolution(replies, essays, "ASAP2", True)
            prompt = inference.PROMPT_FOR_EVOLUTION_WITH_RATIONALE.format(
                current_rubric=rubric, examples="\n\n".join(examples))
            response = await llm_router.get_llm_response_async(
                [{"role": "user", "content": prompt}], model, reliability.REVISION_PARAMS.copy())
            (output / f"revision_{size}_raw.txt").write_text(response or "", encoding="utf-8")
            candidate = parse_revision(response)
            if not candidate or len(candidate) < 100:
                raise ValueError(f"Original revision parser did not yield a usable Rubric (B={size})")
            (output / f"revision_{size}_rubric.txt").write_text(candidate, encoding="utf-8")
            await asyncio.to_thread(residency, model, info["digest"])
        save_json(output / "passed.json", {"model": model, "runtime": info, "qwk": qwk, "accuracy": accuracy})
    except BaseException as error:
        save_json(output / "failed.json", {"error": str(error), "utc": now()})
        raise


class Run:
    def __init__(self, path, model, resume):
        self.path, self.model, self.resume = path, model, resume
        self.start = time.monotonic()
        self.round, self.ordinal, self.parent_count = 0, 0, 0
        self.stage = "startup"
        self.metrics = []
        self.lock = asyncio.Lock()
        self.replayed = 0
        self.runtime = None
        self.last_update = 0.0
        self.last_call = None
        self.abort = None

    def progress(self, status="running", error=None, force=False):
        if not force and time.monotonic() - self.last_update < 5:
            return
        self.last_update = time.monotonic()
        completed, success, failed = self.journal.counts()
        save_json(self.path / "progress.json", dict(
            model=self.model, status=status, round=self.round, stage=self.stage,
            completed_calls=completed, successful_calls=success, failed_calls=failed,
            estimated_total_calls=BUDGET, replayed_calls_this_start=self.replayed,
            updated_utc=now(), last_new_call_utc=self.last_call, elapsed_this_start_s=round(time.monotonic()-self.start, 2),
            metrics=self.metrics, error=error))

    def begin(self, directory, number):
        self.round, self.ordinal = number, 0
        self.scoring_batches = 0
        self.stage = "baseline" if number == 0 else "reflect_and_revise"
        self.progress(force=True)
        return self.real_begin(directory, number)

    def commit(self, directory, config, next_round, top_k, best_rubric, best_qwk, rng, phase_status):
        if phase_status in ("scored", "no_candidates"):
            number = next_round - 1
            if phase_status == "scored":
                metric = find_metric(self.path, number, self.train, *top_k[0], self.parent_count)
                save_json(self.path / f"round_{number:03d}" / "metrics.json", metric)
            else:
                metric = dict(round=number, status="no_candidates")
                save_json(self.path / f"round_{number:03d}" / "metrics.json", metric)
            self.metrics = [item for item in self.metrics if item["round"] != number] + [metric]
        self.real_save(directory, config, next_round, top_k, best_rubric, best_qwk, rng, phase_status)
        self.parent_count = len(top_k)
        self.progress(force=True)
        if phase_status in ("scored", "no_candidates"):
            print(f"Round {next_round-1} committed: {metric}", flush=True)

    async def guarded_request(self, messages, model_name, config, *args, **kwargs):
        async with self.lock:
            if self.abort is not None:
                raise self.abort
            if (self.path / "STOP").exists():
                raise SafeStop("STOP requested")
            self.ordinal += 1
            ordinal = self.ordinal
            role = "revision" if config["temperature"] == reliability.REVISION_PARAMS["temperature"] else "scoring"
            if role == "revision":
                self.stage = "rubric_revision"
            elif self.round == 0:
                self.stage = "baseline"
            else:
                self.stage = "candidate_scoring" if self.scoring_batches > self.parent_count * self.monte_carlo_runs else "parent_scoring"
            key = hashlib.sha256(json.dumps([model_name, config, messages], ensure_ascii=False,
                                            sort_keys=True).encode()).hexdigest()
            old = self.journal.prior(self.round, ordinal, key)
            if old is not None:
                self.replayed += 1
                self.progress()
                return old
            started = time.monotonic()
            try:
                await asyncio.to_thread(residency, model_name, self.runtime["digest"])
                response = await self.real_request(messages, model_name, config, *args, **kwargs)
                valid = (reliability.parse_venus_score(response)[1] == "ok" if role == "scoring"
                         else bool(parse_revision(response)))
                self.journal.success(self.round, ordinal, key, role, response, valid, time.monotonic()-started)
                self.last_call = now()
                self.progress()
                return response
            except Exception as error:
                self.abort = error
                self.journal.failure(self.round, ordinal, key, role, error)
                self.progress(force=True)
                raise

    async def execute(self):
        historical, args, params, self.train, rubric = historical_inputs(self.model, self.path)
        self.monte_carlo_runs = args.monte_carlo_runs
        self.path.mkdir(parents=True, exist_ok=True)
        with checkpoint.exclusive_writer(self.path):
            self.journal = Journal(self.path / "requests.sqlite3")
            try:
                if not self.resume and (self.path / "checkpoint.json").exists():
                    raise FileExistsError("Existing checkpoint requires --resume")
                if (self.path / "STOP").exists():
                    raise SafeStop("STOP file exists; remove it only when ready to resume")
                save_json(self.path / "process.json", {"pid": os.getpid(), "utc": now(), "model": self.model})
                if self.resume:
                    state = read_json(self.path / "checkpoint.json")
                    self.round = min(state["next_round"], 5)
                    self.parent_count = len(state["top_k"])
                    self.metrics = [read_json(self.path / f"round_{r:03d}" / "metrics.json")
                                    for r in range(state["next_round"])]
                self.progress(force=True)
                self.runtime = await asyncio.to_thread(runtime, self.model, True)
                prior_test = read_json(experiment_paths.run_path(experiment_paths.model_id(self.model), "preflight", self.path.name) / "passed.json")
                if prior_test["runtime"] != self.runtime:
                    raise ValueError("Formal runtime differs from successful preflight")
                self.real_begin, self.real_save = checkpoint.begin_phase, checkpoint.save
                self.real_request = llm_router.get_llm_response_async
                real_batch = inference.get_llm_responses_batch_async
                real_score = inference.evaluate_on_rubric

                async def observed_score(*args, **kwargs):
                    self.scoring_batches += 1
                    return await real_score(*args, **kwargs)

                async def guarded_batch(*args, **kwargs):
                    results = await real_batch(*args, **kwargs)
                    for result in results:
                        if isinstance(result, BaseException):
                            raise result
                    return results
                real_config = reliability.run_config

                def config_fn(arguments):
                    config = real_config(arguments)
                    config["launcher_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                    config["input_verifier_sha256"] = hashlib.sha256(Path(__file__).with_name("benchmark.py").read_bytes()).hexdigest()
                    config["initial_rubric_sha256"] = HASHES[0]
                    config["source_optimization"] = str(experiment_paths.run_path(
                        "qwen2p5-7b", "optimization", experiment_paths.QWEN_HISTORY).relative_to(ROOT))
                    config["preflight_run_id"] = self.path.name
                    config["benchmark_run_id"] = experiment_paths.BENCHMARK_HISTORY
                    return config

                with ExitStack() as stack:
                    patches = [(reliability, "ollama_metadata", lambda model: self.runtime),
                               (reliability, "run_config", config_fn),
                               (checkpoint, "begin_phase", self.begin), (checkpoint, "save", self.commit),
                               (inference, "ASYNC_BATCH_SIZE", historical["execution"]["batch_size"]),
                               (inference, "ASYNC_CONCURRENCY", historical["execution"]["concurrency"]),
                               (llm_router, "get_llm_response_async", self.guarded_request),
                               (inference, "get_llm_response_async", self.guarded_request),
                               (inference, "get_llm_responses_batch_async", guarded_batch),
                               (inference, "evaluate_on_rubric", observed_score)]
                    for obj, name, value in patches:
                        stack.enter_context(patch.object(obj, name, value))
                    await inference.optimize(args, str(self.path), self.model, params,
                                             reliability.REVISION_PARAMS.copy(), self.train, None, rubric,
                                             reliability.SEED, self.resume)
                report(self.path, self.model, self.metrics)
                self.stage = "finished"
                self.progress("completed", force=True)
            except (SafeStop, KeyboardInterrupt) as error:
                self.progress("stopped", str(error), force=True)
                print(f"Stopped: {error}", flush=True)
            except BaseException as error:
                self.progress("failed", str(error), force=True)
                raise
            finally:
                self.journal.db.close()


def report(path, model, metrics):
    state = read_json(path / "checkpoint.json")
    valid = [r for r in metrics if "qwk" in r]
    baseline = valid[0]
    best_hash = reliability.rubric_version(state["best_rubric"])
    best = next(r for r in valid if r["rubric_sha256"] == best_hash
                and math.isclose(r["qwk"], state["best_qwk"], abs_tol=1e-12))
    dq, dm = best["qwk"]-baseline["qwk"], best["mae"]-baseline["mae"]
    observed = "观察到" if dq > 0 and dm > 0 else "未观察到"
    lines = [f"# {model} 五轮独立复现实验", "",
             "同一批 100 篇 Venus 优化作文及初始 Rubric，按历史原设置执行五轮。",
             f"最终选中 Rubric 来自第 {best['round']} 轮。相对第 0 轮，QWK {dq:+.6f}、MAE {dm:+.4f}、"
             f"平均有符号误差 {best['signed_error']-baseline['signed_error']:+.4f}，{observed} QWK 提高且 MAE 恶化。",
             "历史 Qwen 对照为 QWK 0.237689 → 0.256348、MAE 0.99 → 1.32、平均有符号误差 +0.79 → +1.24。",
             "", "![逐轮 QWK 与 MAE](逐轮趋势.svg)", "",
             "| 轮次 | QWK | MAE | RMSE | 一致率 | 有符号误差 | 人工均分 | 模型均分 | 有效率 | 预测 1–6 档 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in metrics:
        if "qwk" not in r:
            lines.append(f"| {r['round']} | 无新候选 | — | — | — | — | — | — | — | — |")
            continue
        counts = ", ".join(str(x) for x in r["distribution"].values())
        lines.append(f"| {r['round']} | {r['qwk']:.6f} | {r['mae']:.3f} | {r['rmse']:.3f} | "
                     f"{r['exact_agreement']:.1%} | {r['signed_error']:+.3f} | {r['human_mean']:.3f} | "
                     f"{r['predicted_mean']:.3f} | {r['valid_rate']:.1%} | {counts} |")
    lines.extend(["", "每行对应实际入选的同一次评分，Rubric、逐篇记录及运行元数据见相应轮目录与 run_config.json。",
                  "这 100 篇参与过优化。结论限于本次优化集观察。人工 5 分只有 4 篇，6 分只有 1 篇。"
                  "Qwen 使用 Ollama 0.40.15，新增运行服务版本见配置。后续可用独立留出和重复运行验证。"])
    checkpoint.atomic_write(path / "实验报告.md", "\n".join(lines) + "\n")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="470" viewBox="0 0 920 470">',
           '<rect width="920" height="470" fill="white"/>']
    for index, (field, title, color) in enumerate([("qwk","QWK","#2365ad"),("mae","MAE","#a74721")]):
        x0 = 50 + index*450
        low = min(x[field] for x in valid)
        high = max(x[field] for x in valid)
        span = max(high-low, 0.001)
        points = [(x0+55+r["round"]*62, 352-(r[field]-low)/span*238, r) for r in valid]
        svg.append(f'<text x="{x0}" y="48" font-family="Arial" font-size="28">{title}</text>')
        svg.append(f'<path d="M {x0+42} 88 V 376 H {x0+385}" fill="none" stroke="#a8b4be"/>')
        svg.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y,_ in points)}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x,y,r in points:
            svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/><text x="{x}" y="{y-12}" text-anchor="middle" font-family="Arial" font-size="12">{r[field]:.3f}</text>')
            svg.append(f'<text x="{x}" y="401" text-anchor="middle" font-family="Arial" font-size="14">{r["round"]}</text>')
        svg.append(f'<text x="{x0+191}" y="439" font-family="Arial" font-size="15">Round</text>')
    checkpoint.atomic_write(path / "逐轮趋势.svg", "\n".join(svg + ["</svg>"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "run"])
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.id.replace("-", "").replace("_", "").isalnum():
        parser.error("Run ID must be alphanumeric with hyphens or underscores")
    experiment_paths.validate_run_id(args.id, "ollama")
    identifier = experiment_paths.model_id(args.model)
    if args.mode == "preflight":
        path = experiment_paths.run_path(identifier, "preflight", args.id)
        asyncio.run(preflight(args.model, path))
    else:
        path = experiment_paths.run_path(identifier, "optimization", args.id)
        asyncio.run(Run(path, args.model, args.resume).execute())
