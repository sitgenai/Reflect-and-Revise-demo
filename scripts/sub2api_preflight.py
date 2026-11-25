"""Manual, bounded Responses validation; never starts an optimization run."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import inference
import reliability
import experiment_paths
import llm_provider as provider
import llm_router
import requests

MODEL = "gpt-5.6-sol"


def usage_sum(rows):
    result = {name: sum((r.get("usage") or {}).get(name, 0) for r in rows)
              for name in ("input_tokens", "output_tokens", "total_tokens")}
    result["cached_input_tokens"] = sum(
        ((r.get("usage") or {}).get("input_tokens_details") or {}).get("cached_tokens", 0)
        for r in rows)
    result["missing_usage_records"] = sum(r.get("usage") is None for r in rows)
    return result


class Preflight:
    def __init__(self):
        self.sent = 0
        self.out = None
        self.report = {"status":"started", "generation_budget":14, "benchmark":[],
                       "stage":"configuration", "provider":"sub2api", "model":MODEL}

    def save(self):
        if self.out:
            text = json.dumps(self.report, ensure_ascii=False, indent=2, allow_nan=False)
            key = os.environ.get("SUB2API_API_KEY", "").strip()
            if key:
                text = text.replace(json.dumps(key, ensure_ascii=False)[1:-1], "[REDACTED]")
            (self.out/"report.json").write_text(text, encoding="utf-8")

    def transport(self):
        path = self.out/"transport.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    def check(self, start, expected, output_limit):
        rows = self.transport()[start:]
        if len(rows) != expected or any(
                r["http_status"] != 200 or r["outcome"] != "success" or r["http_attempt"] != 1
                for r in rows):
            raise RuntimeError("HTTP failure or unexpected attempt count; no retry")
        for row in rows:
            tokens = (row.get("usage") or {}).get("output_tokens")
            row["exceeds_original_output_limit"] = tokens is not None and tokens > output_limit
            row["completion_confirmed"] = row.get("response_status") == "completed"
        return rows

    async def execute(self, args):
        if provider.parameter_profile() != "codex_oauth" or provider.retry_limit() != 0:
            raise RuntimeError("Requires codex_oauth profile and HTTP retries zero")
        self.report["stage"] = "connection"
        with requests.Session() as session:
            session.trust_env = False
            checks = []
            for path, auth, expected in (("/health",False,200),("/v1/models",False,401),("/v1/models",True,200)):
                response = session.get(provider.endpoint().removesuffix("/v1/responses")+path,
                    headers=provider.headers() if auth else {}, timeout=10, allow_redirects=False)
                checks.append({"path":path,"authenticated":auth,"http_status":response.status_code})
                self.report["connection_checks"] = checks
                if response.status_code != expected:
                    raise RuntimeError("Health/authentication check failed")
                if auth and not any(m.get("id")==MODEL for m in response.json().get("data",[])):
                    raise RuntimeError("Target model absent")
        now = datetime.now(timezone(timedelta(hours=9)))
        run_id = "asap2-venus-sub2api-"+now.strftime("%Y%m%d-%H%M%S")+str(int(uuid4().hex[:6],16))
        self.out = experiment_paths.run_path("gpt-5p6-sol","preflight",run_id)
        self.out.mkdir(parents=True,exist_ok=False)
        provider.set_log_directory(self.out)
        self.report.update(directory=str(self.out), runtime=provider.runtime(MODEL))
        _, rubric, train, val, test = inference.prepare_dataset("ASAP2","expert")
        if len(train)!=100 or len(test)!=302 or val or {e["essay_id"] for e in train}&{e["essay_id"] for e in test}:
            raise RuntimeError("Unexpected fixed split")
        essays = train[:4]
        self.report.update(essay_ids=[e["essay_id"] for e in essays],
                           rubric_sha256=reliability.rubric_version(rubric),
                           batch_size=4, code_sha256={name:hashlib.sha256((ROOT/name).read_text(encoding="utf-8").encode()).hexdigest()
                           for name in ("inference.py","llm_router.py","llm_provider.py","reliability.py","agent_prompts.py","rubric_prompts.py")})
        scoring = dict(reliability.SCORING_PARAMS, user="ASAP2_gpt-5.6-sol_base_expert_True_train100_iteration5_top3_bs4-8-12_mc4")
        self.report["scoring_parameter_audit"] = provider.parameter_audit(scoring)
        self.report["revision_parameter_audit"] = provider.parameter_audit(reliability.REVISION_PARAMS)
        self.save()

        async def grade(batch, concurrency):
            # Reuse scoring prompt construction and parser; log_path=None avoids format retries.
            inference.ASYNC_BATCH_SIZE = 4
            inference.ASYNC_CONCURRENCY = concurrency
            texts, _, _ = await inference.evaluate_on_rubric(
                MODEL, scoring, [dict(e) for e in batch], rubric, "", "ASAP2", log_path=None)
            rows = []
            for essay, text in zip(batch, texts):
                value, status = reliability.parse_venus_score(text)
                rows.append(dict(essay_id=essay["essay_id"], human_score=essay["answer"],
                    predicted_score=value, parse_status=status, raw_output=text, raw_output_chars=len(text),
                    rationale=inference.parse_rationale(text)))
            return rows

        self.report["stage"] = "formal_scoring"
        start = len(self.transport()); clock = time.perf_counter()
        rows = await grade(essays[:1],1)
        self.report["formal_scoring"] = dict(scores=rows,wall_seconds=time.perf_counter()-clock)
        self.save()
        observed = self.check(start,1,512)
        self.report["formal_scoring"]["transport"] = observed
        if len(rows)!=1 or rows[0]["parse_status"]!="ok":
            raise RuntimeError("Score parse failure")
        failure_text = rows[0]["raw_output"]
        source = "current_scoring"
        if rows[0]["predicted_score"]==essays[0]["answer"]:
            source = "experiments/gpt-5p6-sol/preflight/asap2-venus-sub2api-20261120-21130201/result.json"
            old = json.loads((ROOT/source).read_text(encoding="utf-8"))
            value,status = reliability.parse_venus_score(old["raw_output"])
            if (old.get("essay_id")!=essays[0]["essay_id"] or old.get("human_score")!=essays[0]["answer"]
                or old.get("rubric_sha256")!=reliability.rubric_version(rubric)
                or status!="ok" or value==essays[0]["answer"]):
                raise RuntimeError("No verified real error case")
            failure_text = old["raw_output"]
        examples = inference.make_examples_for_rubric_evolution([failure_text],essays[:1],"ASAP2",True)
        prompt = inference.PROMPT_FOR_EVOLUTION_WITH_RATIONALE.format(current_rubric=rubric,examples="\n\n".join(examples))
        self.report["stage"] = "formal_revision"
        start = len(self.transport()); clock = time.perf_counter()
        text = await llm_router.get_llm_response_async([{"role":"user","content":prompt}],MODEL,
                    dict(reliability.REVISION_PARAMS),max_retries=0,timeout=90)
        revised = inference.parse_new_rubric(text)
        self.report["formal_revision"] = dict(raw_output=text,parsed_rubric=revised,parse_ok=bool(revised),
            error_case_source=source,error_case_raw_output=failure_text,raw_output_chars=len(text),wall_seconds=time.perf_counter()-clock)
        self.save()
        self.report["formal_revision"]["transport"] = self.check(start,1,2048)
        if not revised:
            raise RuntimeError("Revision parse failure")

        for concurrency in (1,2,4):
            self.report["stage"] = "benchmark_c"+str(concurrency)
            start = len(self.transport()); clock = time.perf_counter()
            rows = await grade(essays,concurrency)
            elapsed = time.perf_counter()-clock
            item = dict(concurrency=concurrency,batch_size=4,wall_seconds=elapsed,
                requests_per_minute=240/elapsed,wall_seconds_per_request=elapsed/4,
                scores=rows,parse_success_count=sum(r["parse_status"]=="ok" for r in rows),
                order_complete=[r["essay_id"] for r in rows]==self.report["essay_ids"])
            self.report["benchmark"].append(item); self.save()
            observed = self.check(start,4,512)
            item.update(transport=observed,usage=usage_sum(observed),
                mean_http_request_seconds=sum(r["elapsed_s"] for r in observed)/4)
            if len(rows)!=4 or item["parse_success_count"]!=4 or not item["order_complete"]:
                raise RuntimeError("Benchmark parse/order failure")

        revision_seconds = self.report["formal_revision"]["wall_seconds"]
        for item in self.report["benchmark"]:
            item["estimated_hours"] = 22200/item["requests_per_minute"]/60+156*revision_seconds/3600
        eligible = [b for b in self.report["benchmark"] if b["estimated_hours"]<=10]
        chosen = min(eligible,key=lambda b:b["concurrency"]) if eligible else min(
                    self.report["benchmark"],key=lambda b:b["estimated_hours"])
        self.report.update(status="passed",recommended_concurrency=chosen["concurrency"],
            estimated_hours=chosen["estimated_hours"],ten_hour_estimate=bool(eligible),
            limitations=["Four samples only; later settings may benefit from cache warming.",
                "No server queue time exposed; HTTP latency is not pure model compute time.",
                "Revision timing uses one error case, not formal B=4/8/12.",
                "Seed, temperature and output token limit NOT enforced on this route.",
                "No allowance for throttling, round replay, service changes or extra format attempts."])

    def run(self):
        clock = time.perf_counter()
        original = provider.get_response_async
        async def bounded(*args, **kwargs):
            if self.sent>=14:
                raise RuntimeError("Generation budget exhausted")
            self.sent+=1
            return await original(*args,**kwargs)
        try:
            with patch.object(provider,"get_response_async",bounded):
                asyncio.run(provider.provider_entry(self.execute)(SimpleNamespace(provider="sub2api")))
        except Exception as error:
            self.report.update(status="stopped",error_type=type(error).__name__)
            if isinstance(error,provider.ProviderError):
                self.report["safe_error"] = str(error)
        finally:
            self.report.update(generation_calls_started=self.sent,total_wall_seconds=time.perf_counter()-clock)
            if self.out:
                observed = self.transport()
                self.report["total_recorded_usage"] = usage_sum(observed)
                self.report["output_length_observations"] = {
                    "scoring_over_original_512_tokens": sum(
                        (r.get("usage") or {}).get("output_tokens", 0) > 512
                        for r in observed if "max_output_tokens" in
                        r.get("parameter_adaptation", {}).get("removed_parameters", {}) and
                        r.get("parameter_adaptation", {}).get("original_parameters", {}).get("max_tokens") == 512),
                    "revision_over_original_2048_tokens": sum(
                        (r.get("usage") or {}).get("output_tokens", 0) > 2048
                        for r in observed if
                        r.get("parameter_adaptation", {}).get("original_parameters", {}).get("max_tokens") == 2048),
                    "completion_status_missing": sum(r.get("response_status") is None for r in observed),
                    "note": "Observed thresholds only; no server output cap is enforced."
                }
            self.save()
        summary={k:self.report.get(k) for k in ("status","directory","stage","error_type","safe_error",
            "generation_calls_started","total_wall_seconds","recommended_concurrency","estimated_hours",
            "ten_hour_estimate","total_recorded_usage","output_length_observations")}
        summary["benchmark"]=[{k:b.get(k) for k in ("concurrency","requests_per_minute",
            "wall_seconds","parse_success_count","estimated_hours")} for b in self.report["benchmark"]]
        print(json.dumps(summary,ensure_ascii=False,indent=2))
        return 0 if self.report["status"]=="passed" else 1


if __name__=="__main__":
    raise SystemExit(Preflight().run())
