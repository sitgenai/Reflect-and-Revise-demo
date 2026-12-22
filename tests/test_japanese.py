import argparse
import asyncio
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest
from unittest.mock import patch, AsyncMock

import agent_prompts
import checkpoint
import evaluate
import experiment_paths
import inference
import japanese_dataset as jp
import llm_provider
import reliability
import request_journal

class JapaneseDataTests(unittest.TestCase):
    def test_partition_and_original_bytes(self):
        train, val, test=jp.prepare_dataset()
        self.assertEqual((len(train),len(val),len(test)),(100,0,228))
        from collections import Counter
        self.assertEqual(Counter(r["answer"] for r in train),Counter({2:30,3:51,4:17,5:2}))
        for key in ("essay_id","student_id","response"):
            self.assertTrue({r[key] for r in train}.isdisjoint({r[key] for r in test}))
        source=json.loads(jp.RAW.read_text(encoding="utf-8"))
        raw={"global-q1-"+str(r["student_id"]):r["answer"] for r in source if r["theme"]=="global" and r["question"]==1}
        self.assertTrue(all(r["response"]==raw[r["essay_id"]] for r in train+test))
        self.assertTrue(any("▁" in r["response"] for r in train+test))
        self.assertEqual(jp.sha(jp.RAW),jp.RAW_SHA256)

    def test_reject_split_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"split.json";data=jp.manifest_data();data["test_ids"][0]=data["train_ids"][0]
            p.write_text(json.dumps(data),encoding="utf-8")
            with patch.object(jp,"MANIFEST",p), self.assertRaisesRegex(ValueError,"split"):
                jp.prepare_dataset()

    def test_score_bounds_and_english_default(self):
        for i in range(1,6):
            self.assertEqual(inference.parse_rating(f"Rationale: 根拠\nRating: {i}","JP_GLOBAL1"),i)
        for token in ("0","6","5.0","05","五","3/5", "3\nRating: 4"):
            self.assertIsNone(inference.parse_rating("Rating: "+token,"JP_GLOBAL1"))
        self.assertEqual(inference.parse_rating("Rating: 6","ASAP2"),6)

    def test_qwk_and_mae(self):
        from sklearn.metrics import cohen_kappa_score
        rows=[dict(answer=i) for i in (2,3,4,5)]
        responses=["Rating: "+str(i) for i in (3,2,4,5)]
        self.assertAlmostEqual(inference.calculate_qwk_for_batch(responses,rows,"JP_GLOBAL1"),
            cohen_kappa_score([2,3,4,5],[3,2,4,5],labels=range(1,6),weights="quadratic"))
        self.assertEqual(jp.metrics(responses,rows)["mae"],0.5)

    def test_japanese_prompt_contains_no_identifiers(self):
        _,rubric,train,_,_=inference.prepare_dataset("JP_GLOBAL1")
        row=train[0]
        text=agent_prompts.EVALUATION_PROMPT_JP.format(essay_prompt=row["essay_prompt"],response=row["response"],rubric=rubric)
        self.assertIn(jp.QUESTION,text);self.assertIn(row["response"],text)
        self.assertNotIn(row["student_id"],text);self.assertNotIn(row["essay_id"],text)
        self.assertNotIn("logical_consistency",text)

    def test_fingerprints_cover_japanese_inputs(self):
        args=argparse.Namespace(dataset="JP_GLOBAL1",provider="sub2api",model_name="gpt-5.6-luna",model_id="gpt-5p6-luna",run_id="jp-global1-sub2api-20261206-01",trial="fixture",iteration=1)
        with patch.dict("os.environ",{"SUB2API_BASE_URL":"http://127.0.0.1:8080/v1","SUB2API_PROFILE":"codex_oauth","SUB2API_API_KEY":"offline-fixture-only"}):
            config=checkpoint.enrich_config(reliability.run_config(args),4,1)
        self.assertIn("japanese_dataset.py",config["code_sha256"])
        self.assertEqual(config["rubric_sha256"],jp.sha(jp.RUBRIC))
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint.save(tmp,config,0,[],None,None,random.Random(1),"pending_baseline")
            changed=dict(config, data_sha256="changed")
            with self.assertRaisesRegex(ValueError,"data_sha256"):
                checkpoint.load(tmp,changed,random.Random())

class JapaneseScoringTests(unittest.IsolatedAsyncioTestCase):
    async def test_format_retry_and_logging(self):
        _,rubric,train,_,_=inference.prepare_dataset("JP_GLOBAL1")
        with tempfile.TemporaryDirectory() as tmp:
            send=AsyncMock(side_effect=[["Rating: 6"],["Rationale: 日本語の根拠\nRating: 5"]])
            with patch.object(inference,"get_llm_responses_batch_async",send):
                responses,_,_=await inference.evaluate_on_rubric("fixture",{},train[:1],rubric,"","JP_GLOBAL1",log_path=str(Path(tmp)/"scoring.jsonl"))
            row=json.loads((Path(tmp)/"scoring.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["predicted_score"],5)
            self.assertEqual([a["status"] for a in row["attempts"]],["out_of_range","ok"])
            self.assertEqual(send.await_count,2)

class JapaneseRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, interrupt):
        # Real dataset and prompts, small offline algorithm fixture. No HTTP possible.
        _,rubric,train,_,test=inference.prepare_dataset("JP_GLOBAL1")
        train=train[:4]
        truth={r["essay_id"]:r["answer"] for r in train}
        success=[]; calls=[]; stopped=False
        async def scoring(messages, **kwargs):
            return await asyncio.gather(*(request_journal.item_call(single,m,i) for i,m in enumerate(messages)))
        async def single(message):
            return await request_journal.invoke(message,"gpt-5.6-luna",reliability.SCORING_PARAMS,lambda:network(message))
        async def revision(messages,*args):
            return await request_journal.invoke(messages,"gpt-5.6-luna",reliability.REVISION_PARAMS,lambda:network(messages))
        async def network(messages):
            nonlocal stopped
            position=request_journal.current_scope();calls.append(position)
            if interrupt and not stopped and position["stage"]=="candidate_scoring":
                stopped=True;raise llm_provider.ProviderError("Sub2API HTTP 429")
            if position["stage"]=="revision":
                self.assertIn("1～5",messages[0]["content"])
                self.assertIn(jp.QUESTION,messages[0]["content"])
                text="```\n改訂済み理解力Rubric\n```"
            else:
                score=truth[position["essay_id"]]
                # Ensure errors remain, so original sampling/revision is exercised.
                value=max(1,score-1) if "改訂済み" not in messages[0]["content"] else score
                text=f"Rationale: 根拠\nRating: {value}"
            success.append(request_journal.canonical(position));return text
        args=dict(dataset="JP_GLOBAL1",provider="sub2api",model_name="gpt-5.6-luna",model_id="gpt-5p6-luna",
            run_id="jp-global1-sub2api-20261206-01",trial="fixture",seed_prompt="expert",optimize_method="base",
            with_rationale="True",train_size=4,iteration=2,top_k=1,monte_carlo_runs=1,batch_sizes=[2],sampling="original",api_params=None)
        with tempfile.TemporaryDirectory() as tmp,patch.object(experiment_paths,"ROOT",Path(tmp)), \
             patch.object(inference,"prepare_dataset",return_value=("",rubric,train,[],test)), \
             patch.object(inference,"get_llm_responses_batch_async",side_effect=scoring), \
             patch.object(inference,"get_llm_response_async",side_effect=revision), \
             patch.object(inference,"ASYNC_BATCH_SIZE",4),patch.object(inference,"ASYNC_CONCURRENCY",1), \
             patch.dict("os.environ",{"SUB2API_BASE_URL":"http://127.0.0.1:8080/v1","SUB2API_PROFILE":"codex_oauth","SUB2API_API_KEY":"offline-fixture-only"}), \
             patch("aiohttp.ClientSession",side_effect=AssertionError("Real HTTP forbidden")):
            try:await inference.main(argparse.Namespace(**args,resume=False))
            except llm_provider.ProviderError:
                if not interrupt:raise
                await inference.main(argparse.Namespace(**args,resume=True))
            folder=experiment_paths.output_path(argparse.Namespace(**args),"optimization")
            state=json.loads((folder/"checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(len(success),len(set(success)))
            with closing(sqlite3.connect(folder/"requests.sqlite3")) as db:
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0],"ok")
                self.assertEqual(db.execute("SELECT count(*) FROM requests WHERE state='completed'").fetchone()[0],len(success))
            self.assertEqual(state["next_round"],3)
            self.assertTrue((folder/"round_002/metrics.json").is_file())
            return {k:state[k] for k in ("next_round","top_k","best_rubric","best_qwk","random_state")}

    async def test_japanese_continuous_equals_429_resume(self):
        self.assertEqual(await self.run_case(False),await self.run_case(True))


class JapaneseEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_heldout_evaluation_resume_replays_completed_scores(self):
        train, _, test = jp.prepare_dataset()
        truth = {r["essay_id"]:r["answer"] for r in test}
        successes=[]; stopped=False
        async def network(messages):
            nonlocal stopped
            pos=request_journal.current_scope()
            self.assertEqual(pos["stage"],"evaluation")
            self.assertIn(pos["essay_id"],truth)
            if len(successes)==4 and not stopped:
                stopped=True; raise llm_provider.ProviderError("Sub2API HTTP 429")
            successes.append(pos["essay_id"])
            request_journal.note_transport(dict(http_status=200,response_model="gpt-5.6-luna",response_status="completed"))
            return "Rationale: 根拠\nRating: "+str(truth[pos["essay_id"]])
        async def single(message):
            return await request_journal.invoke(message,"gpt-5.6-luna",params,lambda:network(message))
        async def send(messages,**kwargs):
            nonlocal params
            params=kwargs["config"]
            # Serial fake avoids unrelated in-flight scheduling in this isolation test.
            result=[]
            for i,m in enumerate(messages):result.append(await request_journal.item_call(single,m,i))
            return result
        params={}
        args=argparse.Namespace(dataset="JP_GLOBAL1",provider="sub2api",model_name="gpt-5.6-luna",model_id="gpt-5p6-luna",
            run_id="jp-global1-sub2api-20261206-02",trial="fixture",seed_prompt="expert",optimize_method="no_optimize",
            with_rationale="True",train_size=100,iteration=5,top_k=3,monte_carlo_runs=4,batch_sizes=[4,8,12],sampling="original",
            api_params=None,method="zero_shot",test_size=None,few_shot_num=4,resume=False)
        with tempfile.TemporaryDirectory() as tmp,patch.object(experiment_paths,"ROOT",Path(tmp)), \
             patch.object(inference,"ASYNC_BATCH_SIZE",4),patch.object(evaluate,"ASYNC_BATCH_SIZE",4), \
             patch.object(inference,"get_llm_responses_batch_async",side_effect=send), \
             patch.dict("os.environ",{"SUB2API_BASE_URL":"http://127.0.0.1:8080/v1","SUB2API_PROFILE":"codex_oauth","SUB2API_API_KEY":"offline-fixture-only"}), \
             patch("aiohttp.ClientSession",side_effect=AssertionError("Real HTTP forbidden")):
            with self.assertRaises(llm_provider.ProviderError):await evaluate.main(args)
            args.resume=True
            await evaluate.main(args)
            folder=experiment_paths.output_path(args,"evaluation")
            result=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
            self.assertEqual((result["total_n"],result["valid_n"],result["qwk"],result["mae"]),(228,228,1.0,0.0))
            self.assertEqual(len(successes),228)
            self.assertEqual(len(set(successes)),228)
            with self.assertRaisesRegex(ValueError,"completed"):await evaluate.main(args)

    async def test_loads_completed_optimization_rubric(self):
        args=argparse.Namespace(dataset="JP_GLOBAL1",provider="sub2api",model_name="gpt-5.6-luna",model_id="gpt-5p6-luna",
            run_id="jp-global1-sub2api-20261206-03",optimization_run_id="jp-global1-sub2api-20261206-01",trial="fixture",
            seed_prompt="expert",optimize_method="base",with_rationale="True",train_size=100,iteration=5,top_k=3,
            monte_carlo_runs=4,batch_sizes=[4,8,12],sampling="original",api_params=None,method="zero_shot",test_size=None,few_shot_num=4,resume=False)
        captured=[]
        async def score(model,params,batch,rubric,*a,**kw):
            captured.append(rubric)
            self.assertEqual(len(batch),228)
            return [f'Rationale: 根拠\nRating: {r["answer"]}' for r in batch],1.0,1.0
        with tempfile.TemporaryDirectory() as tmp,patch.object(experiment_paths,"ROOT",Path(tmp)), \
             patch.object(evaluate,"evaluate_on_rubric",side_effect=score), \
             patch.dict("os.environ",{"SUB2API_BASE_URL":"http://127.0.0.1:8080/v1","SUB2API_PROFILE":"codex_oauth","SUB2API_API_KEY":"offline-fixture-only"}), \
             patch("aiohttp.ClientSession",side_effect=AssertionError("Real HTTP forbidden")):
            source=experiment_paths.source_optimization(args);source.mkdir(parents=True)
            cfg=reliability.run_config(args)
            (source/"run_config.json").write_text(json.dumps(cfg),encoding="utf-8")
            (source/"best_rubric.txt").write_text("最終理解力Rubric",encoding="utf-8")
            (source/"checkpoint.json").write_text(json.dumps(dict(next_round=6,best_rubric="最終理解力Rubric")),encoding="utf-8")
            import independent_evaluation
            config, prompt, rubric, heldout = independent_evaluation.plan(args)
            self.assertEqual((rubric,len(heldout)),("最終理解力Rubric",228))


class JapanesePreflightTests(unittest.IsolatedAsyncioTestCase):
    async def test_five_mocked_requests_use_responses_and_journal(self):
        import importlib.util
        from tests.test_sub2api import Response
        spec=importlib.util.spec_from_file_location("jp_preflight",Path(__file__).resolve().parents[1]/"scripts"/"japanese_preflight.py")
        preflight=importlib.util.module_from_spec(spec);spec.loader.exec_module(preflight)
        calls=[]
        class Session:
            async def __aenter__(self):return self
            async def __aexit__(self,*args):return False
            async def close(self):pass
            def post(self,url,**kwargs):
                calls.append((url,kwargs["json"]))
                text="Rationale: 根拠\nRating: 3" if len(calls)<=4 else "```\n改訂した理解力評価基準\n```"
                return Response(data=dict(id="offline-response",model="gpt-5.6-luna",status="completed",output_text=text,
                    usage=dict(input_tokens=10,output_tokens=5,total_tokens=15,input_tokens_details=dict(cached_tokens=2))))
        args=argparse.Namespace(dataset="JP_GLOBAL1",provider="sub2api",model_name="gpt-5.6-luna",model_id="gpt-5p6-luna",
            run_id="jp-global1-sub2api-20261206-09",trial="fixture",seed_prompt="expert",optimize_method="base",
            with_rationale=True,train_size=100,iteration=0,top_k=3,monte_carlo_runs=4,batch_sizes=[4,8,12],sampling="original",api_params=None)
        env=dict(SUB2API_BASE_URL="http://127.0.0.1:8080/v1",SUB2API_PROFILE="codex_oauth",SUB2API_API_KEY="offline-fixture-only",
            SUB2API_HTTP_RETRIES="0",ASYNC_CONCURRENCY="1",ASYNC_BATCH_SIZE="4")
        with tempfile.TemporaryDirectory() as tmp,patch.object(experiment_paths,"ROOT",Path(tmp)), \
             patch.dict("os.environ",env),patch("aiohttp.ClientSession",side_effect=lambda **kw:Session()), \
             patch.object(inference,"ASYNC_CONCURRENCY",1),patch.object(inference,"ASYNC_BATCH_SIZE",4):
            await preflight.main(args)
            folder=experiment_paths.output_path(args,"preflight")
            self.assertEqual(len(calls),5)
            for url,body in calls:
                self.assertTrue(url.endswith("/v1/responses"))
                self.assertFalse({"temperature","seed","max_output_tokens","user"}&body.keys())
                self.assertNotIn("offline-fixture-only",json.dumps(body))
            with closing(sqlite3.connect(folder/"requests.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM requests WHERE state='completed'").fetchone()[0],5)
            logs=[json.loads(s) for s in (folder/"transport.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(logs),5)
            self.assertTrue(all(r["http_status"]==200 and r["usage"]["input_tokens"]==10 for r in logs))
