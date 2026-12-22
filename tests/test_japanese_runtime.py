import argparse
import ast
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import checkpoint
import inference
import japanese_dataset as jp
import llm_provider
import request_journal as journal

ROOT=Path(__file__).resolve().parents[1]

def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"scripts"/(name+".py"))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result

class RubricFenceTests(unittest.TestCase):
    def test_known_languages_and_plain_fence(self):
        for tag in ("", "markdown", "text", "plaintext", "md", "TEXT"):
            for newline in ("\n","\r\n"):
                with self.subTest(tag=tag,newline=newline):
                    self.assertEqual(inference.parse_new_rubric("```"+tag+newline+"Rubric body\n```"),"Rubric body")

    def test_multiple_blocks_and_body_are_preserved(self):
        self.assertEqual(inference.parse_new_rubric("```text\none\n```\n```markdown\ntext\nLast rubric\n```"),"text\nLast rubric")
        self.assertEqual(inference.parse_new_rubric("```\ntext\nBody\n```"),"text\nBody")
        self.assertIsNone(inference.parse_new_rubric("No fenced rubric"))
        self.assertIsNone(inference.parse_new_rubric("```text\nshort"))
        self.assertEqual(inference.parse_new_rubric("```text\n"+"x"*100),"x"*100)

    def test_preflight_text_fence_and_optional_saved_response(self):
        self.assertEqual(inference.parse_new_rubric("```text\n日本語作文評価基準\n理解力のみ\n```"),"日本語作文評価基準\n理解力のみ")
        directory=ROOT/"experiments/gpt-5p6-luna/preflight/jp-global1-preflight-sub2api-20261206-01"
        if not (directory/"revision_raw.txt").is_file():
            return  # Public/source-only checkouts have no private experiment artifacts.
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()}
        raw=(directory/"revision_raw.txt").read_text(encoding="utf-8")
        old=(directory/"revised_rubric.txt").read_text(encoding="utf-8")
        revised=inference.parse_new_rubric(raw)
        self.assertEqual(revised,old.removeprefix("text\n"))
        self.assertTrue(revised.startswith("日本語作文評価基準"))
        self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()})

class LaunchGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_guard_uses_fixed_configuration_and_records_finish(self):
        guard=module("japanese_launch_guard");captured=[]
        async def optimize(args):captured.append(vars(args).copy())
        with tempfile.TemporaryDirectory() as tmp,patch.object(guard,"CONTROL",Path(tmp)), \
             patch.object(guard,"RESULT",Path(tmp)/"new-run"), \
             patch.object(guard,"connection_checks"),patch.object(guard.inference,"main",side_effect=optimize), \
             patch.object(sys,"argv",["japanese_launch_guard.py"]), \
             patch("subprocess.check_output",return_value="japanese\n"):
            self.assertEqual(await asyncio.to_thread(guard.main),0)
            args=captured[0]
            self.assertEqual((args["dataset"],args["train_size"],args["iteration"],args["top_k"],args["monte_carlo_runs"],args["batch_sizes"]),("JP_GLOBAL1",100,5,3,4,[4,8,12]))
            self.assertEqual(args["sampling"],"original")
            self.assertEqual(args["run_id"],"jp-global1-sub2api-20261206-01")
            self.assertEqual(json.loads((Path(tmp)/"latest_process.json").read_text())["status"],"completed")

    async def test_second_worker_is_rejected_by_exclusive_lock(self):
        guard=module("japanese_launch_guard")
        with tempfile.TemporaryDirectory() as tmp,patch.object(guard,"CONTROL",Path(tmp)),patch.object(guard,"run") as run:
            with checkpoint.exclusive_writer(tmp):
                with self.assertRaises(OSError):guard.main()
            run.assert_not_called()

    async def test_guard_fingerprint_is_enforced_by_checkpoint(self):
        guard=module("japanese_launch_guard")
        with tempfile.TemporaryDirectory() as tmp,guard.safety(tmp,"first",3,with_http_trace=False):
            config=checkpoint.enrich_config(dict(arguments=dict(dataset="JP_GLOBAL1",iteration=5),runtime={}),4,1)
            self.assertEqual(config["launch_safety"]["expected_response_model"],"gpt-5.6-luna")
            checkpoint.save(tmp,config,0,[],None,None,random.Random(1),"pending_baseline")
            changed=dict(config,launch_safety=dict(config["launch_safety"],sha256="wrong"))
            with self.assertRaisesRegex(ValueError,"launch_safety"):
                checkpoint.load(tmp,changed,random.Random())

    async def test_startup_failure_is_visible_without_key_or_network(self):
        guard=module("japanese_launch_guard")
        with tempfile.TemporaryDirectory() as tmp,patch.object(guard,"CONTROL",Path(tmp)), \
             patch.object(guard,"run",side_effect=guard.SafetyStop("fixture_failure")):
            with self.assertRaises(guard.SafetyStop):guard.main()
            state=json.loads((Path(tmp)/"latest_process.json").read_text())
            self.assertEqual((state["status"],state["reason"]),("stopped","fixture_failure"))
            self.assertIn("ended_UTC",state)

    async def test_wrong_model_stops_after_raw_commit(self):
        guard=module("japanese_launch_guard")
        with tempfile.TemporaryDirectory() as tmp,patch.dict("os.environ",{"SUB2API_BASE_URL":"http://127.0.0.1:8080/v1","SUB2API_PROFILE":"codex_oauth"}):
            db=journal.Journal(Path(tmp)/"requests.sqlite3")
            db.bind(dict(arguments=dict(run_id="fixture")))
            position=dict(run_id="fixture",round=0,stage="baseline",essay_id="first",training_position=0,format_attempt=1)
            async def network():
                journal.note_transport(dict(http_status=200,response_model="wrong-model",response_status="completed"))
                return "Rating: 3"
            with guard.safety(tmp,"first",3,with_http_trace=False),journal.scope(**position):
                token=journal._ACTIVE.set(db)
                try:
                    with self.assertRaisesRegex(guard.SafetyStop,"model"):
                        await db.invoke([dict(role="user",content="fixture")],guard.MODEL,{},network)
                finally:journal._ACTIVE.reset(token)
            self.assertEqual(db.db.execute("SELECT state FROM requests").fetchone()[0],"completed")
            self.assertTrue((Path(tmp)/"safety_stop.json").exists());db.close()

    async def test_score_six_is_rejected_without_losing_raw_response(self):
        guard=module("japanese_launch_guard")
        with tempfile.TemporaryDirectory() as tmp,patch.dict("os.environ",{"SUB2API_BASE_URL":"http://127.0.0.1:8080/v1","SUB2API_PROFILE":"codex_oauth"}):
            db=journal.Journal(Path(tmp)/"requests.sqlite3");db.bind(dict(arguments=dict(run_id="fixture")))
            async def send():
                journal.note_transport(dict(http_status=200,response_model=guard.MODEL,response_status="completed"))
                return "Rating: 6"
            with guard.safety(tmp,"first",3,with_http_trace=False),journal.scope(run_id="fixture",round=0,stage="baseline",essay_id="first",training_position=0,format_attempt=1):
                token=journal._ACTIVE.set(db)
                try:
                    with self.assertRaisesRegex(guard.SafetyStop,"parse"):
                        await db.invoke([],guard.MODEL,{},send)
                finally:journal._ACTIVE.reset(token)
            self.assertEqual(db.db.execute("SELECT response FROM requests").fetchone()[0],"Rating: 6")
            db.close()

    async def test_scoring_range_and_successful_replay(self):
        guard=module("japanese_launch_guard")
        with tempfile.TemporaryDirectory() as tmp,patch.dict("os.environ",{"SUB2API_BASE_URL":"http://127.0.0.1:8080/v1","SUB2API_PROFILE":"codex_oauth"}):
            db=journal.Journal(Path(tmp)/"requests.sqlite3");db.bind(dict(arguments=dict(run_id="fixture")))
            async def network():
                journal.note_transport(dict(http_status=200,response_model=guard.MODEL,response_status="completed"))
                return "Rationale: 根拠\nRating: 5"
            send=AsyncMock(side_effect=network)
            with guard.safety(tmp,"first",3,with_http_trace=False),journal.scope(run_id="fixture",round=0,stage="baseline",essay_id="first",training_position=0,format_attempt=1):
                token=journal._ACTIVE.set(db)
                try:
                    first=await db.invoke([],guard.MODEL,{},send)
                    self.assertEqual(await db.invoke([],guard.MODEL,{},send),first)
                finally:journal._ACTIVE.reset(token)
            self.assertEqual(send.await_count,1)
            self.assertEqual(json.loads((Path(tmp)/"first_request.json").read_text())["predicted_score"],5)
            db.close()

    async def test_no_network_lock_and_429_remains_terminal(self):
        guard=module("japanese_launch_guard")
        with tempfile.TemporaryDirectory() as tmp,patch.object(guard,"CONTROL",Path(tmp)), \
             patch.object(guard,"RESULT",Path(tmp)/"new-run"),patch.object(guard,"connection_checks"), \
             patch.object(guard.inference,"main",side_effect=llm_provider.ProviderError("Sub2API HTTP 429")), \
             patch.object(sys,"argv",["japanese_launch_guard.py"]),patch("subprocess.check_output",return_value="japanese\n"):
            self.assertEqual(await asyncio.to_thread(guard.main),1)
            state=json.loads((Path(tmp)/"latest_process.json").read_text())
            self.assertEqual((state["status"],state["reason"]),("stopped","Sub2API HTTP 429"))

class MonitorTests(unittest.TestCase):
    def test_readonly_progress_metrics_and_tokens(self):
        monitor=module("monitor_japanese")
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/"run";run.mkdir();control=Path(tmp)/"control";control.mkdir()
            db=journal.Journal(run/"requests.sqlite3")
            for n,stage in enumerate(("baseline","revision")):
                pos=json.dumps(dict(stage=stage,format_attempt=1,round=1))
                db.db.execute("INSERT INTO requests VALUES(?,?,?,?,?,?,?,?)",(str(n),pos,"fp","identity","completed","response","hash","{}"))
            db.db.commit();db.close()
            (run/"transport.jsonl").write_text(json.dumps(dict(http_status=200,outcome="success",elapsed_s=4,parameter_adaptation=dict(original_parameters=dict(max_tokens=512)),usage=dict(input_tokens=100,output_tokens=10,input_tokens_details=dict(cached_tokens=80)))))
            # Ignore partially written JSONL until its newline is committed.
            transport=monitor.Transport()
            with patch.object(monitor,"RUN",run),patch.object(monitor,"CONTROL",control):
                transport.update();self.assertEqual(transport.count,0)
                with (run/"transport.jsonl").open("a") as f:f.write("\n")
                phase=run/"round_001";phase.mkdir()
                (phase/"metrics.json").write_text(json.dumps(dict(round=1,current_best_qwk=.4,current_best_mae=.7,valid_n=100)))
                before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob("*") if p.is_file()}
                row=monitor.snapshot(transport)
                self.assertEqual(row["tokens"]["cached_tokens"],80)
                self.assertEqual(row["progress"]["nominal_completed"],2)
                self.assertAlmostEqual(row["progress"]["percent"],2/22356*100)
                self.assertEqual(row["latest_metric"]["mae"],.7)
                self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob("*") if p.is_file()})
                (control/"latest_process.json").write_text(json.dumps(dict(status="completed")))
                final=monitor.snapshot(transport)
                self.assertEqual(final["progress"]["percent"],100)
                self.assertEqual(final["progress"]["remaining_seconds"],0)

    def test_launch_scripts_have_no_credentials_or_old_endpoint(self):
        for name in ("japanese_launch_guard.py","monitor_japanese.py","launch_japanese.ps1","monitor_japanese.ps1"):
            text=(ROOT/"scripts"/name).read_text(encoding="utf-8-sig")
            self.assertNotIn("192.168.",text)
            self.assertNotIn("asap2-venus-sub2api-20261129",text)
        tree=ast.parse((ROOT/"scripts/monitor_japanese.py").read_text(encoding="utf-8"))
        imports=[n.name for node in ast.walk(tree) if isinstance(node,ast.Import) for n in node.names]
        self.assertFalse(set(imports)&{"requests","aiohttp","llm_router","llm_provider","inference"})
