import argparse
import asyncio
import copy
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import checkpoint
import experiment_paths
import inference
import llm_provider as provider
import request_journal as journal
import recovery_migration
from tests.test_sub2api import ENV, PARAMS, MESSAGES, Response, using


POSITION = dict(run_id="fixture",round=1,stage="parent_scoring",mc=0,
                parent_position=0,essay_id="a",training_position=0,format_attempt=1)


async def invoke(db,send,position=None,messages=None,params=None):
    with journal.scope(**(position or POSITION)):
        return await using("sub2api",lambda:db.invoke(
            MESSAGES if messages is None else messages,"gpt",PARAMS if params is None else params,send))


class JournalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=Path(self.temp.name)/"requests.sqlite3"
        self.env=patch.dict("os.environ",dict(ENV,SUB2API_PROFILE="codex_oauth"))
        self.env.start()
        self.db=journal.Journal(self.path)
        self.config={"schema":"fixture","code_sha256":{"fixture":"v1"}}
        self.db.bind(self.config)

    def tearDown(self):
        self.db.close();self.env.stop();self.temp.cleanup()

    async def test_commit_before_return_and_replay_has_no_network(self):
        send=AsyncMock(return_value="bad score format")
        self.assertEqual(await invoke(self.db,send),"bad score format")
        self.assertEqual(self.db.db.execute("SELECT state,response FROM requests").fetchone(),
                         ("completed","bad score format"))
        other=AsyncMock(side_effect=AssertionError("network on replay"))
        self.assertEqual(await invoke(self.db,other),"bad score format")
        other.assert_not_awaited()
        self.assertEqual(self.db.replayed,1)

    async def test_identical_messages_separate_logical_positions(self):
        send=AsyncMock(return_value="Rating: 4")
        positions=[POSITION,dict(POSITION,mc=1),dict(POSITION,round=2),
                   dict(POSITION,essay_id="b",training_position=1),
                   dict(POSITION,format_attempt=2),
                   dict(POSITION,stage="candidate_scoring",candidate_position=0),
                   dict(POSITION,stage="candidate_scoring",candidate_position=1)]
        for position in positions:
            await invoke(self.db,send,position)
        self.assertEqual(send.await_count,len(positions))

    async def test_message_model_parameter_and_config_mismatch(self):
        await invoke(self.db,AsyncMock(return_value="Rating: 4"))
        for messages,params in (([{"role":"user","content":"changed"}],PARAMS),
                                (MESSAGES,dict(PARAMS,seed=2))):
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                await invoke(self.db,AsyncMock(),messages=messages,params=params)
        with self.assertRaisesRegex(ValueError,"configuration/version"):
            self.db.bind(dict(self.config,code_sha256={"fixture":"v2"}))

    async def test_missing_identity_rejected(self):
        with self.assertRaisesRegex(ValueError,"stage"):
            await invoke(self.db,AsyncMock(),{"run_id":"fixture","round":1})

    async def test_partial_429_preserves_success_and_stops_dispatch(self):
        async def accepted():
            await asyncio.sleep(0.01)
            return "Rating: 4"
        async def rejected():
            await asyncio.sleep(0)
            raise provider.ProviderError("Sub2API HTTP 429")
        results=await asyncio.gather(invoke(self.db,accepted),
            invoke(self.db,rejected,dict(POSITION,essay_id="b")),return_exceptions=True)
        self.assertEqual(results[0],"Rating: 4")
        self.assertIsInstance(results[1],provider.ProviderError)
        states=dict(self.db.db.execute("SELECT position,state FROM requests"))
        self.assertEqual(sorted(states.values()),["completed","rejected"])
        with self.assertRaisesRegex(RuntimeError,"dispatch stopped"):
            await invoke(self.db,AsyncMock(),dict(POSITION,essay_id="c"))

    async def test_timeout_unknown_and_pending_crash_recovery(self):
        with self.assertRaises(asyncio.TimeoutError):
            await invoke(self.db,AsyncMock(side_effect=asyncio.TimeoutError()))
        self.assertEqual(self.db.db.execute("SELECT state FROM requests").fetchone()[0],"unknown")
        self.db.db.execute("UPDATE requests SET state='pending'");self.db.db.commit()
        self.db.close();self.db=journal.Journal(self.path);self.db.bind(self.config)
        self.assertEqual(self.db.db.execute("SELECT state FROM requests").fetchone()[0],"unknown")
        self.assertEqual(await invoke(self.db,AsyncMock(return_value="Rating: 5")),"Rating: 5")

    async def test_sqlite_commit_failure_never_returns_success(self):
        self.db.db.execute("""CREATE TRIGGER fail_commit BEFORE UPDATE OF state ON requests
                            WHEN NEW.state='completed' BEGIN SELECT RAISE(ABORT,'fixture'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            await invoke(self.db,AsyncMock(return_value="Rating: 4"))
        self.assertEqual(self.db.db.execute("SELECT state FROM requests").fetchone()[0],"unknown")

    async def test_response_corruption_rejected(self):
        await invoke(self.db,AsyncMock(return_value="Rating: 4"))
        self.db.db.execute("UPDATE requests SET response='corrupt'");self.db.db.commit()
        with self.assertRaisesRegex(ValueError,"checksum"):
            await invoke(self.db,AsyncMock())

    async def test_database_has_no_write_lock_during_network_wait(self):
        async def send():
            with closing(sqlite3.connect(self.path,timeout=0.1)) as other:
                other.execute("INSERT INTO metadata VALUES('network_lock_probe','ok')")
                other.commit()
            await asyncio.sleep(0)
            return "Rating: 4"
        self.assertEqual(await invoke(self.db,send),"Rating: 4")

    async def test_endpoint_model_and_owner_mismatch_rejected(self):
        await invoke(self.db,AsyncMock(return_value="Rating: 4"))
        with patch.dict("os.environ",{"SUB2API_BASE_URL":"http://changed:8080/v1"}):
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                await invoke(self.db,AsyncMock())
        with journal.scope(**POSITION):
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                await using("sub2api",lambda:self.db.invoke(MESSAGES,"different-model",PARAMS,AsyncMock()))
        self.db.run_id="another-run"
        with self.assertRaisesRegex(ValueError,"another run"):
            await invoke(self.db,AsyncMock())

    async def test_experiment_exit_drains_already_dispatched_success(self):
        args=argparse.Namespace(provider="sub2api",dataset="ASAP2",run_id="fixture")
        path=Path(self.temp.name)/"drain";path.mkdir()
        async def accepted():
            await asyncio.sleep(0.02)
            return "Rating: 4"
        async def rejected():
            await asyncio.sleep(0)
            raise provider.ProviderError("Sub2API HTTP 429")
        with self.assertRaises(provider.ProviderError):
            async with journal.experiment(path,args):
                journal.bind_config(self.config)
                db=journal._ACTIVE.get()
                tasks=[asyncio.create_task(invoke(db,accepted)),
                       asyncio.create_task(invoke(db,rejected,dict(POSITION,essay_id="b")))]
                await asyncio.gather(*tasks)
        with closing(sqlite3.connect(path/"requests.sqlite3")) as db:
            self.assertEqual(sorted(x[0] for x in db.execute("SELECT state FROM requests")),
                             ["completed","rejected"])

    async def test_successful_format_attempt_and_retry_are_independent(self):
        await invoke(self.db,AsyncMock(return_value="not a rating"))
        await invoke(self.db,AsyncMock(return_value="Rating: 4"),dict(POSITION,format_attempt=2))
        self.db.close();self.db=journal.Journal(self.path);self.db.bind(self.config)
        no_network=AsyncMock(side_effect=AssertionError("network"))
        self.assertEqual(await invoke(self.db,no_network),"not a rating")
        self.assertEqual(await invoke(self.db,no_network,dict(POSITION,format_attempt=2)),"Rating: 4")
        no_network.assert_not_awaited()


class EndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self,cutoffs):
        calls=[];successes=[]
        data=[dict(essay_id=str(n),response="SAMPLE-"+str(n),answer=n,essay_prompt="")
              for n in (1,2,5,6)]
        cuts=set(cutoffs)
        class Delayed(Response):
            async def __aenter__(self):
                await asyncio.sleep((3-journal._SCOPE.get().get("training_position",0)%4)*0.001)
                return self
        class Session:
            async def close(self):
                pass
            def post(self,url,**kwargs):
                scope=dict(journal._SCOPE.get())
                calls.append(scope)
                if len(calls) in cuts:
                    return Delayed(status=429)
                if scope["stage"]=="revision":
                    text="\x60\x60\x60\nREVISION-MARKER\n\x60\x60\x60"
                elif scope["round"]==0 and scope["essay_id"]=="1" and scope["format_attempt"]==1:
                    text="Malformed score"
                else:
                    value=int(scope["essay_id"])
                    if value==6 and "REVISION-MARKER" not in kwargs["json"]["input"][0]["content"]:
                        value=5
                    text=f"Rationale: fixture.\nRating: {value}"
                successes.append(journal.canonical(scope))
                return Delayed(data={"status":"completed","output_text":text,
                                     "usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}})
        base=dict(provider="sub2api",model_name="gpt-5.6-sol",model_id="gpt-5p6-sol",
            run_id="venus-sub2api-20261125-01",trial="x",dataset="ASAP2",
            seed_prompt="expert",optimize_method="base",with_rationale="True",
            train_size=4,iteration=2,top_k=1,monte_carlo_runs=2,batch_sizes=[1,2],
            sampling="original",api_params=None,resume=False)
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(experiment_paths,"ROOT",Path(directory)), \
             patch.dict("os.environ",dict(ENV,SUB2API_PROFILE="codex_oauth")), \
             patch.object(inference,"ASYNC_BATCH_SIZE",4),patch.object(inference,"ASYNC_CONCURRENCY",4), \
             patch.object(inference,"prepare_dataset",return_value=("", "Expert",data,[],data)), \
             patch("aiohttp.ClientSession",side_effect=lambda **kwargs:Session()):
            run=experiment_paths.output_path(argparse.Namespace(**base),"optimization")
            for attempt in range(8):
                try:
                    await inference.main(argparse.Namespace(**dict(base,resume=attempt>0)))
                    break
                except (provider.ProviderError,RuntimeError):
                    if not cutoffs:
                        raise
            else:
                self.fail("Resume failed to finish")
            state=json.loads((run/"checkpoint.json").read_text(encoding="utf-8"))
            samples=[json.loads((run/f"round_{n:03d}"/"sampling.jsonl").read_text(encoding="utf-8").splitlines()[i])
                for n in (1,2) if (run/f"round_{n:03d}"/"sampling.jsonl").exists()
                for i in range(len((run/f"round_{n:03d}"/"sampling.jsonl").read_text(encoding="utf-8").splitlines()))]
            # Every successful logical request is sent once, despite repeated round replay.
            self.assertEqual(len(successes),len(set(successes)))
            with closing(sqlite3.connect(run/"requests.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM requests WHERE state='completed'").fetchone()[0],
                                 len(successes))
            return {k:state[k] for k in ("next_round","top_k","best_rubric","best_qwk","random_state","phase_status")},samples
    async def test_continuous_equals_multiple_interruptions_with_reverse_completion(self):
        continuous,samples=await self.run_case([])
        recovered,resampled=await self.run_case([2,10,18])
        self.assertEqual(continuous,recovered)
        self.assertEqual(samples,resampled)


class MigrationTests(unittest.TestCase):
    def test_explicit_migration_preserves_completed_state_and_archives_bytes(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            fixture=Path(directory)
            for name in ("inference.py","agent_prompts.py","rubric_prompts.py","utils.py","reliability.py"):
                shutil.copy2(root/name,fixture/name)
            run=fixture/"experiments/fixture";run.mkdir(parents=True)
            snapshot=run/"recovery_migration_v1"
            (snapshot/"source").mkdir(parents=True)
            (snapshot/"state").mkdir()
            config=checkpoint.enrich_config({"arguments":{"provider":"sub2api","iteration":2,"run_id":"fixture"},
                                             "runtime":{"provider":"sub2api"}},4,4)
            config.pop("request_journal")
            config["code_sha256"].pop("request_journal.py")
            for name in config["code_sha256"]:
                shutil.copy2(root/name,snapshot/"source"/name)
            checkpoint.save(run,config,1,[["rubric",0.5,0.5]],"rubric",0.5,random.Random(1),"scored")
            (run/"run_config.json").write_text(json.dumps(config),encoding="utf-8")
            (run/"best_rubric.txt").write_text("rubric",encoding="utf-8")
            for name in ("checkpoint.json","run_config.json","best_rubric.txt"):
                shutil.copy2(run/name,snapshot/"state"/name)
            (run/"round_000").mkdir();(run/"round_000"/"evidence.txt").write_bytes(b"baseline")
            (run/"round_001").mkdir();(run/"round_001"/"evidence.txt").write_bytes(b"partial")
            evidence=[dict(path=p.relative_to(run).as_posix(),bytes=p.stat().st_size,
                           sha256=recovery_migration.sha(p)) for p in run.rglob("*")
                           if p.is_file() and snapshot not in p.parents]
            (snapshot/"evidence_manifest.json").write_text(json.dumps(evidence))
            old=json.loads((run/"checkpoint.json").read_text(encoding="utf-8"))
            result=recovery_migration.migrate(run,fixture)
            new=json.loads((run/"checkpoint.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"],"completed")
            for key in ("next_round","top_k","best_rubric","best_qwk","random_state","phase_status"):
                self.assertEqual(old[key],new[key])
            self.assertEqual(new["schema"],2)
            self.assertEqual((run/"round_000/evidence.txt").read_bytes(),b"baseline")
            self.assertEqual((run/"incomplete/round_001-legacy-before-request-journal/evidence.txt").read_bytes(),b"partial")
            with self.assertRaises(FileExistsError):
                recovery_migration.migrate(run,fixture)

    def test_empty_writer_lock_digest_while_locked(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/".writer.lock").touch()
            with checkpoint.exclusive_writer(folder):
                self.assertEqual(recovery_migration.sha(folder/".writer.lock"),
                                 hashlib.sha256(b"").hexdigest())

    def test_algorithm_guard_rejects_real_calculation_change(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            altered=Path(directory)
            for name in ("inference.py","agent_prompts.py","rubric_prompts.py","utils.py","reliability.py"):
                shutil.copy2(root/name,altered/name)
            path=altered/"inference.py"
            path.write_text(path.read_text(encoding="utf-8").replace(
                "best_candidate_qwk > best_train_qwk","best_candidate_qwk >= best_train_qwk"),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"computation"):
                recovery_migration.verify_algorithm(root,altered)
