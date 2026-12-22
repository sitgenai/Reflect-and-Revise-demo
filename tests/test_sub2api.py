import argparse
import asyncio
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import requests
import checkpoint
import llm_provider as provider
import llm_router
import reliability
import inference
import evaluate
import experiment_paths

ENV={"SUB2API_BASE_URL":"http://192.168.0.3:8080/v1","SUB2API_API_KEY":"unit-test-private-value","SUB2API_HTTP_RETRIES":"0","SUB2API_PROFILE":"standard"}
MESSAGES=[{"role":"user","content":"Rationale and Rating, unchanged."}]
PARAMS={"temperature":0,"max_tokens":512,"seed":1}
SUCCESS={"id":"resp_test","model":"gpt-5.6-sol","status":"completed",
         "output":[{"type":"reasoning","summary":[]},
                   {"type":"message","role":"assistant","content":[
                       {"type":"output_text","text":"Rationale: Evidence.\n"},
                       {"type":"output_text","text":"Rating: 4"}]}],
         "usage":{"input_tokens":20,"output_tokens":10,"total_tokens":30}}


class Response:
    def __init__(self,status=200,data=None,error=None):
        self.status=status
        self.data=SUCCESS if data is None else data
        self.error=error

    async def __aenter__(self):
        if self.error:
            raise self.error
        return self

    async def __aexit__(self,*args):
        return False

    async def json(self):
        if isinstance(self.data,Exception):
            raise self.data
        return self.data


def session_with(*responses):
    session=MagicMock()
    session.post=MagicMock(side_effect=responses)
    return session


async def using(provider_name,call):
    @provider.provider_entry
    async def execute(args):
        return await call()
    return await execute(argparse.Namespace(provider=provider_name))


class CredentialTests(unittest.TestCase):
    def test_empty_and_whitespace_keys(self):
        for value in ("", "   "):
            with self.subTest(value_kind="empty"), patch("llm_provider.os.environ", {"SUB2API_API_KEY": value}):
                with self.assertRaisesRegex(ValueError, "missing"):
                    provider.headers()

    def test_all_ascii_control_characters_are_rejected(self):
        controls = [chr(number) for number in range(32)] + [chr(127)]
        for control in controls:
            for value in (control + "private-test-key", "private" + control + "-test-key", "private-test-key" + control):
                with self.subTest(codepoint=ord(control)), patch("llm_provider.os.environ", {"SUB2API_API_KEY": value}):
                    with self.assertRaisesRegex(ValueError, "control character") as error:
                        provider.headers()
                    self.assertNotIn("private", str(error.exception))

    def test_printable_key_retains_existing_space_trimming(self):
        with patch("llm_provider.os.environ", {"SUB2API_API_KEY": "  private-test-key  "}):
            self.assertEqual(provider.headers()["Authorization"], "Bearer private-test-key")


class ParserTests(unittest.TestCase):
    def test_responses_text_variants(self):
        self.assertEqual(provider.response_text(SUCCESS),"Rationale: Evidence.\nRating: 4")
        self.assertEqual(provider.response_text({"output_text":"Rating: 3"}),"Rating: 3")
        self.assertEqual(provider.response_text({"output":[]}),"")
        self.assertEqual(provider.response_text({"output":[{"type":"function_call","arguments":"Rating: 6"}]}),"")

    def test_api_errors_incomplete_refusal_and_malformed(self):
        for data in ([],{"error":{"message":"secret"}},{"status":"incomplete","output_text":"Rating: 4"},
                     {"output":"bad"},{"output":[{"type":"message","content":[{"type":"refusal","refusal":"denied"}]}]}):
            with self.assertRaises(provider.ProviderError):
                provider.response_text(data)

    @patch.dict("os.environ", {"SUB2API_PROFILE":"standard"})
    def test_parameters_preserved_and_input_roles(self):
        body=provider.payload(MESSAGES,"gpt-5.6-sol",PARAMS)
        self.assertEqual(body["input"],MESSAGES)
        self.assertEqual(body["temperature"],0)
        self.assertEqual(body["seed"],1)
        self.assertEqual(body["max_output_tokens"],512)
        self.assertNotIn("max_tokens",body)
        self.assertFalse(body["stream"])
        with self.assertRaises(ValueError):
            provider.payload([{"role":"user","content":{"x":1}}],"gpt",{})

    def test_credential_safe_endpoint_validation(self):
        for base in ("http://secret@host/v1","http://host/v1?key=x","file:///v1","http://host/v1/responses"):
            with patch.dict("os.environ",dict(ENV,SUB2API_BASE_URL=base)):
                with self.assertRaises(ValueError):
                    provider.endpoint()


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_control_character_fails_before_any_request(self):
        for control in (chr(0), chr(9), chr(10), chr(13), chr(31), chr(127)):
            with self.subTest(codepoint=ord(control)), \
                 patch("llm_provider.os.environ", dict(ENV, SUB2API_API_KEY="private" + control + "-test-key")), \
                 patch("llm_provider.aiohttp.ClientSession") as client:
                with self.assertRaisesRegex(ValueError, "control character"):
                    await using("sub2api", lambda: provider.get_response_async(MESSAGES, "gpt", PARAMS))
                client.assert_not_called()


    async def test_success_trace_and_context_restore(self):
        with patch.dict("os.environ",ENV),tempfile.TemporaryDirectory() as directory:
            session=session_with(Response())
            async def call():
                provider.set_log_directory(directory)
                return await llm_router.get_llm_response_async(MESSAGES,"gpt-5.6-sol",PARAMS,session=session)
            text=await using("sub2api",call)
            self.assertEqual(text,"Rationale: Evidence.\nRating: 4")
            record=json.loads((Path(directory)/"transport.jsonl").read_text())
            self.assertEqual(record["usage"]["total_tokens"],30)
            self.assertEqual(record["http_attempt"],1)
            self.assertEqual(record["endpoint"],ENV["SUB2API_BASE_URL"]+"/responses")
            self.assertNotIn(ENV["SUB2API_API_KEY"],json.dumps(record))
            self.assertEqual(session.post.call_args.kwargs["json"]["input"],MESSAGES)
            self.assertEqual(provider.current_provider(),"ollama")

    async def test_http_error_not_retried_by_scoring_layer(self):
        with patch.dict("os.environ",ENV):
            session=session_with(Response(status=401,data={"error":ENV["SUB2API_API_KEY"]}))
            async def call():
                async def send(messages):
                    return await llm_router.get_llm_responses_batch_async(messages,"gpt-5.6-sol",PARAMS,session=session)
                with tempfile.TemporaryDirectory() as directory:
                    return await reliability.score_batch(send,[MESSAGES],[{"essay_id":"a","answer":4}],
                        "rubric",lambda text:"reason",Path(directory)/"score.jsonl")
            with self.assertRaisesRegex(provider.ProviderError,"HTTP 401") as error:
                await using("sub2api",call)
            self.assertNotIn(ENV["SUB2API_API_KEY"],str(error.exception))
            self.assertEqual(session.post.call_count,1)

    async def test_explicit_http_retry_has_distinct_attempt_records(self):
        with patch.dict("os.environ",dict(ENV,SUB2API_HTTP_RETRIES="1")),tempfile.TemporaryDirectory() as directory:
            session=session_with(Response(status=503),Response())
            async def call():
                provider.set_log_directory(directory)
                return await provider.get_response_async(MESSAGES,"gpt",PARAMS,session=session)
            with patch("llm_provider.asyncio.sleep",new_callable=AsyncMock):
                await using("sub2api",call)
            rows=[json.loads(line) for line in (Path(directory)/"transport.jsonl").read_text().splitlines()]
            self.assertEqual([row["http_attempt"] for row in rows],[1,2])
            self.assertEqual(rows[0]["logical_request_id"],rows[1]["logical_request_id"])

    async def test_timeout_is_terminal_by_default(self):
        with patch.dict("os.environ",ENV):
            session=session_with(Response(error=asyncio.TimeoutError()))
            with self.assertRaisesRegex(provider.ProviderError,"completion is unknown"):
                await using("sub2api",lambda:provider.get_response_async(MESSAGES,"gpt",PARAMS,session=session))
            self.assertEqual(session.post.call_count,1)

    async def test_response_body_timeout_is_transport_failure(self):
        with patch.dict("os.environ",ENV):
            session=session_with(Response(data=asyncio.TimeoutError()))
            with self.assertRaisesRegex(provider.ProviderError,"completion is unknown"):
                await using("sub2api",lambda:provider.get_response_async(MESSAGES,"gpt",PARAMS,session=session))
            self.assertEqual(session.post.call_count,1)

    async def test_invalid_json_is_terminal(self):
        with patch.dict("os.environ",ENV):
            session=session_with(Response(data=ValueError("private upstream text")))
            with self.assertRaisesRegex(provider.ProviderError,"invalid JSON"):
                await using("sub2api",lambda:provider.get_response_async(MESSAGES,"gpt",PARAMS,session=session))
            self.assertEqual(session.post.call_count,1)

    async def test_empty_output_uses_existing_three_format_attempts(self):
        with patch.dict("os.environ",ENV),tempfile.TemporaryDirectory() as directory:
            session=session_with(*[Response(data={"output":[]}) for _ in range(3)])
            async def call():
                async def send(messages):
                    return await llm_router.get_llm_responses_batch_async(messages,"gpt",PARAMS,session=session)
                return await reliability.score_batch(send,[MESSAGES],[{"essay_id":"a","answer":4}],
                    "rubric",lambda text:None,Path(directory)/"scoring.jsonl")
            self.assertEqual(await using("sub2api",call),[None])
            row=json.loads((Path(directory)/"scoring.jsonl").read_text())
            self.assertEqual(len(row["attempts"]),3)
            self.assertEqual(session.post.call_count,3)

    async def test_sync_sub2api_and_ollama_dispatch(self):
        with patch.dict("os.environ",ENV):
            response=MagicMock()
            response.__enter__.return_value=response
            response.status_code=200
            response.json.return_value=SUCCESS
            with patch("llm_provider.requests.post",return_value=response) as post:
                async def call():
                    return llm_router.get_llm_response(MESSAGES,"gpt",PARAMS)
                self.assertIn("Rating: 4",await using("sub2api",call))
                self.assertEqual(post.call_args.args[0],ENV["SUB2API_BASE_URL"]+"/responses")
            response.status_code=200
            response.json.return_value={"choices":[{"message":{"content":"ollama text"}}]}
            with patch("llm_router.requests.post",return_value=response) as post:
                self.assertEqual(llm_router.get_llm_response(MESSAGES,"qwen2.5:7b",PARAMS),"ollama text")
                self.assertEqual(json.loads(post.call_args.kwargs["data"])["messages"],MESSAGES)

    async def test_ollama_async_contract(self):
        session=session_with(Response(data={"choices":[{"message":{"content":"local"}}]}))
        self.assertEqual(await llm_router.get_llm_response_async(MESSAGES,"qwen2.5:7b",PARAMS,session=session),"local")
        self.assertEqual(session.post.call_args.args[0],"http://localhost:11434/v1/chat/completions")
        self.assertEqual(session.post.call_args.kwargs["json"],dict(model="qwen2.5:7b",messages=MESSAGES,**PARAMS))

    async def test_fingerprint_and_sqlite_provider_isolation(self):
        # Import the existing Journal without invoking its CLI or model requests.
        folder=Path(__file__).resolve().parents[1]/"experiments/cross_model_evaluation"
        sys.path.insert(0,str(folder))
        try:
            from independent import Journal
        finally:
            sys.path.pop(0)
        with patch.dict("os.environ",ENV),tempfile.TemporaryDirectory() as directory:
            async def fingerprint():
                return provider.request_fingerprint(MESSAGES,"same-model",PARAMS)
            remote=await using("sub2api",fingerprint)
            local=await using("ollama",fingerprint)
            with patch.dict("os.environ",{"SUB2API_BASE_URL":"http://other:8080/v1"}):
                other=await using("sub2api",fingerprint)
            journal=Journal(Path(directory)/"requests.sqlite3")
            try:
                journal.success(0,1,remote,"scoring","Rating: 4",True,0)
                self.assertEqual(journal.prior(0,1,remote),"Rating: 4")
                for value in (local,other):
                    with self.assertRaisesRegex(RuntimeError,"mismatch"):
                        journal.prior(0,1,value)
            finally:
                journal.db.close()

    async def test_remote_config_checkpoint_identity_without_secret(self):
        with patch.dict("os.environ",ENV),tempfile.TemporaryDirectory() as directory:
            args=argparse.Namespace(provider="sub2api",model_name="gpt-5.6-sol",model_id="gpt-5p6-sol",
                run_id="venus-sub2api-20261120-01",trial="unused",iteration=1)
            config=reliability.run_config(args)
            self.assertNotIn(ENV["SUB2API_API_KEY"],json.dumps(config))
            checkpoint.save(directory,config,1,[],"rubric",0.5,random.Random(1),"scored")
            self.assertEqual(checkpoint.load(directory,config,random.Random(1))["best_qwk"],0.5)
            with patch.dict("os.environ",{"SUB2API_BASE_URL":"http://other:8080/v1"}):
                with self.assertRaisesRegex(ValueError,"runtime"):
                    checkpoint.load(directory,reliability.run_config(args),random.Random(1))


class EntryPointTests(unittest.IsolatedAsyncioTestCase):
    async def test_sub2api_optimization_resume_and_evaluation(self):
        data=[{"essay_id":str(i),"response":f"SMOKE-ESSAY-{i}","essay_prompt":"","answer":i} for i in (1,6)]
        calls=[]
        class Session:
            async def close(self):
                pass
            def post(self,url,**kwargs):
                body=kwargs["json"]
                calls.append(body)
                if body["max_output_tokens"]==2048:
                    text="\x60\x60\x60\nCUSTOM-REVISION-OK\n\x60\x60\x60"
                else:
                    message=body["input"][0]["content"]
                    score=6 if "SMOKE-ESSAY-6" in message else 1
                    if score==6 and "CUSTOM-REVISION-OK" not in message:
                        score=5
                    text=f"Rationale: Evidence.\nRating: {score}"
                return Response(data={"status":"completed","id":"resp_mock","model":"gpt-5.6-sol",
                    "output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":text}]}],
                    "usage":{"input_tokens":10,"output_tokens":10,"total_tokens":20}})
        base=dict(dataset="ASAP2",model_name="gpt-5.6-sol",model_id="gpt-5p6-sol",provider="sub2api",
            run_id="venus-sub2api-20261120-01",trial="test",seed_prompt="expert",optimize_method="base",
            with_rationale="True",train_size=2,iteration=1,top_k=1,monte_carlo_runs=1,
            batch_sizes=[2],sampling="original",api_params=None,resume=False)
        with patch.dict("os.environ",ENV),tempfile.TemporaryDirectory() as directory, \
             patch.object(experiment_paths,"ROOT",Path(directory)), \
             patch.object(inference,"prepare_dataset",return_value=("", "Test Rubric",data,[],data)), \
             patch.object(evaluate,"prepare_dataset",return_value=("", "Test Rubric",data,[],data)), \
             patch("aiohttp.ClientSession",side_effect=lambda **kwargs:Session()):
            await inference.main(argparse.Namespace(**base))
            root=experiment_paths.run_path("gpt-5p6-sol","optimization",base["run_id"])
            state=json.loads((root/"checkpoint.json").read_text())
            self.assertEqual(state["next_round"],2)
            self.assertEqual(state["best_rubric"],"CUSTOM-REVISION-OK")
            self.assertEqual(state["config"]["runtime"]["provider"],"sub2api")
            self.assertIn("llm_provider.py",state["config"]["code_sha256"])
            self.assertEqual(len(calls),9)
            self.assertNotIn(ENV["SUB2API_API_KEY"],(root/"checkpoint.json").read_text())
            self.assertNotIn(ENV["SUB2API_API_KEY"],(root/"transport.jsonl").read_text())
            await inference.main(argparse.Namespace(**dict(base,resume=True)))
            self.assertEqual(len(calls),9)
            eval_args=dict(base,run_id="venus-sub2api-20261120-02",
                optimization_run_id=base["run_id"],method="zero_shot",test_size=None)
            heldout=[dict(essay_id=f"heldout-{i}",essay_prompt="",response=f"SMOKE-ESSAY-{1 if i%2==0 else 6}",answer=1 if i%2==0 else 6) for i in range(302)]
            training=[dict(essay_id=f"train-{i}",essay_prompt="",response=f"Train {i}",answer=1 if i%2==0 else 6) for i in range(100)]
            with patch.object(inference,"prepare_dataset",return_value=("","Test Rubric",training,[],heldout)):
                await evaluate.main(argparse.Namespace(**eval_args))
            evaluation=experiment_paths.run_path("gpt-5p6-sol","evaluation",eval_args["run_id"])
            self.assertEqual((evaluation/"rubric.txt").read_text(),"CUSTOM-REVISION-OK")
            self.assertEqual(float((evaluation/"qwk.txt").read_text()),1)
            self.assertEqual(len(calls),311)

    async def test_changed_model_and_parameters_have_different_identities(self):
        with patch.dict("os.environ",ENV):
            async def keys():
                return {provider.request_fingerprint(MESSAGES,model,params)
                        for model in ("model-a","model-b")
                        for params in (PARAMS,dict(PARAMS,temperature=0.2))}
            self.assertEqual(len(await using("sub2api",keys)),4)

    async def test_credentials_in_response_are_never_returned(self):
        with patch.dict("os.environ",ENV):
            with self.assertRaisesRegex(provider.ProviderError,"discarded"):
                provider.response_text({"output_text":ENV["SUB2API_API_KEY"]})

    async def test_sync_timeout_is_safe_and_not_retried_by_default(self):
        with patch.dict("os.environ",ENV),patch("llm_provider.requests.post",side_effect=requests.Timeout(ENV["SUB2API_API_KEY"])) as post:
            async def request():
                return llm_router.get_llm_response(MESSAGES,"gpt",PARAMS)
            with self.assertRaises(provider.ProviderError) as error:
                await using("sub2api",request)
            self.assertNotIn(ENV["SUB2API_API_KEY"],str(error.exception))
            self.assertEqual(post.call_count,1)

class CodexProfileTests(unittest.IsolatedAsyncioTestCase):
    async def test_codex_transport_audit_usage_and_no_credential(self):
        env = dict(ENV, SUB2API_PROFILE="codex_oauth")
        params = dict(PARAMS, user=ENV["SUB2API_API_KEY"])
        with patch.dict("os.environ", env), tempfile.TemporaryDirectory() as directory:
            session = session_with(Response())
            async def call():
                provider.set_log_directory(directory)
                return await llm_router.get_llm_response_async(
                    MESSAGES, "gpt-5.6-sol", params, session=session)
            self.assertIn("Rating: 4", await using("sub2api", call))
            body = session.post.call_args.kwargs["json"]
            self.assertEqual(set(body), {"model", "input", "stream"})
            text = (Path(directory)/"transport.jsonl").read_text()
            self.assertNotIn(ENV["SUB2API_API_KEY"], text)
            row = json.loads(text)
            audit = row["parameter_adaptation"]
            self.assertEqual(audit["original_parameters"]["seed"], 1)
            self.assertEqual(audit["sent_parameters"], {})
            self.assertEqual(set(audit["removed_parameters"]),
                             {"seed", "temperature", "max_output_tokens", "user"})
            self.assertEqual(row["usage"]["total_tokens"], 30)
            self.assertEqual(row["response_status"], "completed")
            self.assertEqual(params["seed"], 1)

    async def test_profiles_and_original_params_have_distinct_fingerprints(self):
        with patch.dict("os.environ", dict(ENV, SUB2API_PROFILE="standard")):
            async def key():
                return provider.request_fingerprint(MESSAGES, "gpt", PARAMS)
            standard = await using("sub2api", key)
            with patch.dict("os.environ", {"SUB2API_PROFILE":"codex_oauth"}):
                codex = await using("sub2api", key)
                async def changed():
                    return provider.request_fingerprint(MESSAGES, "gpt", dict(PARAMS, seed=2))
                self.assertNotEqual(codex, await using("sub2api", changed))
            self.assertNotEqual(standard, codex)

    async def test_profile_change_rejected_by_checkpoint(self):
        args = argparse.Namespace(provider="sub2api", model_name="gpt",
            model_id="gpt", run_id="venus-sub2api-20261125-01", trial="x", iteration=1)
        with patch.dict("os.environ", dict(ENV, SUB2API_PROFILE="codex_oauth")), tempfile.TemporaryDirectory() as directory:
            config = checkpoint.enrich_config(reliability.run_config(args), 4, 1)
            checkpoint.save(directory, config, 1, [], "rubric", 0.5, random.Random(1), "scored")
            self.assertEqual(checkpoint.load(directory, config, random.Random(1))["next_round"], 1)
            with patch.dict("os.environ", {"SUB2API_PROFILE":"standard"}):
                other = checkpoint.enrich_config(reliability.run_config(args), 4, 1)
                with self.assertRaisesRegex(ValueError, "runtime"):
                    checkpoint.load(directory, other, random.Random(1))

    async def test_ollama_ignores_profile_and_preserves_all_params(self):
        with patch.dict("os.environ", {"SUB2API_PROFILE":"codex_oauth"}):
            session = session_with(Response(data={"choices":[{"message":{"content":"local"}}]}))
            text = await llm_router.get_llm_response_async(MESSAGES, "gemma3:12b", PARAMS, session=session)
            self.assertEqual(text, "local")
            self.assertEqual(session.post.call_args.kwargs["json"],
                             dict(model="gemma3:12b", messages=MESSAGES, **PARAMS))

    async def test_codex_400_is_not_adapted_or_retried(self):
        with patch.dict("os.environ", dict(ENV, SUB2API_PROFILE="codex_oauth")):
            session = session_with(Response(status=400))
            with self.assertRaisesRegex(provider.ProviderError, "HTTP 400"):
                await using("sub2api", lambda: provider.get_response_async(
                    MESSAGES, "gpt", PARAMS, session=session))
            self.assertEqual(session.post.call_count, 1)

    async def test_standard_normalization_and_unknown_profile(self):
        with patch.dict("os.environ", {"SUB2API_PROFILE":"standard"}):
            original = dict(PARAMS, user="a"*200)
            expected = llm_router._normalize_openrouter_user(original)
            expected["max_output_tokens"] = expected.pop("max_tokens")
            self.assertEqual(provider.parameters(original), expected)
        with patch.dict("os.environ", {"SUB2API_PROFILE":"typo"}):
            with self.assertRaises(ValueError):
                provider.parameters(PARAMS)
