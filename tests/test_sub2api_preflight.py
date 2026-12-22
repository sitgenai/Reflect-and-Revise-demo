"""No-network tests for the manual 14-request validation harness."""
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch
import experiment_paths
import inference
from tests.test_sub2api import Response, ENV

spec = importlib.util.spec_from_file_location("manual_preflight",
    Path(__file__).resolve().parents[1]/"scripts/sub2api_preflight.py")
manual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manual)


class PreflightTests(unittest.TestCase):
    def exercise(self, failure=False, malformed=False):
        bodies=[]
        class Session:
            async def close(self):
                pass
            def post(self,url,**kwargs):
                body=kwargs["json"]; bodies.append(body)
                if failure:
                    return Response(status=400)
                text = ("\x60\x60\x60\nRevised rubric\n\x60\x60\x60"
                        if body["input"][0]["content"].startswith("EVOLVE")
                        else ("bad format" if malformed else "Rationale: Evidence.\nRating: 4"))
                return Response(data={"status":"completed","output_text":text,
                    "usage":{"input_tokens":10,"output_tokens":5,"total_tokens":15}})
        http=MagicMock()
        http.__enter__.return_value=http
        replies=[]
        for status,data in ((200,{}),(401,{}),(200,{"data":[{"id":"gpt-5.6-sol"}]})):
            response=MagicMock(status_code=status)
            response.json.return_value=data
            replies.append(response)
        http.get.side_effect=replies
        essays=[{"essay_id":str(i),"response":"Essay "+str(i),"answer":2} for i in range(100)]
        tests=[{"essay_id":"test"+str(i)} for i in range(302)]
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(experiment_paths,"ROOT",Path(directory)), \
             patch.dict("os.environ",dict(ENV,SUB2API_PROFILE="codex_oauth")), \
             patch("requests.Session",return_value=http), \
             patch("aiohttp.ClientSession",side_effect=lambda **kwargs:Session()), \
             patch.object(inference,"prepare_dataset",return_value=("", "Expert",essays,[],tests)), \
             patch.object(inference,"PROMPT_FOR_EVOLUTION_WITH_RATIONALE","EVOLVE {current_rubric} {examples}"), \
             patch.object(inference,"ASYNC_BATCH_SIZE",4), \
             patch.object(inference,"ASYNC_CONCURRENCY",1), redirect_stdout(io.StringIO()):
            harness=manual.Preflight()
            code=harness.run()
            report=json.loads((harness.out/"report.json").read_text(encoding="utf-8"))
        return code,report,bodies

    def test_fourteen_requests_and_parameters_and_results(self):
        code,report,bodies=self.exercise()
        self.assertEqual(code,0)
        self.assertEqual(len(bodies),14)
        self.assertEqual(report["generation_calls_started"],14)
        self.assertEqual([b["concurrency"] for b in report["benchmark"]],[1,2,4])
        for body in bodies:
            self.assertEqual(set(body),{"model","input","stream"})
        for item in report["benchmark"]:
            self.assertTrue(item["order_complete"])
            self.assertEqual(item["parse_success_count"],4)
            self.assertEqual(item["usage"]["total_tokens"],60)

    def test_first_http_error_stops_without_retry(self):
        code,report,bodies=self.exercise(failure=True)
        self.assertEqual(code,1)
        self.assertEqual(len(bodies),1)
        self.assertEqual(report["stage"],"formal_scoring")
        self.assertEqual(report["benchmark"],[])

    def test_parse_error_retains_raw_result_and_stops(self):
        code,report,bodies=self.exercise(malformed=True)
        self.assertEqual(code,1)
        self.assertEqual(len(bodies),1)
        self.assertEqual(report["formal_scoring"]["scores"][0]["raw_output"],"bad format")
