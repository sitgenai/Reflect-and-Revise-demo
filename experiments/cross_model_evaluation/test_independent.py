import argparse
import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import independent
from independent import Run, SafeStop, save_json
import inference
import llm_router
import reliability


class ReplayTest(unittest.IsolatedAsyncioTestCase):
    async def test_mid_round_resume_reuses_requests(self):
        essays = [{"essay_id": str(i), "answer": i, "response": f"Essay {i}."} for i in (1, 2, 3, 4)]
        config = {"execution": {"batch_size": 4, "concurrency": 1}}
        runtime = {"model": "mock", "digest": "mock", "context_length": 32768}
        calls = []

        def fixture(model, path):
            args = argparse.Namespace(dataset="ASAP2", model_name=model, iteration=2, top_k=1,
                                      monte_carlo_runs=1, batch_sizes=[2], sampling="original",
                                      with_rationale="True", trial=path.name)
            return config, args, reliability.SCORING_PARAMS.copy(), essays, "Original rubric"

        async def model(messages, name, params, *args, **kwargs):
            calls.append(messages)
            if stop and len(calls) == 7:
                raise SafeStop("synthetic interruption during round 1")
            if params["temperature"]:
                return "```\nRevised rubric\n```"
            text = messages[0]["content"]
            score = next(i for i in (1,2,3,4) if f"Essay {i}." in text)
            if score == 4:
                score = 3
            return f"Rationale: Evidence.\nRating: {score}"

        with tempfile.TemporaryDirectory() as temp:
            stalled = Path(temp) / "resumed"
            complete = Path(temp) / "continuous"
            for p in (stalled, complete):
                pre = Path(temp) / "preflight" / p.name
                pre.mkdir(parents=True)
                save_json(pre / "passed.json", {"runtime": runtime})
            with patch.object(independent, "ROOT", Path(temp)), \
                 patch("experiment_paths.model_id", return_value="mock"), \
                 patch("experiment_paths.run_path", side_effect=lambda model, kind, run: Path(temp) / kind / run), \
                 patch.object(independent, "historical_inputs", fixture), \
                 patch.object(independent, "runtime", return_value=runtime), \
                 patch.object(independent, "residency"), \
                 patch.object(llm_router, "get_llm_response_async", model):
                stop = True
                await Run(stalled, "mock", False).execute()
                self.assertEqual(independent.read_json(stalled / "progress.json")["status"], "stopped")
                self.assertEqual(independent.read_json(stalled / "checkpoint.json")["next_round"], 1)
                stop = False
                calls.clear()
                await Run(stalled, "mock", True).execute()
                restarted_calls = len(calls)
                self.assertEqual(independent.read_json(stalled / "progress.json")["replayed_calls_this_start"], 2)
                calls.clear()
                await Run(complete, "mock", False).execute()
                self.assertEqual(len(calls) - restarted_calls, 6)
                for phase in range(3):
                    f = f"round_{phase:03d}/metrics.json"
                    self.assertEqual(independent.read_json(stalled / f), independent.read_json(complete / f))
                self.assertTrue((stalled / "实验报告.md").is_file())
