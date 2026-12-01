import argparse
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import checkpoint
import inference


class CheckpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_interrupted_round_matches_continuous_run(self):
        essays = [
            {"essay_id": str(score), "response": f"essay-{score}", "answer": score}
            for score in range(1, 5)
        ]
        base = dict(dataset="ASAP2", seed_prompt="expert", model_name="qwen2.5:7b",
                    train_size=4, iteration=2, top_k=1, batch_sizes=[2],
                    monte_carlo_runs=1, sampling="original", with_rationale="True",
                    optimize_method="base", api_params=None)


        async def score(messages, **kwargs):
            import re

            responses = []
            for message in messages:
                prompt = message[0]["content"]
                score = int(re.search(r"essay-([1-4])", prompt)[1])
                if "revised rubric" in prompt:
                    prediction = 2 if score == 1 else score
                else:
                    prediction = 1 if score == 4 else score
                responses.append(f"Rationale: evidence\nRating: {prediction}")
            return responses

        async def revise(messages, *args):

            return "```\nrevised rubric\n```"

        runtime = {"ollama_version": "mock", "model": base["model_name"], "digest": "mock"}
        with tempfile.TemporaryDirectory() as temporary:
            import os

            cwd = os.getcwd()
            self.addCleanup(os.chdir, cwd)
            os.chdir(temporary)
            try:
                with patch.object(inference, "prepare_dataset", return_value=("", "initial rubric", essays, [], [])), \
                     patch("reliability.ollama_metadata", return_value=runtime), \
                     patch.object(inference, "get_llm_responses_batch_async", side_effect=score), \
                     patch.object(inference, "get_llm_response_async", side_effect=revise):
                    async def run(trial, resume=False):
                        with patch("experiment_paths.ROOT", Path(temporary)):
                            await inference.main(argparse.Namespace(**base, trial=trial, run_id=f"venus-ollama-20261120-{1 if trial == 'continuous' else 2:02d}", provider="ollama", model_id="qwen2p5-7b", resume=resume))

                    await run("continuous")
                    real_save = checkpoint.save

                    def interrupt(directory, config, next_round, *args):
                        if next_round == 3:
                            raise InterruptedError("before committing round 2")
                        return real_save(directory, config, next_round, *args)

                    with patch.object(checkpoint, "save", side_effect=interrupt):
                        with self.assertRaises(InterruptedError):
                            await run("resumed")
                    full = next(Path("experiments/qwen2p5-7b/optimization/venus-ollama-20261120-01").rglob("checkpoint.json")).parent
                    resumed = next(Path("experiments/qwen2p5-7b/optimization/venus-ollama-20261120-02").rglob("checkpoint.json")).parent
                    self.assertEqual(json.loads((resumed / "checkpoint.json").read_text())["next_round"], 2)
                    complete = (resumed / "round_001" / "scoring.jsonl").read_bytes()
                    with patch.object(inference, "get_llm_responses_batch_async", side_effect=score) as calls:
                        await run("resumed", resume=True)
                        self.assertGreater(calls.await_count, 0)
                        self.assertTrue(any("revised rubric" in msg[0]["content"]
                                            for call in calls.await_args_list for msg in call.args[0]))
                    self.assertEqual(complete, (resumed / "round_001" / "scoring.jsonl").read_bytes())
                    archives = list((resumed / "incomplete").glob("round_002-*"))
                    self.assertEqual(len(archives), 1)
                    self.assertEqual(len(list((archives[0] / "rubric_evolutions").glob("*.txt"))), 1)
                    self.assertEqual(len(list((resumed / "round_002" / "rubric_evolutions").glob("*.txt"))), 1)
                    with patch.object(inference, "get_llm_responses_batch_async") as calls:
                        await run("resumed", resume=True)
                        calls.assert_not_called()
                    for name in ("next_round", "top_k", "best_rubric", "best_qwk", "random_state", "phase_status"):
                        a, b = [json.loads((directory / "checkpoint.json").read_text())[name] for directory in (full, resumed)]
                        self.assertEqual(a, b, name)
                    for phase in ("round_000", "round_001", "round_002"):
                        for file in (full / phase).rglob("*"):
                            if file.is_file():
                                self.assertEqual(file.read_bytes(), (resumed / file.relative_to(full)).read_bytes())
            finally:
                os.chdir(cwd)

    async def test_resume_rejects_changed_config_but_allows_unrelated_commit(self):
        rng = random.Random(123)
        config = {"arguments": {"iteration": 2, "sampling": "original"},
                  "git_head": "before", "code_sha256": {"inference.py": "same"},
                  "csv_sha256": "data", "runtime": {"model": "qwen2.5:7b"}}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint.save(directory, config, 1, [], "best", 0.4, rng, "scored")
            expected = rng.random()
            checkpoint.load(directory, dict(config, git_head="after"), rng)
            self.assertEqual(rng.random(), expected)
            for key in ("code_sha256", "csv_sha256", "runtime", "arguments"):
                with self.assertRaisesRegex(ValueError, f"mismatch in {key}"):
                    checkpoint.load(directory, dict(config, **{key: {}}), rng)
