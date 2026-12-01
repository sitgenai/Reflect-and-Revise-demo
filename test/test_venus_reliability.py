import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import inference
import reliability
from utils import MANIFEST, prepare_asap2_dataset, read_venus


class ScoreTests(unittest.TestCase):
    def test_integer_scores(self):
        for score in range(1, 7):
            self.assertEqual(reliability.parse_venus_score(f"Rationale: Evidence\nRating: {score}"), (score, "ok"))

    def test_missing_score(self):
        self.assertEqual(reliability.parse_venus_score("Rationale: Evidence"), (None, "missing_rating"))

    def test_invalid_format(self):
        for value in ("", "5.0", "5/6", "5 points", "05", "5\nRating: 6"):
            self.assertEqual(reliability.parse_venus_score("Rating: " + value), (None, "invalid_format"))

    def test_out_of_range(self):
        for value in ("0", "-1", "7", "100"):
            self.assertEqual(reliability.parse_venus_score("Rating: " + value), (None, "out_of_range"))

    def test_qwk_keeps_score_distances(self):
        self.assertAlmostEqual(reliability.venus_qwk([(1, 3), (3, 1), (6, 6)], 3), 13 / 19)

    def test_qwk_degenerate_and_coverage(self):
        self.assertIsNone(reliability.venus_qwk([(1, 1)] * 10, 10))
        self.assertIsNone(reliability.venus_qwk([(1, 1), (6, 6)], 3))
        self.assertEqual(reliability.venus_qwk([(1, 6), (6, 1)], 2), -1)


class SamplingTests(unittest.TestCase):
    def test_original_matches_source_example(self):
        essays = [{"answer": score} for score in [1, 1, 1, 1, 2, 2, 3]]
        self.assertEqual(reliability.sample_errors(essays, 5, random.Random(1), "original"), [0, 2, 5, 4])

    def test_corrected_balances_and_fills(self):
        essays = [{"answer": score} for score in [1] * 10 + [2] * 4 + [6]]
        selected = reliability.sample_errors(essays, 8, random.Random(1), "corrected")
        self.assertEqual(len(set(selected)), 8)
        scores = [essays[index]["answer"] for index in selected]
        self.assertEqual(scores.count(6), 1)
        self.assertEqual(sorted([scores.count(1), scores.count(2)]), [3, 4])
        self.assertEqual(selected, reliability.sample_errors(essays, 8, random.Random(1), "corrected"))
        self.assertEqual(len(reliability.sample_errors(essays, 30, random.Random(1), "corrected")), 15)


class DataTests(unittest.TestCase):
    def test_pinned_split_and_disjoint_text(self):
        config = json.loads(MANIFEST.read_text(encoding="utf-8"))
        train, validation, test = prepare_asap2_dataset()
        self.assertEqual((len(train), len(validation), len(test)), (100, 0, 302))
        for essays, key in ((train, "train_ids"), (test, "test_ids")):
            self.assertEqual([row["essay_id"] for row in essays], config[key])
        for key in (lambda r: r["essay_id"], lambda r: " ".join(r["response"].casefold().split())):
            self.assertTrue({key(row) for row in train}.isdisjoint(key(row) for row in test))
        self.assertEqual(read_venus()[1], config["csv_sha256"])

    def test_manifest_rejects_overlap(self):
        config = json.loads(MANIFEST.read_text(encoding="utf-8"))
        config["test_ids"][0] = config["train_ids"][0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with patch("utils.MANIFEST", path), self.assertRaisesRegex(ValueError, "Invalid Venus split"):
                prepare_asap2_dataset()


class ScoringIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_and_logs_through_scoring_entry(self):
        send = AsyncMock(side_effect=[
            ["Rationale: Good\nRating: 6", "Rating: 9", "Rating: 2/6"],
            ["Rationale: Fixed\nRating: 1", TimeoutError("mock")],
            ["Missing score"],
        ])
        essays = [
            {"essay_id": "a", "response": "Essay A", "answer": 6},
            {"essay_id": "b", "response": "Essay B", "answer": 1},
            {"essay_id": "c", "response": "Essay C", "answer": 2},
        ]
        with tempfile.TemporaryDirectory() as directory, patch("inference.get_llm_responses_batch_async", send):
            path = Path(directory) / "scoring.jsonl"
            _, accuracy, qwk = await inference.evaluate_on_rubric(
                reliability.MODEL, {}, essays, "Rubric", "", "ASAP2", log_path=path
            )
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([len(call.args[0]) for call in send.await_args_list], [3, 2, 1])
        self.assertEqual([record["predicted_score"] for record in records], [6, 1, None])
        self.assertEqual(records[1]["rationale"], "Fixed")
        self.assertEqual(records[2]["parse_status"], "missing_rating")
        self.assertEqual([attempt["status"] for attempt in records[2]["attempts"]], ["invalid_format", "request_error", "missing_rating"])
        self.assertEqual(records[0]["rubric_version"], reliability.rubric_version("Rubric"))
        self.assertEqual(accuracy, 1)
        self.assertIsNone(qwk)


if __name__ == "__main__":
    unittest.main()
