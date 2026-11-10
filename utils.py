"""Data preparation for the local reproduction of paper section 4.1."""

import csv
import hashlib
import io
import json
import random
from pathlib import Path


PROMPT = "Exploring Venus"
SPLIT_SEED = 1
TRAIN_SIZE = 100
MANIFEST = Path(__file__).with_name("asap2_venus_split.json")


def read_venus():
    path = Path(__file__).with_name("dataset") / "ASAP_2_Final_github_train.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Place the labeled ASAP 2.0 CSV at: {path}")
    contents = path.read_bytes()
    reader = csv.DictReader(io.StringIO(contents.decode("utf-8-sig"), newline=""))
    required = {"essay_id", "full_text", "score", "prompt_name"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError(f"Missing ASAP 2.0 columns: {required - set(reader.fieldnames or [])}")

    rows = {}
    seen_texts = set()
    for row in reader:
        if row["prompt_name"] != PROMPT:
            continue
        essay_id = row["essay_id"].strip()
        text = row["full_text"]
        normalized_text = " ".join(text.casefold().split())
        score = int(row["score"])
        if not essay_id or essay_id in rows or not normalized_text or normalized_text in seen_texts or score not in range(1, 7):
            raise ValueError(f"Invalid or duplicate Venus record at CSV line {reader.line_num}")
        seen_texts.add(normalized_text)
        rows[essay_id] = {
            "essay_id": essay_id,
            "response": text,
            "answer": score,
            "essay_prompt": row.get("assignment") or "",
        }
    if len(rows) - test_size(len(rows)) < TRAIN_SIZE:
        raise ValueError("Too few Exploring Venus essays for this split")
    return path, hashlib.sha256(contents).hexdigest(), rows


def test_size(total):
    return (total + 9) // 10


def prepare_asap2_dataset():
    _, digest, rows = read_venus()
    config = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if config["csv_sha256"] != digest:
        raise ValueError("ASAP 2.0 CSV differs from the pinned Venus split")
    train_ids, test_ids = config["train_ids"], config["test_ids"]
    all_ids = train_ids + test_ids
    if (
        len(train_ids) != TRAIN_SIZE
        or len(test_ids) != test_size(len(rows))
        or len(set(all_ids)) != len(all_ids)
        or not set(all_ids).issubset(rows)
    ):
        raise ValueError("Invalid Venus split manifest")
    return [rows[key] for key in train_ids], [], [rows[key] for key in test_ids]


def prepare_asap_dataset(essay_set):
    raise NotImplementedError(f"ASAP 1.0 data adapter pending for essay set {essay_set}")


def prepare_ets_dataset():
    raise NotImplementedError("TOEFL11 data adapter requires the licensed corpus")


if __name__ == "__main__":
    path, digest, rows = read_venus()
    ids = sorted(rows)
    rng = random.Random(SPLIT_SEED)
    test_ids = rng.sample(ids, test_size(len(ids)))
    held_out = set(test_ids)
    train_ids = rng.sample([key for key in ids if key not in held_out], TRAIN_SIZE)
    config = {
        "source": "https://github.com/scrosseye/ASAP_2.0",
        "csv_file": path.name,
        "csv_sha256": digest,
        "prompt": PROMPT,
        "seed": SPLIT_SEED,
        "protocol": "Paper section 4.1: randomly hold out 10%, then sample 100 from the remainder. No validation split.",
        "local_choices": "Sorted essay IDs, Python random.Random, unstratified sampling without replacement, ceil(10%). Authors did not publish the original split seed, rounding rule or essay IDs.",
        "subset_count": len(ids),
        "test_fraction": 0.1,
        "train_count": len(train_ids),
        "validation_count": 0,
        "test_count": len(test_ids),
        "unused_count": len(ids) - len(train_ids) - len(test_ids),
        "train_ids": train_ids,
        "test_ids": test_ids,
    }
    with MANIFEST.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(config, output, indent=2)
        output.write("\n")
