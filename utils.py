"""Data adapters reconstructed for the local method reproduction."""

import csv
import os
from pathlib import Path

from sklearn.model_selection import train_test_split


def prepare_asap2_dataset():
    path = Path(os.environ.get("ASAP2_DATA", "dataset/ASAP_2_Final_github_train.csv"))
    if not path.is_file():
        raise FileNotFoundError(f"Set ASAP2_DATA to the labeled ASAP 2.0 CSV: {path}")

    prompt = os.environ.get("ASAP2_PROMPT_NAME")
    rows = []
    seen_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"essay_id", "full_text", "score"}
        if prompt:
            required.add("prompt_name")
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing ASAP 2.0 columns: {required - set(reader.fieldnames or [])}")
        for row in reader:
            if prompt and row["prompt_name"] != prompt:
                continue
            essay_id = row["essay_id"]
            score = int(row["score"])
            if not essay_id or essay_id in seen_ids or not row["full_text"].strip() or score not in range(1, 7):
                raise ValueError(f"Invalid or duplicate ASAP 2.0 record at CSV line {reader.line_num}")
            seen_ids.add(essay_id)
            rows.append({
                "essay_id": essay_id,
                "response": row["full_text"],
                "answer": score,
                "essay_prompt": row.get("assignment") or "",
            })

    if not rows:
        raise ValueError(f"No ASAP 2.0 essays found for prompt {prompt!r}")

    # Local method-reproduction split, independent of the authors' sample IDs.
    train, held_out = train_test_split(
        rows, test_size=0.2, random_state=1, stratify=[row["answer"] for row in rows]
    )
    validation, test = train_test_split(
        held_out, test_size=0.5, random_state=1, stratify=[row["answer"] for row in held_out]
    )
    return train, validation, test


def prepare_asap_dataset(essay_set):
    raise NotImplementedError(f"ASAP 1.0 data adapter pending for essay set {essay_set}")


def prepare_ets_dataset():
    raise NotImplementedError("TOEFL11 data adapter requires the licensed corpus")
