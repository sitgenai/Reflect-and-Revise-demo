import llm_provider
import experiment_paths
import hashlib
import json
import math
import re
from pathlib import Path
from urllib.request import urlopen

from sklearn.metrics import cohen_kappa_score

from utils import MANIFEST

MODEL = "qwen2.5:7b"
SEED = 1
SCORING_PARAMS = {"temperature": 0, "max_tokens": 512, "seed": SEED}
REVISION_PARAMS = {"temperature": 0.2, "max_tokens": 2048, "seed": SEED}
MAX_SCORING_ATTEMPTS = 3


def parse_venus_score(response, score_range=(1, 6)):
    if not isinstance(response, str):
        return None, "request_error"
    ratings = re.findall(r"(?im)^\s*Rating:[ \t]*([^\r\n]*)", response)
    if not ratings:
        return None, "missing_rating"
    if len(ratings) != 1 or not re.fullmatch(r"-?[0-9]+", ratings[0].strip()):
        return None, "invalid_format"
    value = ratings[0].strip()
    if value not in tuple(str(i) for i in range(score_range[0], score_range[1] + 1)):
        return None, "out_of_range" if not value.startswith("0") or value == "0" else "invalid_format"
    return int(value), "ok"


def venus_qwk(pairs, total, score_range=(1, 6)):
    if not pairs or len(pairs) / total < 0.90:
        return None
    truth, predicted = zip(*pairs)
    if len(set(truth + predicted)) == 1:
        return None
    value = float(cohen_kappa_score(truth, predicted, labels=range(score_range[0], score_range[1] + 1), weights="quadratic"))
    return value if math.isfinite(value) else None


def sample_errors(examples, size, rng, mode):
    if mode == "original":
        indices = rng.sample(range(len(examples)), min(size, len(examples)))
        buckets = {}
        for index in indices:
            buckets.setdefault(examples[index]["answer"], []).append(index)
        if not buckets:
            return []
        quota = max(1, size // len(buckets))
        return [index for bucket in buckets.values() for index in rng.sample(bucket, min(quota, len(bucket)))]

    buckets = {}
    for index, example in enumerate(examples):
        buckets.setdefault(example["answer"], []).append(index)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    selected = []
    while len(selected) < min(size, len(examples)):
        active = [bucket for bucket in buckets.values() if bucket]
        rng.shuffle(active)
        for bucket in active[:size - len(selected)]:
            selected.append(bucket.pop())
    return selected


def rubric_version(rubric):
    return hashlib.sha256(rubric.encode("utf-8")).hexdigest()


def append_records(path, records):
    with Path(path).open("a", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


async def score_batch(send, messages, essays, rubric, parse_rationale, log_path, *, score_range=(1, 6)):
    responses = [None] * len(essays)
    attempts = [[] for _ in essays]
    pending = list(range(len(essays)))
    version = rubric_version(rubric)
    for _ in range(MAX_SCORING_ATTEMPTS):
        if not pending:
            break
        received = await send([messages[index] for index in pending])
        if len(received) != len(pending):
            raise ValueError("Scoring responses do not match the request count")
        retry = []
        for index, response in zip(pending, received):
            score, status = parse_venus_score(response, score_range)
            attempts[index].append({"status": status, "response": response if isinstance(response, str) else str(response)})
            responses[index] = response if score is not None else None
            if score is None:
                retry.append(index)
        pending = retry

    records = []
    for essay, response, history in zip(essays, responses, attempts):
        score, _ = parse_venus_score(response, score_range)
        records.append({
            "essay_id": essay["essay_id"],
            "human_score": essay["answer"],
            "predicted_score": score,
            "rationale": parse_rationale(response) if response is not None else None,
            "rubric_version": version,
            "parse_status": history[-1]["status"],
            "attempts": history,
        })
    append_records(log_path, records)
    return responses


def ollama_metadata(model):
    with urlopen("http://localhost:11434/api/version", timeout=5) as response:
        version = json.load(response)["version"]
    with urlopen("http://localhost:11434/api/tags", timeout=5) as response:
        models = json.load(response)["models"]
    selected = next((entry for entry in models if entry["name"] == model), None)
    if not selected or not selected.get("digest"):
        raise ValueError(f"Cannot identify installed Ollama model {model}")
    return {"ollama_version": version, "model": model, "digest": selected["digest"], "details": selected.get("details", {})}


def run_config(args):
    split = MANIFEST
    if getattr(args, "dataset", None) == "JP_GLOBAL1":
        import japanese_dataset
        split = japanese_dataset.MANIFEST
    result = {
        "arguments": vars(args),
        "experiment": experiment_paths.run_identity(args),
        "runtime": (llm_provider.runtime(args.model_name) if getattr(args, "provider", "ollama") == "sub2api"
                    else dict(ollama_metadata(args.model_name), provider="ollama",
                              endpoint="http://localhost:11434/v1/chat/completions")),
        "scoring_params": SCORING_PARAMS,
        "revision_params": REVISION_PARAMS,
        "algorithm_seed": SEED,
        "split_sha256": hashlib.sha256(split.read_bytes()).hexdigest(),
        "scoring_attempt_limit": MAX_SCORING_ATTEMPTS,
    }
    if getattr(args, "dataset", None) == "JP_GLOBAL1":
        result["dataset"] = json.loads(split.read_text(encoding="utf-8"))
        result["dataset"]["prompt_sha256"] = rubric_version(japanese_dataset.QUESTION)
    return result


def write_config(directory, config):
    with (Path(directory) / "run_config.json").open("x", encoding="utf-8") as output:
        json.dump(config, output, indent=2, ensure_ascii=False)
