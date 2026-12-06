"""Round-boundary state and exclusive writer for the Venus optimizer."""

import hashlib
import json
import os
import random
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import sklearn

from utils import MANIFEST


def atomic_write(path, contents):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="\n") as output:
        temporary = Path(output.name)
        try:
            output.write(contents)
            output.flush()
            os.fsync(output.fileno())
        except BaseException:
            output.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def exclusive_writer(directory):
    with (Path(directory) / ".writer.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def enrich_config(config, batch_size, concurrency):
    root = Path(__file__).resolve().parent
    files = ("checkpoint.py", "inference.py", "reliability.py", "utils.py",
             "llm_router.py", "agent_prompts.py", "rubric_prompts.py", "experiment_paths.py", "llm_provider.py", "request_journal.py")
    config["arguments"] = {key: value for key, value in config["arguments"].items() if key != "resume"}
    config["code_sha256"] = {
        name: hashlib.sha256((root / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        for name in files
    }
    if config["arguments"].get("dataset") == "JP_GLOBAL1":
        import japanese_dataset
        for name in ("japanese_dataset.py", "evaluate.py"):
            config["code_sha256"][name] = hashlib.sha256((root / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        config["data_sha256"] = japanese_dataset.sha(japanese_dataset.RAW)
        config["rubric_sha256"] = japanese_dataset.sha(japanese_dataset.RUBRIC)
    else:
        config["csv_sha256"] = json.loads(MANIFEST.read_text(encoding="utf-8"))["csv_sha256"]
    config["execution"] = {
        "batch_size": batch_size, "concurrency": concurrency,
        "python": sys.version, "sklearn": sklearn.__version__,
    }
    try:
        config["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        config["git_head"] = None
    if config["arguments"].get("provider") == "sub2api":
        import request_journal
        config["request_journal"] = dict(request_journal.POLICY)
    return config


def save(directory, config, next_round, top_k, best_rubric, best_qwk, rng, phase_status):
    state = {
        "schema": 2 if "request_journal" in config else 1, "config": config, "next_round": next_round, "top_k": top_k,
        "best_rubric": best_rubric, "best_qwk": best_qwk,
        "random_state": rng.getstate(), "phase_status": phase_status,
    }
    atomic_write(Path(directory) / "checkpoint.json", json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False))


def load(directory, config, rng):
    state = json.loads((Path(directory) / "checkpoint.json").read_text(encoding="utf-8"))
    expected_schema = 2 if "request_journal" in config else 1
    if state["schema"] != expected_schema:
        raise ValueError("Checkpoint schema mismatch; explicit migration required")
    recorded = state["config"]
    for key in (recorded.keys() | config.keys()) - {"git_head"}:
        if recorded.get(key) != config.get(key):
            raise ValueError(f"Checkpoint mismatch in {key}")
    next_round = state["next_round"]
    if not 0 <= next_round <= config["arguments"]["iteration"] + 1:
        raise ValueError("Invalid next round in checkpoint")
    version, internal, gaussian = state["random_state"]
    rng.setstate((version, tuple(internal), gaussian))
    return state


def begin_phase(directory, number):
    directory = Path(directory)
    path = directory / f"round_{number:03d}"
    if path.exists():
        archive = directory / "incomplete"
        archive.mkdir(exist_ok=True)
        path.rename(archive / f"{path.name}-{uuid4().hex}")
    path.mkdir()
    (path / "rubric_evolutions").mkdir()
    (path / "best_rubric").mkdir()
    return str(path)
