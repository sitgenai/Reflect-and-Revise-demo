"""Canonical experiment locations. This module never creates directories."""
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TYPES = ("optimization", "evaluation", "preflight", "benchmark")
PROVIDERS = ("ollama", "sub2api")
QWEN_HISTORY = "trial_asap2-venus-original-t5-k3-m4-b4-8-12-01"
LLAMA_HISTORY = "llama-venus-five-20261117"
BENCHMARK_HISTORY = "benchmark-20261117-02"


def model_id(model):
    aliases = {"qwen2.5:7b": "qwen2p5-7b", "llama3.1:8b": "llama3p1-8b",
               "gemma3:12b": "gemma3-12b", "gpt-5.6-sol": "gpt-5p6-sol"}
    if model in aliases:
        return aliases[model]
    raise ValueError("Specify --model_id for a model without a registered path alias")


def validate_component(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*|_multi", value):
        raise ValueError(f"Invalid path component: {value!r}")
    return value


def validate_run_id(value, provider):
    if provider not in PROVIDERS:
        raise ValueError("Unsupported provider")
    match = re.fullmatch(r"([a-z0-9]+(?:-[a-z0-9]+)*)-" + provider + r"-(\d{8})-(\d{2,})", value)
    if not match or int(match[3]) < 1:
        raise ValueError("Run ID must be <dataset>-<provider>-<YYYYMMDD>-<sequence>")
    datetime.strptime(match[2], "%Y%m%d")
    return value


def run_path(identifier, kind, run_id, root=None):
    validate_component(identifier)
    if kind not in TYPES:
        raise ValueError("Unsupported experiment type")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError("Invalid run ID")
    return Path(root or ROOT) / "experiments" / identifier / kind / run_id


def output_path(args, kind):
    provider = getattr(args, "provider", "ollama")
    run_id = getattr(args, "run_id", None)
    if run_id is None:
        raise ValueError("Specify --run_id <dataset>-<provider>-<YYYYMMDD>-<sequence>")
    validate_run_id(run_id, provider)
    identifier = getattr(args, "model_id", None) or model_id(args.model_name)
    return run_path(identifier, kind, run_id)


def source_optimization(args):
    source = getattr(args, "optimization_run_id", None)
    if not source:
        raise ValueError("Specify --optimization_run_id for optimized evaluation")
    identifier = getattr(args, "model_id", None) or model_id(args.model_name)
    return run_path(identifier, "optimization", source)


def add_arguments(parser, evaluation=False):
    parser.add_argument("--provider", choices=PROVIDERS, default="ollama")
    parser.add_argument("--model_id")
    parser.add_argument("--run_id", required=True)
    if evaluation:
        parser.add_argument("--optimization_run_id")


def validate_provider(args):
    if getattr(args, "provider", "ollama") not in PROVIDERS:
        raise ValueError("Unsupported provider")


def require_local_provider(args):
    if getattr(args, "provider", "ollama") != "ollama":
        raise ValueError("This benchmark is Ollama-only; use inference.py/evaluate.py for Sub2API")


def run_identity(args):
    return {"layout_version": 2, "provider": getattr(args, "provider", "ollama"),
            "model_id": getattr(args, "model_id", None) or model_id(args.model_name),
            "request_model": args.model_name, "run_id": getattr(args, "run_id", args.trial),
            "type": "evaluation" if hasattr(args, "method") else "optimization"}
