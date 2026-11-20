"""Sub2API Responses transport and credential-free provider identity."""
import asyncio
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
from uuid import uuid4

import aiohttp
import requests

_SELECTED = ContextVar("llm_provider", default="ollama")
_LOG = ContextVar("llm_request_log", default=None)


class ProviderError(RuntimeError):
    """Safe error text with no upstream body, authorization or request payload."""


def current_provider():
    return _SELECTED.get()


def endpoint():
    base = os.environ.get("SUB2API_BASE_URL", "").strip().rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("SUB2API_BASE_URL must be an HTTP(S) base URL without credentials or query")
    if not parsed.path.endswith("/v1"):
        raise ValueError("SUB2API_BASE_URL must end with /v1")
    return base + "/responses"


def retry_limit():
    value = int(os.environ.get("SUB2API_HTTP_RETRIES", "0"))
    if not 0 <= value <= 3:
        raise ValueError("SUB2API_HTTP_RETRIES must be between 0 and 3")
    return value


def headers():
    raw_key = os.environ.get("SUB2API_API_KEY", "")
    if not raw_key.strip() or any(ord(character) < 32 or ord(character) == 127 for character in raw_key):
        raise ValueError("SUB2API_API_KEY is missing or contains an ASCII control character")
    key = raw_key.strip()
    return {"Authorization": "Bearer " + key, "Content-Type": "application/json"}


def provider_entry(function):
    @wraps(function)
    async def execute(args):
        provider = getattr(args, "provider", "ollama")
        if provider not in ("ollama", "sub2api"):
            raise ValueError("Unsupported provider")
        if provider == "sub2api":
            endpoint()
            headers()
            retry_limit()
        token = _SELECTED.set(provider)
        log_token = _LOG.set(None)
        try:
            return await function(args)
        finally:
            _LOG.reset(log_token)
            _SELECTED.reset(token)
    return execute


def set_log_directory(directory):
    _LOG.set(Path(directory) / "transport.jsonl")


def runtime(model):
    return {"provider": "sub2api", "model": model, "endpoint": endpoint(),
            "api": "responses", "remote_version": "unverified",
            "http_retries": retry_limit(), "seed_support": "unverified_extension",
            "output_limit_mapping": "max_tokens -> max_output_tokens",
            "async_timeout_seconds": 90}


def parameters(config):
    values = dict(config or {})
    if "max_output_tokens" in values and "max_tokens" in values:
        raise ValueError("Specify only one output token limit")
    if "max_tokens" in values:
        values["max_output_tokens"] = values.pop("max_tokens")
    if set(values) - {"max_output_tokens", "temperature", "seed", "user"}:
        raise ValueError("Unsupported Responses parameter")
    return values


def payload(messages, model, config):
    inputs = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role not in ("system", "developer", "user", "assistant") or not isinstance(content, str):
            raise ValueError("Responses adapter requires text messages with explicit roles")
        inputs.append({"role": role, "content": content})
    return {"model": model, "input": inputs, "stream": False, **parameters(config)}


def request_fingerprint(messages, model, config):
    provider = current_provider()
    url = endpoint() if provider == "sub2api" else "http://localhost:11434/v1/chat/completions"
    return hashlib.sha256(json.dumps(
        [provider, url, model, config, messages], ensure_ascii=False, sort_keys=True
    ).encode()).hexdigest()


def response_text(data):
    if not isinstance(data, dict):
        raise ProviderError("Sub2API response is not a JSON object")
    if data.get("error"):
        raise ProviderError("Sub2API returned an API error")
    if data.get("status") not in (None, "completed"):
        raise ProviderError("Sub2API response is not completed")
    parts = []
    output = data.get("output", [])
    if not isinstance(output, list):
        raise ProviderError("Sub2API output must be an array")
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        if item.get("role", "assistant") != "assistant":
            continue
        if item.get("status") not in (None, "completed"):
            raise ProviderError("Sub2API message is incomplete")
        content = item.get("content", [])
        if not isinstance(content, list):
            raise ProviderError("Sub2API message content must be an array")
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "refusal":
                raise ProviderError("Sub2API refused the request")
            if block.get("type") == "output_text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
    text = "".join(parts)
    if not text and isinstance(data.get("output_text"), str):
        text = data["output_text"]
    key = os.environ.get("SUB2API_API_KEY", "").strip()
    if key and key in text:
        raise ProviderError("Sub2API output contains a credential and was discarded")
    return text


def usage_metadata(data):
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    result = {}
    for name in ("input_tokens", "output_tokens", "total_tokens"):
        if isinstance(usage.get(name), int):
            result[name] = usage[name]
    for name, field in (("input_tokens_details", "cached_tokens"), ("output_tokens_details", "reasoning_tokens")):
        details = usage.get(name)
        if isinstance(details, dict) and isinstance(details.get(field), int):
            result[name] = {field: details[field]}
    return result


def record(identity, attempt, started, status, outcome, data=None):
    path = _LOG.get()
    if path is None:
        return
    data = data if isinstance(data, dict) else {}
    row = dict(identity, http_attempt=attempt + 1, http_status=status, outcome=outcome,
               elapsed_s=time.monotonic() - started, usage=usage_metadata(data))
    # Only allow bounded response identifiers, never arbitrary upstream error text.
    import re
    for name in ("id", "model"):
        value = data.get(name)
        if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._:/-]{1,200}", value):
            key = os.environ.get("SUB2API_API_KEY", "").strip()
            if not key or key not in value:
                row["response_" + name] = value
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(row, ensure_ascii=False) + "\n")


def identity(messages, model, config):
    return {"logical_request_id": uuid4().hex, "request_fingerprint": request_fingerprint(messages, model, config),
            "provider": "sub2api", "request_model": model, "endpoint": endpoint()}


async def get_response_async(messages, model, config, session=None, timeout=90, retry_delay=1.0):
    url, auth, body = endpoint(), headers(), payload(messages, model, config)
    tag = identity(messages, model, config)
    owns_session = session is None
    if owns_session:
        session = aiohttp.ClientSession()
    try:
        for attempt in range(retry_limit() + 1):
            started, status, data, again = time.monotonic(), None, None, False
            try:
                async with session.post(url, headers=auth, json=body, timeout=timeout, allow_redirects=False) as response:
                    status = response.status
                    if status < 200 or status >= 300:
                        again = status in (429, 500, 502, 503, 504)
                        raise ProviderError(f"Sub2API HTTP {status}")
                    try:
                        data = await response.json()
                    except (ValueError, aiohttp.ContentTypeError):
                        raise ProviderError("Sub2API returned invalid JSON") from None
                text = response_text(data)
                record(tag, attempt, started, status, "success" if text.strip() else "empty", data)
                return text
            except (aiohttp.ClientError, asyncio.TimeoutError):
                again = True
                error = "Sub2API transport timeout or connection failure; server completion is unknown"
            except ProviderError as failure:
                error = str(failure)
            record(tag, attempt, started, status, error, data)
            if not again or attempt == retry_limit():
                raise ProviderError(error) from None
            await asyncio.sleep(retry_delay * (2 ** attempt))
    finally:
        if owns_session:
            await session.close()


def get_response(messages, model, config, timeout=60, retry_delay=1.0):
    url, auth, body = endpoint(), headers(), payload(messages, model, config)
    tag = identity(messages, model, config)
    for attempt in range(retry_limit() + 1):
        started, status, data, again = time.monotonic(), None, None, False
        try:
            with requests.post(url, headers=auth, json=body, timeout=timeout, allow_redirects=False) as response:
                status = response.status_code
                if status < 200 or status >= 300:
                    again = status in (429, 500, 502, 503, 504)
                    raise ProviderError(f"Sub2API HTTP {status}")
                try:
                    data = response.json()
                except ValueError:
                    raise ProviderError("Sub2API returned invalid JSON") from None
            text = response_text(data)
            record(tag, attempt, started, status, "success" if text.strip() else "empty", data)
            return text
        except requests.RequestException:
            again = True
            error = "Sub2API transport timeout or connection failure; server completion is unknown"
        except ProviderError as failure:
            error = str(failure)
        record(tag, attempt, started, status, error, data)
        if not again or attempt == retry_limit():
            raise ProviderError(error) from None
        time.sleep(retry_delay * (2 ** attempt))
