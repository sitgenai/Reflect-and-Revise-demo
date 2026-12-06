"""Logical-position journal. No network lock, content cache, or quota auto-retry."""
import asyncio
from contextlib import contextmanager, asynccontextmanager
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

_ACTIVE = ContextVar("request_journal", default=None)
_SCOPE = ContextVar("request_scope", default={})
_ITEMS = ContextVar("request_items", default=None)
_KEY = ContextVar("journal_request_key", default=None)
POLICY = {"schema": 1, "identity_version": 1, "database": "requests.sqlite3"}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@contextmanager
def scope(**values):
    token = _SCOPE.set(dict(_SCOPE.get(), **values))
    try:
        yield
    finally:
        _SCOPE.reset(token)


def current_scope():
    return dict(_SCOPE.get())


def label(function, **values):
    if _ACTIVE.get() is None:
        return function
    @wraps(function)
    async def execute(*args, **kwargs):
        with scope(**values):
            return await function(*args, **kwargs)
    return execute


def scoring_sender(send, essays, messages, offset):
    if _ACTIVE.get() is None:
        return send
    attempt = 0
    positions = {id(message): i for i, message in enumerate(messages)}
    async def execute(pending):
        nonlocal attempt
        attempt += 1
        items = []
        for message in pending:
            index = positions[id(message)]
            items.append({"essay_id": str(essays[index]["essay_id"]),
                          "training_position": offset+index, "format_attempt": attempt})
        token = _ITEMS.set(items)
        try:
            return await send(pending)
        finally:
            _ITEMS.reset(token)
    return execute


async def item_call(function, message, index):
    items = _ITEMS.get()
    if _ACTIVE.get() is None or items is None:
        return await function(message)
    with scope(**items[index]):
        return await function(message)


class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS requests (
                logical_key TEXT PRIMARY KEY, position TEXT NOT NULL,
                fingerprint TEXT NOT NULL, identity TEXT NOT NULL, state TEXT NOT NULL,
                response TEXT, response_sha256 TEXT, metadata TEXT);
            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY, logical_key TEXT NOT NULL,
                state TEXT NOT NULL, http_status INTEGER, started REAL NOT NULL,
                ended REAL, detail TEXT);
        """)
        self.abort = None
        self.tasks = set()
        self.inflight_metadata = {}
        self.replayed = 0
        self.network_started = 0
        self.configured = False
    def bind(self, config):
        normalized = {k:v for k,v in config.items() if k!="git_head"}
        encoded = canonical(normalized)
        row = self.db.execute("SELECT value FROM metadata WHERE name='config'").fetchone()
        if row and row[0] != encoded:
            raise ValueError("Request journal configuration/version mismatch")
        if not row:
            with self.db:
                self.db.execute("INSERT INTO metadata VALUES('config',?)", (encoded,))
        with self.db:
            # Only reconcile uncertain requests after configuration/version validation.
            self.db.execute("UPDATE requests SET state='unknown' WHERE state='pending'")
            self.db.execute("UPDATE attempts SET state='unknown',ended=? WHERE state='pending'", (time.time(),))
        self.run_id = config.get("arguments", {}).get("run_id")
        self.configured = True

    async def invoke(self, messages, model, config, send):
        import llm_provider
        if not self.configured:
            raise ValueError("Request journal not bound to validated configuration")
        position = dict(_SCOPE.get())
        if position.get("stage") not in ("baseline","parent_scoring","candidate_scoring","revision","evaluation"):
            raise ValueError("Missing logical request stage")
        required = {"round", "run_id"}
        if position["stage"] == "revision":
            required |= {"mc", "parent_position", "batch_size", "sampled_essay_ids"}
        else:
            required |= {"essay_id", "training_position", "format_attempt"}
        if position["stage"]=="parent_scoring":
            required |= {"mc","parent_position"}
        if position["stage"]=="candidate_scoring":
            required |= {"candidate_position"}
        if not required <= position.keys():
            raise ValueError("Incomplete logical request position")
        if self.run_id is not None and position["run_id"] != self.run_id:
            raise ValueError("Logical request belongs to another run")
        identity = dict(provider=llm_provider.current_provider(),endpoint=llm_provider.endpoint(),
                        model=model,parameters=llm_provider.parameter_audit(config),
                        message_fingerprint=llm_provider.request_fingerprint(messages,model,config))
        key, fingerprint = canonical(position), digest(identity)
        row = self.db.execute("SELECT fingerprint,state,response,response_sha256,identity FROM requests WHERE logical_key=?", (key,)).fetchone()
        if row:
            if row[0] != fingerprint or row[4] != canonical(identity):
                raise ValueError("Logical request fingerprint mismatch")
            if row[1]=="completed":
                if hashlib.sha256(row[2].encode()).hexdigest()!=row[3]:
                    raise ValueError("Stored response checksum mismatch")
                self.replayed += 1
                return row[2]
        if self.abort is not None:
            raise RuntimeError("Request dispatch stopped after prior failure") from self.abort
        task = asyncio.current_task()
        if key in self.inflight_metadata:
            raise ValueError("Concurrent duplicate logical request")
        self.tasks.add(task)
        self.inflight_metadata[key] = {}
        started = time.time()
        with self.db:
            if not row:
                self.db.execute("INSERT INTO requests VALUES(?,?,?,?,'pending',NULL,NULL,NULL)",
                                (key, key, fingerprint, canonical(identity)))
            else:
                self.db.execute("UPDATE requests SET state='pending' WHERE logical_key=?", (key,))
            cursor = self.db.execute("INSERT INTO attempts(logical_key,state,started) VALUES(?,'pending',?)", (key,started))
            attempt_id = cursor.lastrowid
        token = _KEY.set(key)
        self.network_started += 1
        try:
            response = await send()
            if not isinstance(response, str):
                raise ValueError("Transport response must be original text")
            meta = canonical(self.inflight_metadata[key])
            # Commit full original text, including empty/malformed score text, before returning.
            with self.db:
                self.db.execute("UPDATE requests SET state='completed',response=?,response_sha256=?,metadata=? WHERE logical_key=?",
                    (response,hashlib.sha256(response.encode()).hexdigest(),meta,key))
                self.db.execute("UPDATE attempts SET state='completed',ended=?,http_status=?,detail=? WHERE id=?",
                    (time.time(),self.inflight_metadata[key].get("http_status"),meta,attempt_id))
            return response
        except BaseException as error:
            self.abort = error
            status = self.inflight_metadata[key].get("http_status")
            match = re.fullmatch(r"Sub2API HTTP (\d{3})",str(error))
            if match:
                status = int(match[1])
            state = "rejected" if status in (400,401,402,403,429) else "unknown"
            # Never store arbitrary exception bodies or credentials.
            detail = canonical({"error_type":type(error).__name__,
                "remote_completion_unknown":state=="unknown","metadata":self.inflight_metadata[key]})
            with self.db:
                self.db.execute("UPDATE requests SET state=?,metadata=? WHERE logical_key=?", (state,detail,key))
                self.db.execute("UPDATE attempts SET state=?,ended=?,http_status=?,detail=? WHERE id=?",
                    (state,time.time(),status,detail,attempt_id))
            raise
        finally:
            _KEY.reset(token)
            self.inflight_metadata.pop(key,None)
            self.tasks.discard(task)

    def close(self):
        self.db.close()


def note_transport(row):
    journal, key = _ACTIVE.get(), _KEY.get()
    if journal is not None and key in journal.inflight_metadata:
        journal.inflight_metadata[key] = {k:row.get(k) for k in
            ("http_status","outcome","usage","response_status","incomplete_reason","response_id","response_model")}


def bind_config(config):
    if _ACTIVE.get() is not None:
        _ACTIVE.get().bind(config)


async def invoke(messages, model, config, send):
    journal = _ACTIVE.get()
    if journal is None:
        return await send()
    return await journal.invoke(messages,model,config,send)


@asynccontextmanager
async def experiment(directory, args):
    if getattr(args,"provider","ollama")!="sub2api" or args.dataset not in ("ASAP2", "JP_GLOBAL1"):
        yield
        return
    journal = Journal(Path(directory)/POLICY["database"])
    token = _ACTIVE.set(journal)
    scope_token = _SCOPE.set({"run_id":args.run_id})
    try:
        yield
    finally:
        # Let already dispatched requests commit even if another concurrent branch failed.
        pending = [task for task in journal.tasks if task is not asyncio.current_task()]
        if pending:
            await asyncio.shield(asyncio.gather(*pending,return_exceptions=True))
        _SCOPE.reset(scope_token)
        _ACTIVE.reset(token)
        journal.close()
