"""Standalone launch safety checks; research source and prompts are unchanged."""
import argparse, asyncio, hashlib, json, os, re, sqlite3, sys, time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/"experiments/gpt-5p6-luna/preflight/jp-global1-control-20261206-01"
sys.path.insert(0,str(ROOT))
import aiohttp, requests
import checkpoint, inference, llm_provider as provider, request_journal as journal, reliability
from japanese_dataset import prepare_dataset

MODEL="gpt-5.6-luna"
RUN_ID="jp-global1-sub2api-20261206-01"
RESULT=ROOT/"experiments/gpt-5p6-luna/optimization"/RUN_ID
class SafetyStop(RuntimeError): pass

def stamp(): return datetime.now(timezone.utc).isoformat()
def save(path,data):
    checkpoint.atomic_write(path,json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))

async def observe_http(session,context,params):
    response=params.response
    if response.status!=429: return
    allowed=("retry-after","x-ratelimit-reset","x-ratelimit-reset-requests",
             "x-ratelimit-reset-tokens","x-codex-primary-reset-at","x-codex-secondary-reset-at")
    reset={name:response.headers[name] for name in allowed if name in response.headers
           and len(response.headers[name])<=160
           and re.fullmatch(r"[0-9A-Za-z:., +TZ/_-]+",response.headers[name])}
    fields={}
    try:
        body=await response.json(content_type=None)
        error=body.get("error",{}) if isinstance(body,dict) else {}
        if isinstance(error,dict):
            for name in ("resets_at","reset_at","resets_in_seconds","retry_after","retry_after_seconds"):
                value=error.get(name)
                if isinstance(value,(int,float)) and not isinstance(value,bool): fields[name]=value
    except (ValueError,aiohttp.ClientError,asyncio.TimeoutError): pass
    save(CONTROL/"quota_stop.json",dict(observed_UTC=stamp(),http_status=429,
        reset_headers=reset,numeric_reset_fields=fields,
        reset_time_status="reported_values_require_interpretation" if reset or fields else "not_exposed_unknown",
        note="Retry-After is a retry hint, not proof of Plus quota reset. No automatic waiting or retry."))

@contextmanager
def safety(directory,first_id,human_score,with_http_trace=True):
    directory=Path(directory)
    original_invoke=journal.Journal.invoke
    original_enrich=checkpoint.enrich_config
    original_session=aiohttp.ClientSession
    wrapper_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def enrich(*args,**kwargs):
        config=original_enrich(*args,**kwargs)
        config["launch_safety"]={"version":1,"sha256":wrapper_hash,"expected_response_model":MODEL,
                                "first_score_must_parse":True,"stop_after_format_attempts":reliability.MAX_SCORING_ATTEMPTS}
        return config

    async def invoke(self,messages,model,config,send):
        response=await original_invoke(self,messages,model,config,send)
        position=dict(journal._SCOPE.get())
        key=journal.canonical(position)
        row=self.db.execute("SELECT state,response,response_sha256,metadata FROM requests WHERE logical_key=?",(key,)).fetchone()
        try:
            if not row or row[0]!="completed" or row[1]!=response or hashlib.sha256(response.encode()).hexdigest()!=row[2]:
                raise SafetyStop("persisted_response_verification_failed")
            meta=json.loads(row[3] or "{}")
            if meta.get("http_status")!=200: raise SafetyStop("unexpected_http_status")
            if meta.get("response_model")!=MODEL: raise SafetyStop("response_model_missing_or_mismatch")
            if meta.get("response_status")!="completed": raise SafetyStop("response_not_completed")
            first=(position.get("round")==0 and position.get("stage")=="baseline"
                   and position.get("training_position")==0 and position.get("essay_id")==first_id)
            score,status=(None,"not_scoring")
            if position.get("stage")!="revision":
                score,status=reliability.parse_venus_score(response, (1,5))
                if status!="ok" and (first or position.get("format_attempt",1)>=reliability.MAX_SCORING_ATTEMPTS):
                    raise SafetyStop("first_score_parse_failed" if first else "score_format_attempts_exhausted")
            if first and not (directory/"first_request.json").exists():
                save(directory/"first_request.json",dict(verified_UTC=stamp(),logical_position=position,
                    response_model=meta["response_model"],http_status=meta["http_status"],
                    response_status=meta["response_status"],usage=meta.get("usage"),
                    response_id=meta.get("response_id"),raw_output=response,predicted_score=score,
                    human_score=human_score,parse_status=status,sqlite_committed_and_checksum_verified=True,
                    note="This is the first formal scoring request, not a separate preflight generation."))
            return response
        except BaseException as error:
            self.abort=error
            save(directory/"safety_stop.json",dict(observed_UTC=stamp(),error_type=type(error).__name__,
                reason=str(error) if isinstance(error,SafetyStop) else "local_persistence_or_guard_failure",
                position=position,response_preserved_in_sqlite=True))
            raise

    def traced_session(*args,**kwargs):
        configs=list(kwargs.pop("trace_configs",[]) or [])
        trace=aiohttp.TraceConfig()
        trace.on_request_end.append(observe_http)
        configs.append(trace);kwargs["trace_configs"]=configs
        return original_session(*args,**kwargs)

    with patch.object(journal.Journal,"invoke",invoke),patch.object(checkpoint,"enrich_config",enrich):
        if with_http_trace:
            with patch.object(aiohttp,"ClientSession",traced_session): yield
        else: yield

def connection_checks():
    if provider.endpoint()!="http://127.0.0.1:8080/v1/responses": raise SafetyStop("unexpected_endpoint")
    if provider.parameter_profile()!="codex_oauth" or provider.retry_limit()!=0: raise SafetyStop("unexpected_profile_or_retries")
    if (inference.ASYNC_CONCURRENCY,inference.ASYNC_BATCH_SIZE)!=(1,4): raise SafetyStop("unexpected_client_concurrency")
    auth=provider.headers()  # Validates inherited Key; never saved or printed.
    rows=[]
    with requests.Session() as session:
        session.trust_env=False
        for url,headers,expected in [
            ("http://127.0.0.1:8080/health",{},200),
            ("http://127.0.0.1:8080/v1/models",{},401),
            ("http://127.0.0.1:8080/v1/models",auth,200)]:
            r=session.get(url,headers=headers,timeout=10,allow_redirects=False)
            rows.append({"endpoint":url,"authenticated":bool(headers),"http_status":r.status_code})
            if r.status_code!=expected: raise SafetyStop("health_or_authentication_check_failed")
            if headers and not any(m.get("id")==MODEL for m in r.json().get("data",[])):
                raise SafetyStop("requested_model_not_listed")
    save(CONTROL/"connection_checks.json",rows)

def run():
    parser=argparse.ArgumentParser();parser.add_argument("--resume",action="store_true");options=parser.parse_args()
    import subprocess
    branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True).strip()
    if branch != "japanese":raise SafetyStop("unexpected_git_branch")
    train,validation,test=prepare_dataset()
    if len(train)!=100 or len(test)!=228 or validation: raise SafetyStop("unexpected_fixed_split")
    if RESULT.exists() and not options.resume: raise SafetyStop("run_directory_exists_use_explicit_resume")
    if options.resume and not (RESULT/"checkpoint.json").is_file(): raise SafetyStop("resume_checkpoint_missing")
    CONTROL.mkdir(parents=True,exist_ok=True)
    connection_checks()
    args=argparse.Namespace(provider="sub2api",model_name=MODEL,model_id="gpt-5p6-luna",run_id=RUN_ID,
        dataset="JP_GLOBAL1",train_size=100,iteration=5,top_k=3,monte_carlo_runs=4,batch_sizes=[4,8,12],
        sampling="original",seed_prompt="expert",optimize_method="base",with_rationale="True",
        trial="0",api_params=None,resume=options.resume)
    meta=dict(pid=os.getpid(),started_UTC=stamp(),resume=options.resume,output_directory=str(RESULT),
              guard_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),status="running")
    suffix="resume" if options.resume else "start"
    history=CONTROL/("process-"+suffix+"-"+str(time.time_ns())+".json")
    save(history,meta);save(CONTROL/"latest_process.json",meta)
    try:
        with safety(CONTROL,train[0]["essay_id"],train[0]["answer"]):
            asyncio.run(inference.main(args))
        meta.update(status="completed",ended_UTC=stamp())
    except BaseException as error:
        meta.update(status="stopped",ended_UTC=stamp(),error_type=type(error).__name__,
                    reason=(str(error) if isinstance(error,(SafetyStop,provider.ProviderError)) else type(error).__name__))
        save(history,meta);save(CONTROL/"latest_process.json",meta)
        print("Stopped safely; inspect latest_process.json, safety_stop.json or quota_stop.json.",flush=True)
        return 1
    save(history,meta);save(CONTROL/"latest_process.json",meta)
    return 0
def main():
    CONTROL.mkdir(parents=True,exist_ok=True)
    with checkpoint.exclusive_writer(CONTROL):
        starting=dict(pid=os.getpid(),started_UTC=stamp(),status="starting",output_directory=str(RESULT))
        save(CONTROL/"latest_process.json",starting)
        try:
            return run()
        except BaseException as error:
            starting.update(status="stopped",ended_UTC=stamp(),error_type=type(error).__name__,
                reason=str(error) if isinstance(error,(SafetyStop,provider.ProviderError)) else type(error).__name__)
            save(CONTROL/"latest_process.json",starting)
            save(CONTROL/("process-startup-failed-"+str(time.time_ns())+".json"),starting)
            raise

if __name__=="__main__":
    try: sys.exit(main())
    except Exception as error:
        print("Startup stopped: "+type(error).__name__+". No credentials printed.",flush=True)
        sys.exit(1)
