"""Fixed four-group evaluation runner and read-only monitoring; never auto-retries."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import time
from datetime import datetime, timezone

import checkpoint
import evaluate
import experiment_paths
import independent_evaluation as ie
import reliability

SUITE_ID = 'luna-independent-sub2api-20261214-01'
GROUPS = (
 ('ASAP2', 'initial', 'asap2-venus', 'asap2-venus-sub2api-20261129-01', 302,
  '629a38efaed3d96a9ab42000789a8ae2870deb1b7afd1231539049a89e1ff54a'),
 ('ASAP2', 'best', 'asap2-venus', 'asap2-venus-sub2api-20261129-01', 302,
  '873d8f2d1ab63f686306c132e7361a326923067582680f1de4d58c38507b28a6'),
 ('JP_GLOBAL1', 'initial', 'jp-global1', 'jp-global1-sub2api-20261206-01', 228,
  'a17f3e9b7cf25a85d182e6de6b176fd5100c7209128ce45221215bca6a5261aa'),
 ('JP_GLOBAL1', 'best', 'jp-global1', 'jp-global1-sub2api-20261206-01', 228,
  '39d7f47945ac49e59c90e9fa5d53446d7273a7ee1b30dfdeba4ddfbe781b1a52'),
)


def control():
    return experiment_paths.ROOT/'experiments/gpt-5p6-luna/preflight'/SUITE_ID


def arguments(group, resume=False):
    dataset, variant, name, source, _, _ = group
    return argparse.Namespace(provider='sub2api', model_name='gpt-5.6-luna', model_id='gpt-5p6-luna',
        run_id=f'{name}-{variant}-sub2api-20261214-01', optimization_run_id=source,
        dataset=dataset, seed_prompt='expert', optimize_method='no_optimize' if variant=='initial' else 'base',
        method='zero_shot', api_params=None, test_size=None, few_shot_num=4, with_rationale='True',
        train_size=100, iteration=5, top_k=3, monte_carlo_runs=4, batch_sizes=[4,8,12],
        trial='0', resume=resume)


def prepared(group, resume=False):
    args=arguments(group, resume)
    config, prompt, rubric, test=ie.plan(args)
    if len(test)!=group[4] or ie.digest(rubric)!=group[5]:
        raise ValueError('Fixed evaluation source rubric/count mismatch')
    return args,config,test


def now():
    return datetime.now(timezone.utc).isoformat()


async def run(resume=False):
    if (os.environ.get('SUB2API_BASE_URL') != 'http://127.0.0.1:8080/v1'
        or os.environ.get('SUB2API_PROFILE') != 'codex_oauth'
        or os.environ.get('SUB2API_HTTP_RETRIES') != '0'
        or (evaluate.ASYNC_BATCH_SIZE, evaluate.ASYNC_CONCURRENCY) != (4,1)):
        raise ValueError('Fixed independent evaluation runtime settings mismatch')
    directory=control()
    if not resume:
        directory.mkdir(parents=True,exist_ok=False)
    elif not directory.is_dir():
        raise ValueError('Suite does not exist; use initial launch')
    with checkpoint.exclusive_writer(directory):
        state=dict(status='running',pid=os.getpid(),started_UTC=now(),group=None,total_n=1060)
        try:
            # Validate every group and any existing completion before issuing the first request.
            for group in GROUPS:
                args,cfg,test=prepared(group,resume)
                target=experiment_paths.output_path(args,'evaluation')
                if target.exists():
                    if not resume:raise ValueError('Existing evaluation directory; explicit resume required')
                    ie.same_config(ie.load(target/'run_config.json'),cfg)
                    ie.completed(target,cfg,test)
            guard=ie.digest(Path(__file__).read_text(encoding='utf-8'))
            manifest=directory/'suite_config.json'
            if manifest.exists():
                if ie.load(manifest)!=json.loads(json.dumps(dict(suite_sha256=guard,groups=GROUPS))):
                    raise ValueError('Suite version mismatch')
            else:ie.save(manifest,dict(suite_sha256=guard,groups=GROUPS))
            for index,group in enumerate(GROUPS):
                args,cfg,test=prepared(group,resume)
                target=experiment_paths.output_path(args,'evaluation')
                if target.exists() and ie.completed(target,cfg,test):
                    continue
                state.update(group=index+1,group_name=args.run_id)
                ie.save(directory/'status.json',state)
                args.resume=target.exists()
                await evaluate.main(args)
                if not ie.completed(target,cfg,test):
                    raise ValueError('Evaluation group is not complete; refusing next group')
            state.update(status='completed',ended_UTC=now(),completed_n=1060)
        except BaseException as error:
            import llm_provider
            state.update(status='stopped',ended_UTC=now(),error_type=type(error).__name__,
                reason=str(error) if isinstance(error,llm_provider.ProviderError) else 'Local validation/runtime failure; inspect offline, no automatic retry')
            ie.save(directory/'status.json',state)
            raise
        ie.save(directory/'status.json',state)


def snapshot():
    directory=control()
    state=ie.load(directory/'status.json') if (directory/'status.json').exists() else dict(status='not_started')
    total=0;errors=0;unknown=0;tokens=dict(input=0,cached=0,output=0);groups=[]
    for group in GROUPS:
        args=arguments(group);target=experiment_paths.output_path(args,'evaluation')
        valid={};db=target/'requests.sqlite3'
        if db.exists():
            connection=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True,timeout=.5)
            try:
                for position,response,status in connection.execute('SELECT position,response,state FROM requests'):
                    if status=='unknown':unknown+=1
                    if status=='completed':
                        pos=json.loads(position)
                        score,status=reliability.parse_venus_score(response,(1,6) if group[0]=='ASAP2' else (1,5))
                        if score is not None:valid[pos['essay_id']]=score
                for status,detail in connection.execute('SELECT state,detail FROM attempts'):
                    if status not in ('completed','pending'):errors+=1
                    info=json.loads(detail or '{}');usage=info.get('metadata',info).get('usage') or {}
                    tokens['input']+=usage.get('input_tokens',0)
                    tokens['cached']+=usage.get('input_tokens_details',{}).get('cached_tokens',0)
                    tokens['output']+=usage.get('output_tokens',0)
            finally:connection.close()
        total+=len(valid)
        groups.append(dict(name=args.run_id,valid_n=len(valid),total_n=group[4],
            completion_marker=(target/'completion.json').exists()))
    state.update(valid_n=total,total_n=1060,percent=100*total/1060,errors=errors,unknown=unknown,tokens=tokens,groups=groups)
    if state.get('started_UTC'):
        end=datetime.fromisoformat(state['ended_UTC']) if state.get('ended_UTC') else datetime.now(timezone.utc)
        state['elapsed_seconds']=(end-datetime.fromisoformat(state['started_UTC'])).total_seconds()
    if state.get('status')=='running':
        # On Windows OpenProcess distinguishes stale metadata after reboot without touching the process.
        if os.name=='nt':
            import ctypes
            from ctypes import wintypes
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.OpenProcess.restype=wintypes.HANDLE
            handle=kernel.OpenProcess(0x1000,False,state['pid'])
            if handle:kernel.CloseHandle(wintypes.HANDLE(handle))
            else:state.update(status='process_missing',reason='Process absent; stop time unknown; no automatic recovery')
    return state


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--monitor',action='store_true')
    args=parser.parse_args()
    if args.monitor:
        while True:
            try:print(json.dumps(snapshot(),ensure_ascii=False),flush=True)
            except Exception as error:print(json.dumps(dict(status='monitor_read_error',error_type=type(error).__name__)),flush=True)
            time.sleep(5)
    else:asyncio.run(run(args.resume))
