"""Read-only local experiment display. Never imports a model client or writes run state."""
from contextlib import closing
import argparse,ctypes,json,sqlite3,time
from datetime import datetime,timezone,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CONTROL=ROOT/"experiments/gpt-5p6-luna/preflight/jp-global1-control-20261206-01"
RUN=ROOT/"experiments/gpt-5p6-luna/optimization/jp-global1-sub2api-20261206-01"
JST=timezone(timedelta(hours=9))
class Transport:
 def __init__(self):
  self.offset=0;self.partial=b"";self.count=0;self.total={"input_tokens":0,"output_tokens":0,"cached_tokens":0};self.last={};self.calls={"scoring":0,"revision":0};self.duration={"scoring":0.0,"revision":0.0}
 def update(self):
  path=RUN/"transport.jsonl"
  if not path.exists():return
  with path.open("rb") as f:
   if path.stat().st_size<self.offset:self.__init__()
   f.seek(self.offset);data=f.read();self.offset=f.tell()
  lines=(self.partial+data).split(b"\n");self.partial=lines.pop()
  for line in lines:
   if not line.strip():continue
   row=json.loads(line);self.count+=1;usage=row.get("usage")or{}
   for name in ("input_tokens","output_tokens"):self.total[name]+=usage.get(name,0)
   self.total["cached_tokens"]+=(usage.get("input_tokens_details")or{}).get("cached_tokens",0)
   purpose="revision" if (row.get("parameter_adaptation",{}).get("original_parameters",{}).get("max_tokens")==2048) else "scoring"
   if row.get("http_status")==200 and row.get("outcome")=="success" and isinstance(row.get("elapsed_s"),(int,float)):
    self.calls[purpose]+=1;self.duration[purpose]+=row["elapsed_s"]
   self.last={k:row.get(k) for k in ("http_status","outcome","response_status","incomplete_reason","response_model","elapsed_s")}
def load(path,default=None):
 return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default
def alive(pid):
 if not pid:return False
 kernel=ctypes.WinDLL("kernel32",use_last_error=True)
 kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32];kernel.OpenProcess.restype=ctypes.c_void_p
 kernel.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint32)]
 kernel.CloseHandle.argtypes=[ctypes.c_void_p]
 handle=kernel.OpenProcess(0x1000,False,int(pid))
 if not handle:return False
 try:
  code=ctypes.c_uint32()
  return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code)) and code.value==259)
 finally:kernel.CloseHandle(handle)
def date(value):
 return datetime.fromisoformat(value).astimezone(JST) if value else None
def metric():
 folders=sorted((f for f in RUN.glob("round_*") if (f/"metrics.json").exists()),reverse=True)
 if not folders:return {}
 row=load(folders[0]/"metrics.json",{})
 return dict(round=row.get("round"),qwk=row.get("current_best_qwk"),mae=row.get("current_best_mae"),valid_n=row.get("valid_n"))

def progress(transport,status):
 # Nominal first-format logical requests, not paid network attempts or replay counts.
 counts={"scoring":0,"revision":0};errors=0;failed_attempts=0
 if (RUN/"requests.sqlite3").exists():
  with closing(sqlite3.connect((RUN/"requests.sqlite3").as_uri()+"?mode=ro",uri=True,timeout=1)) as db:
   for stage,count in db.execute("SELECT json_extract(position,'$.stage'),count(*) FROM requests WHERE state='completed' AND (json_extract(position,'$.format_attempt')=1 OR json_extract(position,'$.stage')='revision') GROUP BY json_extract(position,'$.stage')"):
    counts["revision" if stage=="revision" else "scoring"]+=count
   errors=db.execute("SELECT count(*) FROM requests WHERE state IN ('unknown','rejected')").fetchone()[0]
   failed_attempts=db.execute("SELECT count(*) FROM attempts WHERE state IN ('unknown','rejected')").fetchone()[0]
 score_s=transport.duration["scoring"]/transport.calls["scoring"] if transport.calls["scoring"] else 3.703399275
 revision_s=transport.duration["revision"]/transport.calls["revision"] if transport.calls["revision"] else 21.615476
 nominal=22356
 remaining=max(0,22200-counts["scoring"])*score_s+max(0,156-counts["revision"])*revision_s
 return dict(nominal_total=nominal,nominal_completed=sum(counts.values()),
             percent=100.0 if status=="completed" else min(100.0,100*sum(counts.values())/nominal),
             remaining_seconds=0 if status=="completed" else remaining,
             estimate_basis="nominal 22200 scoring + 156 revision; excludes format retries, idle quota time and skipped candidates",
             unresolved_errors=errors,failed_network_attempts=failed_attempts)

def snapshot(transport):
 transport.update()
 process=load(CONTROL/"latest_process.json",{})or{}
 state=load(RUN/"checkpoint.json",{})or{}
 status=process.get("status","not_started");running=status=="running" and alive(process.get("pid"))
 if status=="running" and not running:status="process_missing"
 elif running:status="running"
 saved={};blocked=None;position={}
 if (RUN/"requests.sqlite3").exists():
  with closing(sqlite3.connect((RUN/"requests.sqlite3").as_uri()+"?mode=ro",uri=True,timeout=1)) as db:
   saved=dict(db.execute("SELECT state,count(*) FROM requests GROUP BY state").fetchall())
   row=db.execute("SELECT position,metadata FROM requests WHERE state IN ('unknown','rejected') ORDER BY rowid DESC LIMIT 1").fetchone()
   if row:
    position=json.loads(row[0]);meta=json.loads(row[1]or"{}");details=meta.get("metadata",meta)
    blocked={"http_status":details.get("http_status"),"response_status":details.get("response_status"),
             "reason":details.get("incomplete_reason")or details.get("outcome")or meta.get("error_type")}
   active=db.execute("SELECT position FROM requests WHERE state='pending' ORDER BY rowid DESC LIMIT 1").fetchone()
   if running and active:position=json.loads(active[0])
   elif running and not active:
    last=db.execute("SELECT position FROM requests ORDER BY rowid DESC LIMIT 1").fetchone()
    if last:position=json.loads(last[0])
 begin=date(process.get("started_UTC"));end=date(process.get("ended_UTC"))
 elapsed=((datetime.now(JST) if running else end)-begin).total_seconds() if begin and (running or end) else None
 total_active=0.0
 for path in CONTROL.glob("process-*.json"):
  history=load(path,{}) or {};a=date(history.get("started_UTC"));b=date(history.get("ended_UTC"))
  if a and b:total_active+=max(0,(b-a).total_seconds())
 if running and elapsed is not None:total_active+=elapsed
 stop=load(CONTROL/"safety_stop.json",{})or{}
 reason=process.get("reason") or (blocked or{}).get("reason") or stop.get("reason") or process.get("error_type")
 if status=="process_missing":reason="Process exited without final status; inspect stderr. Stop time unknown."
 if status=="completed":reason=None
 return {"checked_JST":datetime.now(JST).isoformat(timespec="seconds"),"status":status,
         "started_JST":begin.isoformat(timespec="seconds") if begin else None,
         "stopped_JST":end.isoformat(timespec="seconds") if end else None,"elapsed_seconds":elapsed,"total_active_seconds":total_active,
         "reason":reason,"pid":process.get("pid"),"pid_alive":alive(process.get("pid")),
         "checkpoint_next_round":state.get("next_round"),"best_qwk":state.get("best_qwk"),
         "position":position,"saved":saved,"network_response_records":transport.count,"tokens":transport.total,
         "latest_metric":metric(),"last_request":transport.last,"result_directory":str(RUN),
         "quota":load(CONTROL/"quota_stop.json"),"progress":progress(transport,status)}
def main():
 parser=argparse.ArgumentParser();parser.add_argument("--once",action="store_true");args=parser.parse_args()
 transport=Transport()
 while True:
  try:row=snapshot(transport)
  except Exception as error:row={"status":"monitor_read_error","error_type":type(error).__name__}
  print(json.dumps(row,ensure_ascii=True,allow_nan=False),flush=True)
  if args.once:break
  time.sleep(5)
if __name__=="__main__":main()
