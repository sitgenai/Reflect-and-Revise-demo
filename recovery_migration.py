"""Explicit one-time upgrade of a stopped GPT run; never calls a model."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
from datetime import datetime, timezone

import checkpoint
import request_journal


def sha(path):
    path = Path(path)
    # A zero-byte file has a unique digest; Windows may deny a second reader
    # while this process holds the writer's one-byte region lock.
    if path.name == ".writer.lock" and path.stat().st_size == 0:
        return hashlib.sha256(b"").hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StripJournalAnnotations(ast.NodeTransformer):
    """Remove only the documented inert identity annotations for comparison."""
    def visit_Call(self, node):
        node = self.generic_visit(node)
        if (isinstance(node.func, ast.Call) and isinstance(node.func.func, ast.Attribute)
            and isinstance(node.func.func.value, ast.Name) and node.func.func.value.id=="request_journal"
            and node.func.func.attr=="label"):
            if len(node.func.args)!=1 or not isinstance(node.func.args[0],ast.Name) or node.func.args[0].id not in ("score_rubric","get_llm_response_async"):
                raise ValueError("Unexpected label annotation")
            node.func = node.func.args[0]
        return node

    def visit_Assign(self, node):
        value = node.value
        if (isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute)
            and isinstance(value.func.value,ast.Name) and value.func.value.id=="request_journal"
            and value.func.attr=="scoring_sender"):
            if ast.dump(node.targets[0]) != ast.dump(ast.Name(id="send",ctx=ast.Store())):
                raise ValueError("Unexpected sender annotation")
            return None
        return self.generic_visit(node)

    def visit_Expr(self,node):
        value=node.value
        if (isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute)
            and isinstance(value.func.value,ast.Name) and value.func.value.id=="request_journal"
            and value.func.attr=="bind_config"):
            return None
        return self.generic_visit(node)

    def visit_AsyncWith(self,node):
        node=self.generic_visit(node)
        if len(node.items)==1:
            expr=node.items[0].context_expr
            if (isinstance(expr,ast.Call) and isinstance(expr.func,ast.Attribute)
                and isinstance(expr.func.value,ast.Name) and expr.func.value.id=="request_journal"
                and expr.func.attr=="experiment"):
                return node.body
        return node

    def visit_comprehension(self,node):
        node=self.generic_visit(node)
        if (isinstance(node.target,ast.Tuple) and
            [x.id for x in node.target.elts if isinstance(x,ast.Name)]==["candidate_position","candidate"]
            and isinstance(node.iter,ast.Call) and isinstance(node.iter.func,ast.Name)
            and node.iter.func.id=="enumerate" and len(node.iter.args)==1
            and isinstance(node.iter.args[0],ast.Name) and node.iter.args[0].id=="rubric_candidates"):
            node.target=node.target.elts[1]
            node.iter=node.iter.args[0]
        return node


def protected_functions(source):
    tree=StripJournalAnnotations().visit(ast.parse(source))
    return {node.name:ast.dump(node,include_attributes=False) for node in tree.body
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))}


def verify_algorithm(old_root, current_root):
    old_root,current_root=Path(old_root),Path(current_root)
    if protected_functions((old_root/"inference.py").read_text(encoding="utf-8")) != protected_functions((current_root/"inference.py").read_text(encoding="utf-8")):
        raise ValueError("Inference computation changed beyond permitted annotations")
    for name in ("agent_prompts.py","rubric_prompts.py","utils.py","reliability.py"):
        if (old_root/name).read_bytes() != (current_root/name).read_bytes():
            raise ValueError("Protected source changed: "+name)


def migrate(run, root):
    run,root=Path(run).resolve(),Path(root).resolve()
    if root not in run.parents:
        raise ValueError("Run must be inside project")
    snapshot=run/"recovery_migration_v1"
    audit_path=snapshot/"migration.json"
    if audit_path.exists():
        raise FileExistsError("Migration already recorded; do not repeat")
    if (run/"requests.sqlite3").exists():
        raise FileExistsError("Refuse migration with existing request database")
    if (run/"checkpoint.json").read_bytes() != (snapshot/"state/checkpoint.json").read_bytes():
        raise ValueError("Checkpoint changed since stopped-run snapshot")
    old=json.loads((run/"checkpoint.json").read_text(encoding="utf-8"))
    if old["schema"]!=1 or old["config"]["arguments"].get("provider")!="sub2api":
        raise ValueError("Only legacy sub2api schema 1 is migratable")
    if old["phase_status"] not in ("scored","no_candidates"):
        raise ValueError("Requires a completed round boundary")
    checkpoint.load(run,old["config"],random.Random())
    for name,value in old["config"]["code_sha256"].items():
        content=(snapshot/"source"/name).read_text(encoding="utf-8")
        if hashlib.sha256(content.encode()).hexdigest()!=value:
            raise ValueError("Old source fingerprint mismatch: "+name)
    verify_algorithm(snapshot/"source",root)
    # Refuse silent changes to provider runtime or fixed experimental settings.
    config=checkpoint.enrich_config(copy.deepcopy(old["config"]),
        old["config"]["execution"]["batch_size"],old["config"]["execution"]["concurrency"])
    for key in old["config"]:
        if key not in ("code_sha256","git_head") and old["config"][key]!=config[key]:
            raise ValueError("Migration changed prior configuration: "+key)
    new=copy.deepcopy(old)
    new["schema"]=2
    new["config"]=config
    # Verify all snapshot evidence before moving any incomplete directory.
    evidence=json.loads((snapshot/"evidence_manifest.json").read_text(encoding="utf-8"))
    for item in evidence:
        path=run/item["path"]
        if sha(path)!=item["sha256"] or path.stat().st_size!=item["bytes"]:
            raise ValueError("Evidence changed: "+item["path"])
    moved=[]
    for directory in sorted(run.glob("round_[0-9][0-9][0-9]")):
        if int(directory.name[6:]) >= old["next_round"]:
            target=run/"incomplete"/(directory.name+"-legacy-before-request-journal")
            if target.exists():
                raise FileExistsError(target)
            moved.append({"from":directory.relative_to(run).as_posix(),"to":target.relative_to(run).as_posix()})
    preparation=dict(status="prepared",old_checkpoint_sha256=sha(run/"checkpoint.json"),
        old_code_sha256=old["config"]["code_sha256"],new_code_sha256=config["code_sha256"],
        next_round=old["next_round"],moves=moved,
        migration_tool_sha256=sha(Path(__file__)),utc=datetime.now(timezone.utc).isoformat())
    checkpoint.atomic_write(snapshot/"migration-prepared.json",json.dumps(preparation,indent=2,ensure_ascii=False))
    for item in moved:
        source,target=run/item["from"],run/item["to"]
        if run not in source.resolve().parents or run not in target.resolve().parents:
            raise ValueError("Archive target escaped run")
        target.parent.mkdir(exist_ok=True)
        source.rename(target)
    # Every old evidence file must still exist byte-identically after relocation.
    for item in evidence:
        relative=item["path"]
        for move in moved:
            if relative.startswith(move["from"]+"/"):
                relative=move["to"]+relative[len(move["from"]):]
        if sha(run/relative)!=item["sha256"]:
            raise ValueError("Post-archive evidence mismatch")
    journal=request_journal.Journal(run/"requests.sqlite3")
    try:
        journal.bind(config)
    finally:
        journal.close()
    checkpoint.atomic_write(snapshot/"checkpoint-v2.json",json.dumps(new,indent=2,ensure_ascii=False,allow_nan=False))
    # Original checkpoint/config remain in snapshot/state. Current state is an explicit new version.
    checkpoint.atomic_write(run/"checkpoint.json",json.dumps(new,indent=2,ensure_ascii=False,allow_nan=False))
    checkpoint.atomic_write(run/"run_config.json",json.dumps(config,indent=2,ensure_ascii=False,allow_nan=False))
    verified=checkpoint.load(run,config,random.Random())
    for key in ("next_round","top_k","best_rubric","best_qwk","random_state","phase_status"):
        if verified[key]!=old[key]:
            raise ValueError("Migration altered algorithm state")
    preparation.update(status="completed",new_checkpoint_sha256=sha(run/"checkpoint.json"),
                       verified_old_evidence_files=len(evidence))
    checkpoint.atomic_write(audit_path,json.dumps(preparation,indent=2,ensure_ascii=False))
    return preparation


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    # Separate process inspection; no credentials or model calls.
    command="Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python.*exe$' -and $_.CommandLine -like '*inference.py*'} | Select-Object -ExpandProperty ProcessId"
    active=subprocess.check_output(["powershell","-NoProfile","-Command",command],text=True).strip()
    if active:
        raise SystemExit("Refuse migration while any inference.py process is active")
    with checkpoint.exclusive_writer(Path(args.run).resolve()):
        print(json.dumps(migrate(args.run,root),ensure_ascii=False,indent=2))
