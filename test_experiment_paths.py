import argparse
import ast
import asyncio
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import evaluate
import experiment_paths as paths
import inference
import reliability


class PathTests(unittest.TestCase):
    def test_model_provider_type_isolation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            with patch.object(paths,"ROOT",root):
                found=set()
                for model in ("qwen2.5:7b","llama3.1:8b","gpt-5.6-sol"):
                    for provider in paths.PROVIDERS:
                        for kind in paths.TYPES:
                            args=argparse.Namespace(model_name=model,provider=provider,model_id=None,
                                run_id=f"asap2-venus-{provider}-20261120-01")
                            found.add(paths.output_path(args,kind))
                self.assertEqual(len(found),24)
                self.assertFalse((root/"experiments").exists())

    def test_invalid_identifiers_and_dates(self):
        for value in ("../escape","ABC","a/b","qwen:7b"):
            with self.assertRaises(ValueError):
                paths.run_path(value,"optimization","run")
        for value in ("venus-ollama-20260230-01","venus-ollama-20261120-00",
                      "../venus-ollama-20261120-01","venus-sub2api-20261120-01"):
            with self.assertRaises(ValueError):
                paths.validate_run_id(value,"ollama")

    def test_benchmark_and_preflight_locations(self):
        preflight=paths.run_path("llama3p1-8b","preflight",paths.LLAMA_HISTORY+"-preflight")
        benchmark=paths.run_path("_multi","benchmark",paths.BENCHMARK_HISTORY)
        self.assertTrue((preflight/"passed.json").is_file())
        self.assertIn("llama3.1:8b",json.loads((benchmark/"metadata.json").read_text(encoding="utf-8"))["models"])
        self.assertFalse(paths.run_path("llama3p1-8b","preflight","venus-ollama-20261120-01").exists())

    def test_benchmark_retains_ollama_only_guard(self):
        with self.assertRaisesRegex(ValueError,"Ollama-only"):
            paths.require_local_provider(argparse.Namespace(provider="sub2api"))

    def test_english_prompts_sampler_and_selection_unchanged(self):
        def historic(name):
            return subprocess.check_output(["git","show","af7299d:"+name],cwd=paths.ROOT).decode("utf-8")
        for name in ("rubric_prompts.py", "utils.py"):
            self.assertEqual(historic(name).splitlines(), (paths.ROOT/name).read_text(encoding="utf-8").splitlines())
        def constants(source):
            return {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(source).body
                    if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
        old=constants(historic("agent_prompts.py")); new=constants((paths.ROOT/"agent_prompts.py").read_text(encoding="utf-8"))
        self.assertEqual(old,{k:new[k] for k in old})
        def method(source,name):
            return next(ast.dump(n,include_attributes=False) for n in ast.parse(source).body
                        if isinstance(n,ast.FunctionDef) and n.name==name)
        current=(paths.ROOT/"reliability.py").read_text(encoding="utf-8")
        self.assertEqual(method(historic("reliability.py"),"sample_errors"),method(current,"sample_errors"))
        # Differential regression of the generalized parser/QWK at English defaults.
        ns={};exec(historic("reliability.py"),ns)
        for token in ("1","2","3","4","5","6","0","7","05","5.0","-1",""):
            self.assertEqual(ns["parse_venus_score"]("Rating: "+token),reliability.parse_venus_score("Rating: "+token))
        for pairs in ([(1,3),(3,1),(6,6)],[(1,6),(6,1)],[(1,1)]*10):
            self.assertEqual(ns["venus_qwk"](pairs,len(pairs)),reliability.venus_qwk(pairs,len(pairs)))
        old_source=historic("inference.py"); new_source=(paths.ROOT/"inference.py").read_text(encoding="utf-8")
        class EnglishView(ast.NodeTransformer):
            def visit_If(self,node):
                test=node.test
                if (isinstance(test,ast.Compare) and len(test.ops)==1 and isinstance(test.ops[0],ast.Eq)
                        and isinstance(test.comparators[0],ast.Constant) and test.comparators[0].value=="JP_GLOBAL1"):
                    return [self.visit(n) for n in node.orelse]
                return self.generic_visit(node)
            def visit_Compare(self,node):
                node=self.generic_visit(node)
                if (len(node.ops)==1 and isinstance(node.ops[0],ast.In) and isinstance(node.comparators[0],ast.Tuple)
                        and [getattr(n,"value",None) for n in node.comparators[0].elts]==["ASAP2","JP_GLOBAL1"]):
                    node.ops=[ast.Eq()];node.comparators=[ast.Constant(value="ASAP2")]
                return node
        from recovery_migration import protected_functions
        projected=ast.unparse(ast.fix_missing_locations(EnglishView().visit(ast.parse(new_source))))
        self.assertEqual(protected_functions(old_source)["optimize"],protected_functions(projected)["optimize"])
        # Ranking, acceptance and Monte Carlo seed calculation are protected literally.
        for marker in ("top_k_candidates = sorted(","if best_candidate_qwk >", "derived_seed =", "batch_idx = reliability.sample_errors("):
            extract=lambda text:[line.strip() for line in text.splitlines() if line.strip().startswith(marker)]
            self.assertEqual(extract(old_source),extract(new_source))

    def test_historical_manifests_and_sqlite_readonly(self):
        manifest=json.loads((paths.ROOT/"docs/实验目录迁移校验.json").read_text(encoding="utf-8-sig"))
        for run in manifest["runs"]:
            folder=paths.ROOT/run["new"]
            files={p.relative_to(folder).as_posix():p for p in folder.rglob("*") if p.is_file()}
            self.assertEqual(set(files),{entry["path"] for entry in run["files"]})
            for entry in run["files"]:
                contents=files[entry["path"]].read_bytes()
                self.assertEqual(len(contents),entry["bytes"])
                self.assertEqual(hashlib.sha256(contents).hexdigest(),entry["sha256"])
            empty=sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                         if p.is_dir() and not any(p.iterdir()))
            self.assertEqual(empty, sorted(run["empty_directories"]))
        for model,run in (("qwen2p5-7b",paths.QWEN_HISTORY),("llama3p1-8b",paths.LLAMA_HISTORY)):
            folder=paths.run_path(model,"optimization",run)
            state=json.loads((folder/"checkpoint.json").read_text(encoding="utf-8"))
            config=json.loads((folder/"run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(state["next_round"],6)
            self.assertEqual(state["config"],config)
            self.assertEqual(state["best_rubric"],(folder/"best_rubric.txt").read_text(encoding="utf-8"))
        db=paths.run_path("llama3p1-8b","optimization",paths.LLAMA_HISTORY)/"requests.sqlite3"
        with sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True) as connection:
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0],"ok")
            self.assertGreater(connection.execute("SELECT count(*) FROM responses").fetchone()[0],0)


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_optimizer_save_and_evaluation_source(self):
        runtime={"model":"qwen2.5:7b","digest":"mock","ollama_version":"mock"}
        data=[{"essay_id":str(i),"essay_prompt":"","response":f"Essay {i}","answer":i} for i in (1,2,3,4)]
        async def score(messages,**kwargs):
            return [f"Rationale: Evidence\nRating: {i}" for i in (1,2,3,4)][:len(messages)]
        args=argparse.Namespace(dataset="ASAP2",model_name="qwen2.5:7b",model_id="qwen2p5-7b",
            provider="ollama",run_id="venus-ollama-20261120-01",trial="test",seed_prompt="expert",
            optimize_method="base",with_rationale="True",train_size=4,iteration=1,top_k=1,
            monte_carlo_runs=1,batch_sizes=[2],sampling="original",api_params=None,resume=False)
        with tempfile.TemporaryDirectory() as temporary, \
             patch.object(paths,"ROOT",Path(temporary)), \
             patch.object(inference,"prepare_dataset",return_value=("", "Test Rubric",data,[],data)), \
             patch.object(evaluate,"prepare_dataset",return_value=("", "Test Rubric",data,[],data)), \
             patch("reliability.ollama_metadata",return_value=runtime), \
             patch.object(inference,"get_llm_responses_batch_async",side_effect=score):
            await inference.main(args)
            folder=paths.output_path(args,"optimization")
            self.assertTrue((folder/"round_000/scoring.jsonl").is_file())
            state=json.loads((folder/"checkpoint.json").read_text())
            self.assertEqual(state["next_round"],2)
            self.assertIn("experiment_paths.py",state["config"]["code_sha256"])
            args.method="zero_shot"; args.test_size=None
            args.optimization_run_id=args.run_id
            args.run_id="venus-ollama-20261120-02"
            heldout=[dict(essay_id=f"heldout-{i}",essay_prompt="",response=f"Heldout {i}",answer=i%4+1) for i in range(302)]
            training=[dict(essay_id=f"train-{i}",essay_prompt="",response=f"Train {i}",answer=i%4+1) for i in range(100)]
            with patch.object(inference,"prepare_dataset",return_value=("","Test Rubric",training,[],heldout)):
                await evaluate.main(args)
            output=paths.output_path(args,"evaluation")
            self.assertEqual((output/"rubric.txt").read_text(),state["best_rubric"])
            config=json.loads((output/"run_config.json").read_text())
            self.assertEqual(config["source_rubric_sha256"],reliability.rubric_version("Test Rubric"))
            self.assertTrue((output/"scoring.jsonl").is_file())
            with patch.object(inference,"prepare_dataset",return_value=("","Test Rubric",training,[],heldout)):
                with self.assertRaises(FileExistsError):
                    await evaluate.main(args)
