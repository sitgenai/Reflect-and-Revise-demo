"""Explicit opt-in real preflight, never run by offline tests. Maximum 5 calls."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import checkpoint
import experiment_paths
import inference
import japanese_dataset as jp
import llm_provider
import reliability
import request_journal

@llm_provider.provider_entry
async def main(args):
    if os.getenv("SUB2API_HTTP_RETRIES") != "0":
        raise ValueError("Set SUB2API_HTTP_RETRIES=0 before preflight")
    if os.getenv("ASYNC_CONCURRENCY") != "1" or os.getenv("ASYNC_BATCH_SIZE") != "4":
        raise ValueError("Preflight requires concurrency=1 and batch size=4")
    prompt,rubric,train,_,_=inference.prepare_dataset(args.dataset)
    folder=experiment_paths.output_path(args,"preflight")
    folder.mkdir(parents=True,exist_ok=False)
    llm_provider.set_log_directory(folder)
    with patch.object(reliability,"MAX_SCORING_ATTEMPTS",1):
        config=checkpoint.enrich_config(reliability.run_config(args),4,1)
        config["experiment"]["type"] = "preflight"
        reliability.write_config(folder,config)
        started=time.monotonic()
        async with request_journal.experiment(folder,args):
            request_journal.bind_config(config)
            with request_journal.scope(round=0,stage="baseline"):
                responses,_,_=await inference.evaluate_on_rubric(args.model_name,reliability.SCORING_PARAMS.copy(),train[:4],rubric,prompt,args.dataset,log_path=str(folder/"scoring.jsonl"))
            if any(inference.parse_rating(r,args.dataset) is None for r in responses):
                raise ValueError("Preflight scoring parse failed; no revision sent")
            examples=inference.make_examples_for_rubric_evolution(responses,train[:4],args.dataset,True)
            text=("対象は日本語作文の設問に対する理解力のみです。点数は1～5の整数とし、他の評価次元を追加しないでください。\n"
                +"Essay Prompt:\n"+jp.QUESTION+"\n\n"+inference.PROMPT_FOR_EVOLUTION_WITH_RATIONALE.format(current_rubric=rubric,examples="\n\n".join(examples)))
            with request_journal.scope(round=1,stage="revision",mc=0,parent_position=0,batch_size=4,sampled_essay_ids=[r["essay_id"] for r in train[:4]]):
                raw=await inference.get_llm_response_async([dict(role="user",content=text)],args.model_name,reliability.REVISION_PARAMS.copy())
            checkpoint.atomic_write(folder/"revision_raw.txt",raw)
            revised=inference.parse_new_rubric(raw)
            if revised is None:raise ValueError("Preflight revision parse failed")
            checkpoint.atomic_write(folder/"revised_rubric.txt",revised)
        report=dict(status="passed",generation_requests=5,elapsed_s=time.monotonic()-started,
            human_scores=[r["answer"] for r in train[:4]],predicted_scores=[inference.parse_rating(r,args.dataset) for r in responses],
            note="Format compatibility check only: four fixed training essays, including correct predictions, are used as revision examples; this is not formal error sampling.")
        checkpoint.atomic_write(folder/"report.json",json.dumps(report,ensure_ascii=False,indent=2))
        print(json.dumps(report,ensure_ascii=False,indent=2));print(folder)

if __name__ == "__main__":
    parser=argparse.ArgumentParser();experiment_paths.add_arguments(parser)
    parser.add_argument("--model_name",default="gpt-5.6-luna")
    args=parser.parse_args()
    args.dataset="JP_GLOBAL1";args.trial=args.run_id;args.seed_prompt="expert"
    args.iteration=0;args.train_size=100;args.top_k=3;args.monte_carlo_runs=4;args.batch_sizes=[4,8,12]
    args.optimize_method="base";args.with_rationale=True;args.sampling="original";args.api_params=None
    asyncio.run(main(args))
