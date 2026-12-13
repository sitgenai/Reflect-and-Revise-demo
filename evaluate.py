import checkpoint
from pathlib import Path
import llm_provider
import experiment_paths
import reliability
from inference import prepare_dataset, evaluate_on_rubric, ASYNC_BATCH_SIZE, ASYNC_CONCURRENCY, get_llm_responses_batch_async, calculate_accuracy, calculate_qwk_for_batch, quality_to_desired_rating
import json
import asyncio
import re
import os

FEW_SHOT_EVALUATION_PROMPT = '''You are a rater for writing responses on a high-stakes English language exam for second language learners. You will be provided with a prompt and the test-taker's response. Your rating should be based on the rubric below, following the specified format.

Rubric:
{rubric}

Examples:
{examples}

Here is a new essay to rate.
# Essay Prompt
"""{essay_prompt}"""
# Response
"""{response}"""
# Output format:
Rating: [<<<Your rating here.>>>]'''

FEW_SHOT_EXAMPLE_FORMAT = '''
Essay Prompt:
"""{essay_prompt}"""

Student's essay:
"""{response}"""

Rating: {rating}'''

def make_examples_for_few_shot_evolution(batch, dataset='ets'):
    examples = []
    for i, data in enumerate(batch):
        examples.append(FEW_SHOT_EXAMPLE_FORMAT.format(
            essay_prompt=data["essay_prompt"],
            response=data["response"],
            rating=quality_to_desired_rating(data["answer"], dataset)
        ))
    return examples

def build_inference_run_name(args, include_sampling=True):
    base_name = f'{args.optimize_method.split("_")[0]}_{args.seed_prompt}_{args.with_rationale}_train{args.train_size}_iteration{args.iteration}_top{args.top_k}'
    if not include_sampling:
        return base_name
    batch_sizes_tag = "-".join(map(str, args.batch_sizes))
    return f'{base_name}_bs{batch_sizes_tag}_mc{args.monte_carlo_runs}'

async def evaluate_on_rubric_few_shot(model_name, params, batch, rubric, evaluation_prompt, examples, dataset):
    for data in batch:
        prompt_for_llm = evaluation_prompt.format(
            essay_prompt=data["essay_prompt"],
            response=data["response"],
            rubric=rubric,
            examples=examples
        )
        data['messages'] = [{"role": "user", "content": prompt_for_llm}]
    batch_responses = []
    for i in range(0, len(batch), ASYNC_BATCH_SIZE):
        sub_batch = batch[i:i + ASYNC_BATCH_SIZE]
        responses = await get_llm_responses_batch_async(
            [data['messages'] for data in sub_batch],
            model_name,
            params,
        )
        batch_responses.extend(responses)
    accuracy = calculate_accuracy(batch_responses, batch, dataset)
    qwk = calculate_qwk_for_batch(batch_responses, batch, dataset)
    return batch_responses, accuracy, qwk


def return_inference_rubric_path(args, model_name):
    path = experiment_paths.source_optimization(args) / "best_rubric.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


@llm_provider.provider_entry
async def main(args):
    experiment_paths.validate_provider(args)
    if args.dataset in ('ASAP2', 'JP_GLOBAL1'):
        from independent_evaluation import run
        return await run(args, evaluate_on_rubric)
    evaluation_prompt, current_rubric, train_data, _, test_data = prepare_dataset(args.dataset, args.seed_prompt)
    if args.test_size is not None:
        test_data = test_data[:args.test_size]
    if args.optimize_method != 'no_optimize':
        current_rubric = Path(return_inference_rubric_path(args, args.model_name)).read_text(encoding='utf-8')
    examples = ''
    if 'few_shot' in args.method:
        evaluation_prompt = FEW_SHOT_EVALUATION_PROMPT
        examples = '\n'.join(make_examples_for_few_shot_evolution(train_data[:args.few_shot_num], args.dataset))
    params = json.loads(args.api_params or '{"temperature":0.8,"max_tokens":8192}')
    run_name = (f'{args.method}_{build_inference_run_name(args)}' if args.optimize_method != 'no_optimize'
                else f'{args.method}_no_{args.seed_prompt}')
    result_dir = str(experiment_paths.output_path(args, 'evaluation'))
    os.makedirs(result_dir, exist_ok=False)
    llm_provider.set_log_directory(result_dir)
    Path(result_dir, 'rubric.txt').write_text(current_rubric, encoding='utf-8')
    params['user'] = f'eval_{args.dataset}_{args.model_name.replace("/", "_")}_{run_name}'
    if 'few_shot' in args.method:
        responses, accuracy, qwk = await evaluate_on_rubric_few_shot(args.model_name, params,
            test_data, current_rubric, evaluation_prompt, examples, args.dataset)
    else:
        responses, accuracy, qwk = await evaluate_on_rubric(args.model_name, params,
            test_data, current_rubric, evaluation_prompt, args.dataset)
    with Path(result_dir, 'results.jsonl').open('w', encoding='utf-8') as output:
        for response, essay in zip(responses, test_data):
            output.write(json.dumps(dict(essay_prompt=essay['essay_prompt'], essay_response=essay['response'],
                annotated_score=essay['answer'], model_response=response))+'\n')
    Path(result_dir, 'accuracy.txt').write_text(str(accuracy), encoding='utf-8')
    Path(result_dir, 'qwk.txt').write_text(str(qwk), encoding='utf-8')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()

    def positive_int(value):
        ivalue = int(value)
        if ivalue <= 0:
            raise argparse.ArgumentTypeError(f"Expected a positive integer, got: {value}")
        return ivalue

    experiment_paths.add_arguments(parser, evaluation=True)
    parser.add_argument('--method', type=str, default='zero_shot', choices=['zero_shot','few_shot'])
    parser.add_argument('--optimize_method', type=str, default='base', choices=['base', 'optimize_with_few_shot', 'no_optimize'])
    parser.add_argument('--trial', type=str, default='0')

    parser.add_argument('--seed_prompt', type=str, choices=['simplest', 'simple', 'expert', 'self'], default='expert')
    parser.add_argument('--model_name', type=str, default=reliability.MODEL)
    parser.add_argument('--dataset', type=str, default='asap_1', choices=['ets', 'ets3', 'asap_1', 'asap_2', 'asap_3', 'asap_4', 'asap_5', 'asap_6', 'asap_7', 'asap_8', 'ASAP2', 'JP_GLOBAL1'])
    parser.add_argument('--api_params', type=str, default=None)
    parser.add_argument('--test_size', type=positive_int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--few_shot_num', type=int, default=4)
    parser.add_argument('--with_rationale', type=str, default='True', choices=['True', 'False'])
    parser.add_argument('--iteration', type=int, default=10)
    parser.add_argument('--top_k', type=int, default=3)
    parser.add_argument('--train_size', type=int, default=100)
    parser.add_argument('--batch_sizes', type=positive_int, nargs='+', default=[4, 8, 12])
    parser.add_argument('--monte_carlo_runs', type=positive_int, default=1)
    args = parser.parse_args()
    asyncio.run(main(args))
