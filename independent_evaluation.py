"""Held-out scoring only; optimizer, prompts and score parsing are not changed."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import checkpoint
import experiment_paths
import inference
import llm_provider
import reliability
import request_journal

ROOT = Path(__file__).resolve().parent
ENDPOINT_CHANGE = ('http://192.168.0.4:8080/v1/responses',
                   'http://127.0.0.1:8080/v1/responses')


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    checkpoint.atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def plan(args):
    """Validate source and current scoring conditions before creating any output."""
    if args.method != 'zero_shot' or args.test_size is not None or args.api_params is not None:
        raise ValueError('Pinned evaluation requires full held-out zero-shot scoring')
    prompt, rubric, train, _, test = inference.prepare_dataset(args.dataset, args.seed_prompt)
    expected = 302 if args.dataset == 'ASAP2' else 228
    if len(train) != 100 or len(test) != expected:
        raise ValueError('Pinned train/test counts mismatch')
    if {x['essay_id'] for x in train} & {x['essay_id'] for x in test}:
        raise ValueError('Train/test overlap')
    config = reliability.run_config(args)
    source_id = getattr(args, 'optimization_run_id', None)
    if args.optimize_method != 'no_optimize' or source_id:
        source = experiment_paths.source_optimization(args)
        training = load(source / 'run_config.json')
        state = load(source / 'checkpoint.json')
        if state['next_round'] != training['arguments']['iteration'] + 1:
            raise ValueError('Optimization has unfinished rounds')
        for key in ('split_sha256', 'scoring_params', 'algorithm_seed', 'scoring_attempt_limit'):
            if training.get(key) != config.get(key):
                raise ValueError('Training and evaluation differ in ' + key)
        for key in ('dataset', 'provider', 'model_name', 'model_id', 'seed_prompt', 'train_size',
                    'iteration', 'top_k', 'monte_carlo_runs', 'batch_sizes'):
            if training['arguments'].get(key) != vars(args).get(key):
                raise ValueError('Training and evaluation differ in argument ' + key)
        if str(training['arguments'].get('with_rationale')).lower() != str(args.with_rationale).lower():
            raise ValueError('Training and evaluation differ in with_rationale')
        old, current = dict(training['runtime']), dict(config['runtime'])
        old_endpoint, endpoint = old.pop('endpoint'), current.pop('endpoint')
        if old != current:
            raise ValueError('Training and evaluation differ in runtime excluding endpoint')
        if old_endpoint != endpoint and (old_endpoint, endpoint) != ENDPOINT_CHANGE:
            raise ValueError('Endpoint deployment change is not explicitly approved')
        config['deployment_comparison'] = dict(historical_endpoint=old_endpoint,
            current_endpoint=endpoint, endpoint_changed=old_endpoint != endpoint,
            limitation='Same model name does not guarantee identical server model revision or account routing.')
        if args.optimize_method == 'no_optimize':
            source_file = source / 'round_000' / 'initial_rubric.txt'
            if source_file.read_text(encoding='utf-8') != rubric:
                raise ValueError('Initial rubric differs from optimization')
        else:
            source_file = source / 'best_rubric.txt'
            rubric = source_file.read_text(encoding='utf-8')
            if rubric != state['best_rubric']:
                raise ValueError('Best rubric and checkpoint mismatch')
        config['source_optimization'] = str(source.relative_to(experiment_paths.ROOT))
        config['source_rubric_path'] = str(source_file.relative_to(experiment_paths.ROOT))
        config['source_config_sha256'] = file_digest(source / 'run_config.json')
        config['source_checkpoint_sha256'] = file_digest(source / 'checkpoint.json')
    config['source_rubric_sha256'] = digest(rubric)
    config['score_range'] = [1, 6] if args.dataset == 'ASAP2' else [1, 5]
    config['test_ids_sha256'] = digest(request_journal.canonical([x['essay_id'] for x in test]))
    config['evaluation_schema'] = 1
    config = checkpoint.enrich_config(config, inference.ASYNC_BATCH_SIZE, inference.ASYNC_CONCURRENCY)
    for name in ('evaluate.py', 'independent_evaluation.py'):
        config['code_sha256'][name] = digest((ROOT / name).read_text(encoding='utf-8'))
    return config, prompt, rubric, test


def same_config(recorded, current):
    if any(recorded.get(k) != current.get(k) for k in (recorded.keys() | current.keys()) - {'git_head'}):
        raise ValueError('Evaluation resume configuration mismatch')


def completed(directory, config, test):
    """A qwk.txt file alone never establishes successful completion."""
    directory = Path(directory)
    if not (directory / 'completion.json').exists():
        return False
    same_config(load(directory / 'run_config.json'), config)
    marker = load(directory / 'completion.json')
    if marker.get('valid_n') != len(test) or marker.get('invalid_n') != 0:
        raise ValueError('Incomplete evaluation marker')
    for name, expected in marker['files_sha256'].items():
        if file_digest(directory / name) != expected:
            raise ValueError('Completed evaluation artifact checksum mismatch: ' + name)
    rows = [json.loads(s) for s in (directory / 'scoring.jsonl').read_text(encoding='utf-8').splitlines()]
    if [x['essay_id'] for x in rows] != [x['essay_id'] for x in test]:
        raise ValueError('Completed evaluation essay order mismatch')
    if any(x['parse_status'] != 'ok' for x in rows):
        raise ValueError('Completed evaluation contains invalid scores')
    return True


def metrics(responses, test, score_range):
    if len(responses) != len(test):
        raise ValueError('Response count mismatch')
    lo, hi = score_range
    pairs = [(e['answer'], reliability.parse_venus_score(s, (lo, hi))[0]) for s, e in zip(responses, test)]
    valid = [(a, b) for a, b in pairs if b is not None]
    n = len(valid)
    matrix = [[0] * (hi-lo+1) for _ in range(hi-lo+1)]
    human = {str(k): 0 for k in range(lo, hi+1)}
    predicted = dict(human)
    for a, b in pairs:
        human[str(a)] += 1
        if b is not None:
            predicted[str(b)] += 1
            matrix[a-lo][b-lo] += 1
    return dict(split='independent_test', total_n=len(test), valid_n=n, invalid_n=len(test)-n,
        qwk=reliability.venus_qwk(valid, len(test), (lo, hi)),
        mae=sum(abs(a-b) for a, b in valid)/n if n else None,
        accuracy=sum(a == b for a, b in valid)/n if n else None,
        mean_signed_error=sum(b-a for a, b in valid)/n if n else None,
        score_labels=list(range(lo, hi+1)), confusion_matrix=matrix,
        confusion_matrix_orientation='rows=human; columns=prediction; valid scores only',
        human_distribution=human, predicted_distribution=predicted)


async def run(args, score):
    config, prompt, rubric, test = plan(args)
    directory = experiment_paths.output_path(args, 'evaluation')
    if not getattr(args, 'resume', False):
        directory.mkdir(parents=True, exist_ok=False)
    elif not directory.is_dir():
        raise ValueError('Evaluation resume requires an existing run')
    with checkpoint.exclusive_writer(directory):
        if getattr(args, 'resume', False):
            same_config(load(directory / 'run_config.json'), config)
            if completed(directory, config, test):
                raise ValueError('Evaluation already completed')
        else:
            reliability.write_config(directory, config)
        checkpoint.atomic_write(directory / 'rubric.txt', rubric)
        llm_provider.set_log_directory(str(directory))
        # Preserve complete attempt logs, but publish exactly one canonical final scoring table.
        attempt_dir = directory / 'attempts' / uuid4().hex
        attempt_dir.mkdir(parents=True, exist_ok=False)
        log = attempt_dir / 'scoring.jsonl'
        params = reliability.SCORING_PARAMS.copy()
        if args.optimize_method == 'no_optimize':
            name = f'{args.method}_no_{args.seed_prompt}'
        else:
            from evaluate import build_inference_run_name
            name = f'{args.method}_{build_inference_run_name(args, include_sampling=True)}'
        params['user'] = f'eval_{args.dataset}_{args.model_name.replace("/", "_")}_{name}'
        async with request_journal.experiment(directory, args):
            request_journal.bind_config(config)
            with request_journal.scope(round=0, stage='evaluation'):
                responses, accuracy, qwk = await score(args.model_name, params, test, rubric,
                    prompt, args.dataset, log_path=str(log))
            journal = request_journal._ACTIVE.get()
            if journal is not None:
                for row in journal.db.execute('SELECT state,response,response_sha256,metadata FROM requests'):
                    meta = json.loads(row[3] or '{}')
                    if row[0] != 'completed' or digest(row[1]) != row[2]:
                        raise ValueError('Evaluation persistence is incomplete')
                    if meta.get('response_model') != args.model_name or meta.get('response_status') != 'completed':
                        raise ValueError('Evaluation response model/status mismatch')
        result = metrics(responses, test, config['score_range'])
        if result['qwk'] != qwk or (result['valid_n'] and result['accuracy'] != accuracy):
            raise ValueError('Scoring metric consistency failure')
        checkpoint.atomic_write(directory / 'scoring.jsonl', log.read_text(encoding='utf-8'))
        save(directory / 'metrics.json', result)
        records = [dict(essay_id=e['essay_id'], human_score=e['answer'],
            predicted_score=reliability.parse_venus_score(s, tuple(config['score_range']))[0],
            rationale=inference.parse_rationale(s) if isinstance(s, str) else None, raw_response=s) for e, s in zip(test, responses)]
        checkpoint.atomic_write(directory / 'results.jsonl', ''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in records))
        if result['valid_n'] != len(test) or result['invalid_n']:
            raise ValueError('Evaluation has invalid scores; stop before next group')
        if qwk is None:
            raise ValueError('Evaluation QWK undefined')
        checkpoint.atomic_write(directory / 'accuracy.txt', str(accuracy))
        checkpoint.atomic_write(directory / 'qwk.txt', str(qwk))
        files = ('run_config.json', 'rubric.txt', 'scoring.jsonl', 'results.jsonl', 'metrics.json', 'accuracy.txt', 'qwk.txt')
        save(directory / 'completion.json', dict(valid_n=len(test), invalid_n=0,
            files_sha256={n:file_digest(directory/n) for n in files}))
        if not completed(directory, config, test):
            raise ValueError('Evaluation completion verification failed')
    return result
