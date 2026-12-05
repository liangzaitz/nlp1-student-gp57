"""Small staged experiment runner: plan arrays, run one task, collect, select.

Plan jobs from the notebook or command line. Each array task owns one results directory.
Nothing here submits jobs automatically or evaluates test during selection.
"""
import argparse
from itertools import product
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from .robustness import (ROBUSTNESS_SPLITS, freeze_reviews, load_robustness_split,
                         prepare_mnli, prepare_reviews, robustness_summary)
from .utils.snli import (DEFAULTS, DEFAULT_RUN_NAME, INSTRUCTION, LABELS, PROMPTS, instruction_for,
                         load, prepare, save)

REPO = Path(__file__).resolve().parents[1]
STAGES = ['pilot', 'prompts', 'cv_train', 'cv_predict', 'dev_train', 'dev_predict',
          'temperature', 'side_train', 'side_predict', 'test', *ROBUSTNESS_SPLITS]
RETIRED_STAGES = {
    'paraphrases': 'Generate SNLI inputs with python -m part3.paraphrase_snli_inputs.',
    'robustness': 'Plan mnli, paraphrase_eval, or negation_eval independently.',
}
GREEDY = {'do_sample': False, 'temperature': 1., 'top_p': 1., 'top_k': 0}


def policy_name(policy):
    return 'greedy' if not policy['do_sample'] else (
        f't{policy["temperature"]}-p{policy["top_p"]}-k{policy["top_k"]}')


def training_name(rank, lr, seed, alpha=None):
    return f'r{rank}-lr{lr:g}-a{alpha if alpha is not None else 2 * rank}-s{seed}'


def manifest(root, stage):
    return load(Path(root) / 'plans' / f'{stage}.pkl')


def result(root, name):
    return load(Path(root) / 'runs' / name / 'result.pkl')


def complete(root, stage):
    path = Path(root) / 'plans' / f'{stage}.pkl'
    return path.exists() and all((Path(root) / 'runs' / task['id'] / 'result.pkl').exists()
                                 for task in load(path))


def require(root, stage):
    if not complete(root, stage):
        raise ValueError(f'{stage} is incomplete. Finish its array and inspect status before selecting.')
    return manifest(root, stage)


def selection(root, name):
    path = Path(root) / 'selected' / f'{name}.pkl'
    if not path.exists():
        raise ValueError(f'Complete and select the {name} stage first.')
    return load(path)


def freeze(root, name, value):
    path = Path(root) / 'selected' / f'{name}.pkl'
    if path.exists() and load(path) != value:
        raise ValueError(f'{name} is already frozen; use a new experiment directory to change decisions.')
    save(path, value)
    return value


def _predict(name, split, policy, seed=0, **kwargs):
    return {'id': name, 'kind': 'predict', 'split': split, 'policy': policy, 'seed': seed,
            'mode': 'zero', **kwargs}


def _train(name, rank, lr, seed, split='train', **kwargs):
    return {'id': name, 'kind': 'train', 'split': split, 'rank': int(rank),
            'learning_rate': float(lr), 'alpha': int(2 * rank), 'seed': int(seed), **kwargs}


def write_batch(root, stage, tasks):
    """One immutable manifest and one manually submitted Slurm array per stage."""
    root = Path(root).resolve()
    cfg = load(root / 'config.pkl')
    path = root / 'plans' / f'{stage}.pkl'
    if path.exists() and load(path) != tasks:
        raise ValueError(f'{stage} plan changed; use a new experiment directory.')
    save(path, tasks)
    scripts = REPO / 'part3/batch scripts' / root.name
    scripts.mkdir(parents=True, exist_ok=True)
    logs = root / 'slurm'
    logs.mkdir(exist_ok=True)
    train = any(task['kind'] == 'train' for task in tasks)
    # Paths are quoted as shell words; Slurm directives use quoted paths too.
    script = f'''#!/bin/bash
#SBATCH --job-name=p3-{stage}
#SBATCH --partition={cfg['partition']}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cfg['cpus']}
#SBATCH --gpus=1
#SBATCH --mem={cfg['memory']}
#SBATCH --time={cfg['train_time'] if train else cfg['predict_time']}
#SBATCH --array=0-{len(tasks)-1}%{cfg['parallel_jobs']}
#SBATCH --output="{logs}/%x-%A_%a.out"
#SBATCH --error="{logs}/%x-%A_%a.err"
set -euo pipefail
cd {shlex.quote(str(REPO))}
PROJECT_PYTHON="${{PROJECT_PYTHON:-{REPO}/.venv/bin/python}}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS={cfg['cpus']}
"$PROJECT_PYTHON" -m part3.experiment --root {shlex.quote(str(root))} run {stage} "$SLURM_ARRAY_TASK_ID"
'''
    target = scripts / f'{stage}.sh'
    target.write_text(script)
    return target


def plan(root, stage):
    if stage in RETIRED_STAGES:
        raise ValueError(f'The {stage} stage was retired. {RETIRED_STAGES[stage]}')
    root = Path(root)
    cfg = load(root / 'config.pkl')
    tasks = []
    if stage == 'pilot':
        policies = [GREEDY] + [dict(do_sample=True, temperature=t, top_p=p, top_k=k)
            for t, p, k in product(cfg['temperatures'], cfg['top_p'], cfg['top_k'])]
        tasks = [_predict(f'pilot-{policy_name(p)}-s{s}', 'pilot', p, s, policy_id=policy_name(p))
                 for p, s in product(policies, cfg['seeds'])]
        tasks.append(_train('pilot-train', 8, 1e-4, 0, split='pilot_train',
                            epochs=cfg['max_epochs'], validation='pilot', checkpoints=True))
    elif stage in ['prompts', 'cv_train', 'cv_predict']:
        pilot = selection(root, 'pilot')
        if stage == 'prompts':
            for seed in cfg['seeds']:
                tasks.append(_predict(f'prompt-zero-s{seed}', 'train', pilot['policy'], seed))
                for fold, mode in product(range(cfg['folds']), ['one', 'enc', 'cne']):
                    tasks.append(_predict(f'prompt-{mode}-s{seed}-f{fold}', 'cv',
                                          pilot['policy'], seed, fold=fold, mode=mode))
        else:
            for rank, lr, seed, fold in product(cfg['ranks'], cfg['learning_rates'],
                                               cfg['seeds'], range(cfg['folds'])):
                name = 'cv-' + training_name(rank, lr, seed) + f'-f{fold}'
                if stage == 'cv_train':
                    tasks.append(_train(name, rank, lr, seed, split='cv', fold=fold,
                                        epochs=pilot['epochs']))
                else:
                    tasks.append(_predict(name + '-predict', 'cv', pilot['policy'], seed,
                        fold=fold, rank=rank, learning_rate=lr, train_id=name, adapter='adapter'))
    elif stage in ['dev_train', 'dev_predict']:
        pilot, cv = selection(root, 'pilot'), selection(root, 'cv')
        for candidate, ratio, seed in product(cv['shortlist'], cfg['alpha_ratios'], cfg['seeds']):
            rank, lr = candidate['rank'], candidate['learning_rate']
            alpha = ratio * rank
            name = 'dev-' + training_name(rank, lr, seed, alpha)
            if stage == 'dev_train':
                tasks.append(_train(name, rank, lr, seed, alpha=alpha,
                                    epochs=cfg['max_epochs'], checkpoints=True))
            else:
                for epoch in range(1, cfg['max_epochs'] + 1):
                    tasks.append(_predict(name + f'-e{epoch}-predict', 'dev', pilot['policy'], seed,
                        rank=rank, learning_rate=lr, alpha=alpha, epoch=epoch,
                        train_id=name, adapter=f'epoch-{epoch}'))
        if stage == 'dev_predict':
            for mode, seed in product(['zero', cv['few_shot']], cfg['seeds']):
                tasks.append(_predict(f'dev-prompt-{mode}-s{seed}', 'dev', pilot['policy'], seed, mode=mode))
    elif stage == 'temperature':
        pilot = selection(root, 'pilot')
        for candidate, seed in product(selection(root, 'dev'), cfg['seeds']):
            name = 'dev-' + training_name(candidate['rank'], candidate['learning_rate'], seed, candidate['alpha'])
            policies = [GREEDY] + [dict(do_sample=True, temperature=t,
                top_p=pilot['policy']['top_p'], top_k=pilot['policy']['top_k']) for t in cfg['temperatures']]
            for p in policies:
                tasks.append(_predict(f'temp-{name}-{policy_name(p)}', 'dev', p, seed,
                    **candidate, train_id=name, adapter=f'epoch-{candidate["epoch"]}', policy_id=policy_name(p)))
    elif stage in ['side_train', 'side_predict']:
        pilot, cv = selection(root, 'pilot'), selection(root, 'cv')
        for rank, split in product([8], ['train', 'large']):
            candidate = next(c for c in cv['best_by_rank'] if c['rank'] == rank)
            name = f'side-{split}-' + training_name(rank, candidate['learning_rate'], 0)
            if stage == 'side_train':
                tasks.append(_train(name, rank, candidate['learning_rate'], 0, split=split, epochs=pilot['epochs']))
            else:
                tasks.append(_predict(name + '-predict', 'dev', pilot['policy'], 0,
                    rank=rank, learning_rate=candidate['learning_rate'], training_size=split,
                    train_id=name, adapter='adapter'))
    elif stage == 'test':
        final = selection(root, 'final')
        for seed in cfg['seeds']:
            for mode in ['zero', selection(root, 'cv')['few_shot']]:
                tasks.append(_predict(f'test-{mode}-s{seed}', 'test', selection(root, 'pilot')['policy'], seed,
                                      mode=mode, system='zero' if mode == 'zero' else 'few'))
            name = 'dev-' + training_name(final['rank'], final['learning_rate'], seed, final['alpha'])
            tasks.append(_predict(f'test-lora-s{seed}', 'test', final['policy'], seed,
                system='lora', train_id=name, adapter=f'epoch-{final["epoch"]}'))
    elif stage in ROBUSTNESS_SPLITS:
        final = selection(root, 'final')
        pilot = selection(root, 'pilot')
        if stage == 'mnli':
            prepare_mnli(root)
        else:
            condition = 'paraphrases' if stage == 'paraphrase_eval' else 'negation'
            freeze_reviews(root, condition=condition)
        name = 'dev-' + training_name(final['rank'], final['learning_rate'], 0, final['alpha'])
        for system in ['zero', 'lora']:
            extra = dict(train_id=name, adapter=f'epoch-{final["epoch"]}') if system == 'lora' else {}
            policy = final['policy'] if system == 'lora' else pilot['policy']
            for split in ROBUSTNESS_SPLITS[stage]:
                tasks.append(_predict(f'{stage}-{system}-{split}', split, policy, system=system, **extra))
    else:
        raise ValueError(f'Unknown stage {stage}')
    return write_batch(root, stage, tasks)


def task_data(data, task):
    split = task['split']
    if split == 'cv':
        heldout = data['folds'][f'seed_{task["seed"]}'].eq(task['fold'])
        fit, val = data['train'].loc[~heldout], data['train'].loc[heldout]
        return fit.reset_index(drop=True), val.reset_index(drop=True)
    return data['train'], data[split]


def run(root, stage, index):
    """Exactly one task per process/GPU; publishes result only on full success."""
    if stage in RETIRED_STAGES:
        raise ValueError(f'The {stage} stage was retired. {RETIRED_STAGES[stage]}')
    import torch
    from transformers import set_seed
    from .utils.eval_analysis_utils import score_predictions
    root = Path(root)
    cfg, data = load(root / 'config.pkl'), load(root / 'data.pkl')
    task = manifest(root, stage)[index]
    path = root / 'runs' / task['id']
    path.mkdir(parents=True, exist_ok=True)
    if (path / 'result.pkl').exists():
        print(f'{task["id"]}: already complete')
        return
    # Prevent duplicate submissions from writing the same adapter or predictions.
    import fcntl
    with (path / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (path / 'result.pkl').exists():
            return
        job_id = (f'{os.environ["SLURM_ARRAY_JOB_ID"]}_{os.environ["SLURM_ARRAY_TASK_ID"]}'
                  if 'SLURM_ARRAY_JOB_ID' in os.environ else os.environ.get('SLURM_JOB_ID'))
        info = {'task': task, 'job_id': job_id, 'state': 'RUNNING', 'python': sys.version,
                'data_fingerprint': data['train_fingerprint']}
        attempt = path / 'attempts' / f'{job_id or "local"}.pkl'
        save(path / 'job.pkl', info)
        save(attempt, info)
        try:
            if not torch.cuda.is_available():
                raise RuntimeError('GPU worker requires CUDA. Use CPU tests for local verification.')
            torch.set_num_threads(cfg['cpus'])
            torch.backends.cuda.matmul.allow_tf32 = True
            set_seed(task['seed'])
            info['gpu'] = torch.cuda.get_device_name(0)
            from importlib.metadata import version
            info['versions'] = {name: version(name) for name in ['torch', 'transformers', 'peft', 'datasets']}
            started = perf_counter()
            if task['kind'] == 'train':
                from .utils.fine_tuning import FineTuning
                fitting, heldout = task_data(data, task)
                if task['split'] != 'cv':
                    fitting = data[task['split']]
                validation = data[task['validation']] if task.get('validation') else None
                trainer = FineTuning(model_name=cfg['model_name'])
                info['model_revision'] = getattr(trainer.model.config, '_commit_hash', None)
                trainer.load_lora_config(task['rank'], task['alpha'], cfg['lora_dropout'], cfg['target_modules'])
                output = trainer.train(fitting, path, {**cfg, **task}, seed=task['seed'],
                    validation_set=validation, checkpoints=task.get('checkpoints', False))
                save(path / 'training_ids.pkl', fitting.example_id.tolist())
            else:
                from .utils.generate import Generation
                if stage in ROBUSTNESS_SPLITS:
                    fitting = data['train']
                    frame = load_robustness_split(root, stage, task['split'])
                else:
                    fitting, frame = task_data(data, task)
                adapter = None
                if task.get('train_id'):
                    result(root, task['train_id'])  # Refuse partial/failed training artifacts.
                    adapter = str(root / 'runs' / task['train_id'] / task['adapter'])
                instruction, demonstrations = instruction_for(fitting, task['mode'], task['seed'],
                                                              task.get('instruction', INSTRUCTION))
                save(path / 'prompt.pkl', {'instruction': instruction, 'demonstration_ids': demonstrations})
                loading = perf_counter()
                generator = Generation(cfg['model_name'], device='cuda', adapter_path=adapter,
                    max_new_tokens=cfg['max_new_tokens'], max_length=cfg['max_length'])
                loading = perf_counter() - loading
                info['model_revision'] = getattr(generator.model.config, '_commit_hash', None)
                save(path / 'prompt.pkl', {'instruction': instruction, 'demonstration_ids': demonstrations,
                                          'chat_template': generator.tokenizer.chat_template})
                predictions, seconds = generator.predict_snli(frame, instruction, task['policy'],
                    task['seed'], cfg['generation_batch_size'])
                save(path / 'predictions.pkl', predictions)
                output = {**score_predictions(predictions), 'prediction_seconds': seconds,
                          'seconds_per_1000': seconds * 1000 / len(frame), 'loading_seconds': loading,
                          'rows': len(frame), 'demonstration_ids': demonstrations}
            info.update(state='COMPLETED', worker_seconds=perf_counter() - started,
                        cuda_peak_gb=torch.cuda.max_memory_allocated() / 1024**3)
            save(path / 'result.pkl', {**info, **output})
            print(f'{task["id"]}: complete')
        except Exception as error:
            info.update(state='FAILED', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            save(path / 'job.pkl', info)
            save(attempt, info)


def collect_accounting(root):
    """Query allocation rows only; retain raw sacct and optional job-statistics reports."""
    root = Path(root)
    jobs = [load(p) for p in sorted((root / 'runs').glob('*/attempts/*.pkl'))]
    ids = sorted({j['job_id'] for j in jobs if j['job_id']})
    if not ids:
        return pd.DataFrame()
    directory = root / 'accounting'
    directory.mkdir(exist_ok=True)
    command = ['sacct', '-X', '-P', '-j', ','.join(ids), '--format',
               'JobID%40,State,ElapsedRaw,Partition,AllocCPUS,AllocTRES%150']
    text = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    (directory / 'sacct.txt').write_text(text)
    from io import StringIO
    table = pd.read_csv(StringIO(text), sep='|').dropna(axis=1, how='all')
    table = table.rename(columns={'JobID': 'job_id', 'ElapsedRaw': 'job_seconds'})
    table['job_id'] = table.job_id.astype(str)
    table['job_seconds'] = pd.to_numeric(table.job_seconds)
    save(directory / 'jobs.pkl', table)
    statistics = shutil.which('job-statistics')
    if statistics:
        for job_id in ids:
            report = directory / f'{job_id}-statistics.txt'
            if not report.exists() and job_id in set(table.loc[table.State.eq('COMPLETED'), 'job_id']):
                output = subprocess.run([statistics, job_id], capture_output=True, text=True)
                report.write_text(output.stdout + output.stderr)
    return table


def records(root, stage, require_all=False):
    tasks = require(root, stage) if require_all else manifest(root, stage)
    account = Path(root) / 'accounting/jobs.pkl'
    accounting = load(account).set_index('job_id') if account.exists() else pd.DataFrame()
    rows = []
    for task in tasks:
        path = Path(root) / 'runs' / task['id'] / 'result.pkl'
        if not path.exists():
            continue
        value = load(path)
        row = {**task, **{k: v for k, v in value.items() if k not in ['task', 'history', 'training_args', 'lora']}}
        row['job_seconds'] = np.nan
        if value['job_id'] in accounting.index:
            record = accounting.loc[value['job_id']]
            if record.State != 'COMPLETED':
                raise ValueError(f'Job {value["job_id"]} has accounting state {record.State}.')
            row['job_seconds'] = record.job_seconds
        rows.append(row)
    return pd.DataFrame(rows)


def prompt_scores(root):
    cfg, data = load(Path(root) / 'config.pkl'), load(Path(root) / 'data.pkl')
    from .utils.eval_analysis_utils import score_predictions
    rows = []
    for task in require(root, 'prompts'):
        frame = load(Path(root) / 'runs' / task['id'] / 'predictions.pkl')
        if task['mode'] == 'zero':
            lookup = frame.set_index('example_id')
            for fold in range(cfg['folds']):
                ids = data['folds'].loc[data['folds'][f'seed_{task["seed"]}'].eq(fold), 'example_id']
                rows.append(dict(mode='zero', seed=task['seed'], fold=fold,
                                 **score_predictions(lookup.loc[ids])))
        else:
            rows.append(dict(mode=task['mode'], seed=task['seed'], fold=task['fold'],
                             **score_predictions(frame)))
    return pd.DataFrame(rows)


def cv_scores(root):
    scores = records(root, 'cv_predict', True)
    times = records(root, 'cv_train', True).set_index('id').job_seconds
    scores['training_seconds'] = scores.train_id.map(times)
    return scores


def out_of_fold(root, seed, mode=None, candidate=None):
    """Reconstruct one OOF repetition in original training-row order."""
    data = load(Path(root) / 'data.pkl')
    stage = 'prompts' if mode is not None else 'cv_predict'
    tasks = require(root, stage)
    tasks = [t for t in tasks if t['seed'] == seed and (
        t.get('mode') == mode if mode is not None else
        t['rank'] == candidate['rank'] and t['learning_rate'] == candidate['learning_rate'])]
    frames = [load(Path(root) / 'runs' / t['id'] / 'predictions.pkl') for t in tasks]
    frame = pd.concat(frames, ignore_index=True)
    expected = data['train'].example_id
    if not frame.example_id.is_unique or set(frame.example_id) != set(expected):
        raise ValueError('OOF predictions must cover each training example exactly once per seed.')
    return frame.set_index('example_id').loc[expected].reset_index()


def select_pilot(root):
    rows = records(root, 'pilot', True)
    scores = rows.loc[rows.kind.eq('predict')].groupby('policy_id', as_index=False).accuracy.mean()
    scores['sampled'] = scores.policy_id.ne('greedy')
    chosen = scores.sort_values(['accuracy', 'sampled', 'policy_id'], ascending=[False, True, True]).iloc[0].policy_id
    task = next(t for t in manifest(root, 'pilot') if t.get('policy_id') == chosen)
    history = result(root, 'pilot-train')['history']
    evaluations = [h for h in history if 'eval_loss' in h]
    if not evaluations or not all(np.isfinite(h['eval_loss']) for h in evaluations):
        raise ValueError('Pilot has no finite held-out epoch losses.')
    epoch = round(min(evaluations, key=lambda x: (x['eval_loss'], x['epoch']))['epoch'])
    return freeze(root, 'pilot', {'policy': task['policy'], 'epochs': epoch})


def select_cv(root):
    cfg = load(Path(root) / 'config.pkl')
    rows = cv_scores(root)
    if rows.training_seconds.isna().any():
        raise ValueError('Collect completed sacct training-job runtimes before shortlisting.')
    means = rows.groupby(['rank', 'learning_rate'], as_index=False).agg(
        accuracy=('accuracy', 'mean'), seconds=('training_seconds', 'mean'))
    means = means.sort_values(['accuracy', 'seconds', 'learning_rate', 'rank'], ascending=[False, True, True, True])
    per_rank = means.drop_duplicates('rank')
    first = per_rank.iloc[0]
    others = per_rank.loc[per_rank['rank'].ne(first['rank'])]
    near = others.loc[others.accuracy >= first.accuracy - cfg['tolerance']]
    second = (near.sort_values(['seconds', 'accuracy', 'rank'], ascending=[True, False, True]).iloc[0]
              if len(near) else others.iloc[0])
    def candidate(row):
        return {'rank': int(row['rank']), 'learning_rate': float(row.learning_rate)}
    prompts = prompt_scores(root)
    few = prompts.loc[prompts['mode'].ne('zero')].groupby('mode').accuracy.mean().sort_values(ascending=False)
    save(Path(root) / 'analysis/cv_summary.pkl', means)
    return freeze(root, 'cv', {'shortlist': [candidate(first), candidate(second)],
        'best_by_rank': [candidate(row) for _, row in per_rank.iterrows()],
        'within_tolerance': bool(len(near)), 'few_shot': few.index[0]})


def select_dev(root):
    rows = records(root, 'dev_predict', True)
    scores = rows.loc[rows.train_id.notna()]
    keys = ['rank', 'learning_rate', 'alpha', 'epoch']
    means = scores.groupby(keys, as_index=False).accuracy.mean().sort_values(
        ['accuracy', 'epoch', 'alpha'], ascending=[False, True, True])
    chosen = means.drop_duplicates('rank')
    return freeze(root, 'dev', [{key: float(row[key]) if key == 'learning_rate' else int(row[key])
                                 for key in keys} for _, row in chosen.iterrows()])


def select_final(root):
    rows = records(root, 'temperature', True)
    times = records(root, 'dev_train', True).set_index('id').job_seconds
    rows['training_seconds'] = rows.train_id.map(times)
    if rows.training_seconds.isna().any():
        raise ValueError('Collect completed dev-training sacct runtimes before final selection.')
    keys = ['rank', 'learning_rate', 'alpha', 'epoch', 'policy_id']
    means = rows.groupby(keys, as_index=False).agg(accuracy=('accuracy', 'mean'),
        seconds=('training_seconds', 'mean'), inference=('seconds_per_1000', 'mean'))
    best = means.sort_values(['accuracy', 'seconds', 'inference', 'rank', 'policy_id'],
                            ascending=[False, True, True, True, True]).iloc[0]
    policy = next(t['policy'] for t in manifest(root, 'temperature') if t['policy_id'] == best.policy_id)
    selected = {key: float(best[key]) if key == 'learning_rate' else int(best[key]) for key in keys[:-1]}
    return freeze(root, 'final', {**selected, 'policy': policy})


def status(root):
    rows = []
    for path in sorted((Path(root) / 'plans').glob('*.pkl')):
        tasks = load(path)
        done = sum((Path(root) / 'runs' / t['id'] / 'result.pkl').exists() for t in tasks)
        failed = []
        for index, task in enumerate(tasks):
            job = Path(root) / 'runs' / task['id'] / 'job.pkl'
            if job.exists() and load(job)['state'] == 'FAILED':
                failed.append(index)
        rows.append({'stage': path.stem, 'completed': done, 'planned': len(tasks),
                     'failed_indices': failed})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path,
                        default=os.environ.get('PROJECT3_RUN', REPO / 'part3/results' / DEFAULT_RUN_NAME))
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('prepare')
    commands.add_parser('status')
    commands.add_parser('accounting')
    commands.add_parser('prepare-reviews', help='Prepare the MNLI sample and negation review CSV')
    summary = commands.add_parser('robustness-summary', help='Read saved predictions and score one robustness stage')
    summary.add_argument('stage', choices=ROBUSTNESS_SPLITS)
    p = commands.add_parser('plan'); p.add_argument('stage', choices=STAGES)
    p = commands.add_parser('run'); p.add_argument('stage', choices=STAGES); p.add_argument('index', type=int)
    p = commands.add_parser('select'); p.add_argument('stage', choices=['pilot', 'cv', 'dev', 'final'])
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.root)
    elif args.command == 'plan':
        print(plan(args.root, args.stage))
    elif args.command == 'run':
        run(args.root, args.stage, args.index)
    elif args.command == 'select':
        print(globals()['select_' + args.stage](args.root))
    elif args.command == 'accounting':
        print(collect_accounting(args.root).to_string(index=False))
    elif args.command == 'prepare-reviews':
        print(prepare_reviews(args.root))
    elif args.command == 'robustness-summary':
        scores = robustness_summary(args.root, stage=args.stage)
        save(args.root / 'analysis' / f'{args.stage}_scores.pkl', scores)
        print(scores.to_string(index=False))
    else:
        print(status(args.root).to_string(index=False))


if __name__ == '__main__':
    main()
