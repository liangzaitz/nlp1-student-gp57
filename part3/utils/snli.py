"""SNLI data and prompts, following the Project 1/2 notebooks."""
from pathlib import Path
import hashlib
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

LABELS = ['entailment', 'neutral', 'contradiction']
MODEL_IDS = {'llama-3b-instruct': 'meta-llama/Llama-3.2-3B-Instruct',
             'qwen-0.5b-instruct': 'Qwen/Qwen2.5-0.5B-Instruct'}
INSTRUCTION = (
    'Classify the relationship between the premise and the hypothesis. '
    'entailment: the hypothesis follows from the premise. '
    'neutral: the premise does not establish whether the hypothesis is true. '
    'contradiction: the hypothesis conflicts with the premise. '
    'Respond with exactly one label: entailment, neutral, or contradiction.'
)
PROMPTS = {'zero': [], 'one': [0], 'enc': [0, 1, 2], 'cne': [2, 1, 0]}
DEFAULT_RUN_NAME = 'qwen-seed0'
DEFAULTS = {
    'revision': 'cdb5c3d5eed6ead6e5a341c8e56e669bb666725b',
    'model_name': 'qwen-0.5b-instruct', 'training_rows': 60000,
    'large_rows': 180000, 'sampling_seed': 0, 'seeds': [0], 'folds': 5,
    'pilot_rows': 1200, 'max_epochs': 3, 'ranks': [4, 8, 16],
    'learning_rates': [5e-5, 1e-4, 2e-4], 'alpha_ratios': [1, 2, 4],
    'temperatures': [0.2, 0.7], 'top_p': [0.9, 1.0], 'top_k': [0, 50],
    'tolerance': 0.005, 'batch_size': 8, 'gradient_accumulation': 4,
    'generation_batch_size': 32, 'max_length': 1024, 'max_new_tokens': 8,
    'lora_dropout': 0.05, 'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    'gradient_checkpointing': True, 'workers': 4, 'mnli_rows': 600,
    'negation_rows': 100, 'paraphrases': 3,
    'partition': 'gpu_a100', 'cpus': 4, 'memory': '64G',
    'train_time': '08:00:00', 'predict_time': '02:00:00', 'parallel_jobs': 8,
}


def save(path, value):
    """Atomic publication: collectors never see a partially written pickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def load(path):
    with Path(path).open('rb') as stream:
        return pickle.load(stream)


def sample_groups(frame, target, seed=0):
    if not 0 < target <= len(frame):
        raise ValueError(f'Sample target {target} must be within 1..{len(frame)}.')
    sizes = frame.groupby('premise', sort=True).size()
    shuffled = sizes.iloc[np.random.default_rng(seed).permutation(len(sizes))]
    stop = np.searchsorted(shuffled.cumsum(), target) + 1
    return frame.loc[frame.premise.isin(shuffled.index[:stop])].reset_index(drop=True)


def fingerprint(frame):
    return hashlib.sha256(pd.util.hash_pandas_object(
        frame[['example_id', 'premise', 'hypothesis', 'label']], index=False
    ).values.tobytes()).hexdigest()


def prepare(root, config=None, raw=None, project2_data=None):
    """Match Part 2 cleaning/sampling exactly; never merge official dev into train."""
    root = Path(root)
    cfg = {**DEFAULTS, **(config or {})}
    if (root / 'data.pkl').exists():
        if load(root / 'config.pkl') != cfg:
            raise ValueError('Settings changed. Use a new experiment directory.')
        return load(root / 'data.pkl')
    if raw is None:
        from datasets import load_dataset, load_from_disk
        repo = Path(__file__).resolve().parents[2]
        cached = repo / 'part1/data/snli' / cfg['revision'] / 'cleaned-v1'
        raw = load_from_disk(str(cached)) if cached.exists() else load_dataset(
            'stanfordnlp/snli', revision=cfg['revision'])
    frames = {}
    for split in ['train', 'validation', 'test']:
        rows = raw[split]
        if hasattr(rows, 'features') and rows.features['label'].names != LABELS:
            raise ValueError('Unexpected SNLI label mapping.')
        frame = rows.copy() if isinstance(rows, pd.DataFrame) else rows.to_pandas()
        if 'example_id' not in frame:
            frame['example_id'] = [f'{split}:{i}' for i in range(len(frame))]
        good = frame.label.isin(range(3))
        for col in ['premise', 'hypothesis']:
            good &= frame[col].map(lambda x: isinstance(x, str) and bool(x.strip()))
        frames[split] = frame.loc[good, ['example_id', 'premise', 'hypothesis', 'label']].reset_index(drop=True)
    test = frames['test']
    dev = frames['validation'].loc[~frames['validation'].premise.isin(test.premise)].reset_index(drop=True)
    heldout = set(frames['validation'].premise) | set(test.premise)
    eligible = frames['train'].loc[~frames['train'].premise.isin(heldout)].reset_index(drop=True)
    train = sample_groups(eligible, cfg['training_rows'], cfg['sampling_seed'])
    if project2_data:
        prior = load(project2_data)
        if fingerprint(prior['train']) != fingerprint(train):
            raise ValueError('Project 2 subset differs from the reproduced sample; inspect IDs first.')
    large = sample_groups(eligible, cfg['large_rows'], cfg['sampling_seed'])
    assert set(train.example_id) <= set(large.example_id)
    for a, b in [(train, dev), (train, test), (dev, test)]:
        assert set(a.premise).isdisjoint(b.premise)
        assert set(a.example_id).isdisjoint(b.example_id)
    folds = train[['example_id']].copy()
    for seed in cfg['seeds']:
        splitter = StratifiedGroupKFold(n_splits=cfg['folds'], shuffle=True, random_state=seed)
        for fold, (fit, val) in enumerate(splitter.split(train, train.label, train.premise)):
            assert set(train.iloc[fit].premise).isdisjoint(train.iloc[val].premise)
            folds.loc[val, f'seed_{seed}'] = fold
        folds[f'seed_{seed}'] = folds[f'seed_{seed}'].astype(int)
    fitting, validation = next(GroupShuffleSplit(n_splits=1, test_size=.15,
        random_state=cfg['sampling_seed']).split(train, groups=train.premise))
    pilot = sample_groups(train.iloc[validation], min(cfg['pilot_rows'], len(validation)), cfg['sampling_seed'])
    data = {'train': train, 'large': large, 'dev': dev, 'test': test, 'folds': folds,
            'pilot_train': train.iloc[fitting].reset_index(drop=True), 'pilot': pilot,
            'train_fingerprint': fingerprint(train)}
    save(root / 'config.pkl', cfg)
    save(root / 'data.pkl', data)
    return data


def pair_text(row):
    return f'Premise: {row["premise"]}\nHypothesis: {row["hypothesis"]}'


def instruction_for(frame, mode='zero', seed=0, instruction=INSTRUCTION):
    if mode == 'zero':
        return instruction, []
    rng = np.random.default_rng(seed)
    chosen = {label: frame.loc[frame.label.eq(label)].iloc[
        int(rng.integers(frame.label.eq(label).sum()))] for label in range(3)}
    examples = [chosen[label] for label in PROMPTS[mode]]
    text = '\n\n'.join(f'Input: {pair_text(row)}\nAnswer: {LABELS[int(row.label)]}' for row in examples)
    return instruction + '\n\nExamples:\n' + text, [row.example_id for row in examples]


def parse_label(text):
    value = text.strip().lower()
    return LABELS.index(value) if value in LABELS else -1


def chat_messages(row, instruction=INSTRUCTION, target=False):
    messages = [{'role': 'system', 'content': instruction},
                {'role': 'user', 'content': f'Input: {pair_text(row)}\nAnswer:'}]
    if target:
        messages.append({'role': 'assistant', 'content': LABELS[int(row['label'])]})
    return messages
