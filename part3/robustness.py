"""Prepare small robustness sets and validate the manually reviewed edits."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .utils.snli import INSTRUCTION, LABELS, load, save


def balanced_sample(frame, target, seed):
    groups = []
    for label in range(3):
        n = target // 3 + int(label < target % 3)
        subset = frame.loc[frame.label.eq(label)]
        groups.append(subset.sample(n=min(n, len(subset)), random_state=seed))
    return pd.concat(groups).sort_values('example_id').reset_index(drop=True)


def prepare_reviews(root, mnli=None):
    """Call after final selection. CSV edits require semantic human validation."""
    root = Path(root)
    if not (root / 'selected/final.pkl').exists():
        raise ValueError('Freeze final model selection first.')
    cfg, data = load(root / 'config.pkl'), load(root / 'data.pkl')
    reviews = root / 'reviews'
    reviews.mkdir(exist_ok=True)
    if not (reviews / 'mnli.pkl').exists():
        if mnli is None:
            from datasets import load_dataset
            rows = load_dataset('nyu-mll/glue', 'mnli', split='validation_matched')
            names = rows.features['label'].names
            mnli = rows.to_pandas()
            mnli['example_id'] = [f'mnli:validation_matched:{i}' for i in range(len(mnli))]
            mnli['label'] = mnli.label.map({i: LABELS.index(name) for i, name in enumerate(names)})
        sample = balanced_sample(mnli, cfg['mnli_rows'], cfg['sampling_seed'])
        save(reviews / 'mnli.pkl', sample[['example_id', 'premise', 'hypothesis', 'label']])
    target = reviews / 'negation.csv'
    if not target.exists():
        pattern = re.compile(r'\b(?:not|never|no)\b', re.IGNORECASE)
        test = data['test']
        candidates = test.loc[test.premise.str.contains(pattern) | test.hypothesis.str.contains(pattern)]
        candidates = candidates.sample(n=min(cfg['negation_rows'], len(candidates)), random_state=cfg['sampling_seed'])
        rng, rows = np.random.default_rng(cfg['sampling_seed']), []
        for row in candidates.to_dict('records'):
            sides = [side for side in ['premise', 'hypothesis'] if pattern.search(row[side])]
            side = sides[int(rng.integers(len(sides)))]
            edited = pattern.sub('', row[side], count=1)
            edited = re.sub(r'\s+', ' ', edited).strip()
            rows.append({'source_id': row['example_id'], 'side': side,
                'premise': edited if side == 'premise' else row['premise'],
                'hypothesis': edited if side == 'hypothesis' else row['hypothesis'],
                'original_label': LABELS[row['label']], 'revised_label': '', 'approved': '', 'notes': ''})
        pd.DataFrame(rows).to_csv(target, index=False)
    return reviews


def approved_rows(path):
    rows = pd.read_csv(path, keep_default_na=False)
    decisions = rows.approved.astype(str).str.strip().str.lower()
    if not decisions.isin(['yes', 'no']).all():
        raise ValueError(f'Complete every approved cell in {path} with yes or no.')
    if (decisions.eq('no') & rows.notes.astype(str).str.strip().eq('')).any():
        raise ValueError(f'Give a rejection reason in notes for excluded rows in {path}.')
    accepted = rows.loc[decisions.eq('yes')].copy()
    if accepted.empty:
        raise ValueError(f'At least one validated example is required in {path}.')
    return accepted, int(decisions.eq('no').sum())


def freeze_reviews(root):
    root = Path(root)
    if (root / 'robustness.pkl').exists():
        return load(root / 'robustness.pkl')
    data = load(root / 'data.pkl')
    instructions, rejected_instructions = approved_rows(root / 'reviews/instructions.csv')
    for text in instructions.instruction:
        if not isinstance(text, str) or not text.strip() or not all(label in text.lower() for label in LABELS):
            raise ValueError('Approved instructions must retain all three canonical labels and their meanings.')
    negations, rejected_negations = approved_rows(root / 'reviews/negation.csv')
    if not negations.revised_label.isin(LABELS).all() or not negations.source_id.is_unique:
        raise ValueError('Each accepted negation needs one unique source ID and a canonical revised label.')
    originals = data['test'].set_index('example_id').loc[negations.source_id].reset_index()
    modified = negations[['premise', 'hypothesis']].copy()
    original_lookup = data['test'].set_index('example_id')
    for _, row in negations.iterrows():
        original = original_lookup.loc[row.source_id]
        if row.side not in ['premise', 'hypothesis']:
            raise ValueError('Edited side must be premise or hypothesis.')
        other = 'hypothesis' if row.side == 'premise' else 'premise'
        if row[other] != original[other] or row[row.side] == original[row.side]:
            raise ValueError('A negation edit must change only its recorded side.')
        if not all(isinstance(row[k], str) and row[k].strip() for k in ['premise', 'hypothesis']):
            raise ValueError('Edited sentences cannot be empty.')
    modified['label'] = negations.revised_label.map(dict(zip(LABELS, range(3))))
    modified['example_id'] = negations.source_id.to_numpy()
    frozen = {'instructions': instructions.instruction.tolist(),
        'mnli': load(root / 'reviews/mnli.pkl'), 'negation_original': originals,
        'negation_modified': modified.reset_index(drop=True),
        'review_counts': {'accepted_instructions': len(instructions), 'rejected_instructions': rejected_instructions,
                         'accepted_negations': len(negations), 'rejected_negations': rejected_negations}}
    save(root / 'robustness.pkl', frozen)
    return frozen


def robustness_summary(root):
    from .experiment import records, require
    require(root, 'robustness')
    rows = records(root, 'robustness')
    results = []
    for system in ['zero', 'lora']:
        baseline = load(Path(root) / 'runs' / f'robust-{system}-instruction-0' / 'predictions.pkl').set_index('example_id')
        for _, row in rows.loc[rows.system.eq(system)].iterrows():
            frame = load(Path(root) / 'runs' / row.id / 'predictions.pkl').set_index('example_id')
            item = {'system': system, 'condition': row.id.removeprefix(f'robust-{system}-'),
                    'accuracy': row.accuracy, 'rows': len(frame), 'invalid_rate': row.invalid_rate}
            if row.split == 'test':
                original = baseline.loc[frame.index]
                # Invalid/invalid is not counted as successful label consistency.
                agree = frame.prediction.eq(original.prediction) & frame.prediction.ge(0)
                item.update(agreement=float(agree.mean()), flip_rate=1-float(agree.mean()), accuracy_change=row.accuracy - float(
                    original.prediction.eq(original.label).mean()))
            results.append(item)
    return pd.DataFrame(results)
