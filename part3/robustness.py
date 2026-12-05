"""Prepare small robustness sets and validate the manually reviewed edits."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .utils.snli import LABELS, load, save


PAIR_SIDES = ('premise', 'hypothesis')
PAIR_COLUMNS = ['example_id', 'premise', 'hypothesis', 'label']
NEGATION_REVIEW_COLUMNS = ['source_id', 'side', 'premise', 'hypothesis', 'original_label',
                           'revised_label', 'approved', 'notes']
ROBUSTNESS_SPLITS = {
    'mnli': ('mnli',),
    'paraphrase_eval': ('paraphrase_premise_original', 'paraphrase_premise'),
    'negation_eval': ('negation_original', 'negation_modified'),
}
REVIEW_ARTIFACTS = {'paraphrase_eval': 'paraphrases.pkl', 'negation_eval': 'negation.pkl'}


def balanced_sample(frame, target, seed):
    groups = []
    for label in range(3):
        n = target // 3 + int(label < target % 3)
        subset = frame.loc[frame.label.eq(label)]
        groups.append(subset.sample(n=min(n, len(subset)), random_state=seed))
    return pd.concat(groups).sort_values('example_id').reset_index(drop=True)


def prepare_mnli(root, mnli=None):
    """Reuse or prepare the unchanged, label-balanced MNLI sample."""
    root = Path(root)
    if not (root / 'selected/final.pkl').exists():
        raise ValueError('Freeze final model selection first.')
    target = root / 'reviews/mnli.pkl'
    if target.exists():
        return target
    cfg = load(root / 'config.pkl')
    if mnli is None:
        from datasets import load_dataset
        rows = load_dataset('nyu-mll/glue', 'mnli', split='validation_matched')
        names = rows.features['label'].names
        mnli = rows.to_pandas()
        mnli['example_id'] = [f'mnli:validation_matched:{i}' for i in range(len(mnli))]
        mnli['label'] = mnli.label.map({i: LABELS.index(name) for i, name in enumerate(names)})
    sample = balanced_sample(mnli, cfg['mnli_rows'], cfg['sampling_seed'])
    save(target, sample[PAIR_COLUMNS])
    return target


def prepare_negation(root):
    """Create the review CSV once, preserving any earlier human review."""
    root = Path(root)
    if not (root / 'selected/final.pkl').exists():
        raise ValueError('Freeze final model selection first.')
    target = root / 'reviews/negation.csv'
    if not target.exists():
        cfg, data = load(root / 'config.pkl'), load(root / 'data.pkl')
        pattern = re.compile(r'\b(?:not|never|no)\b', re.IGNORECASE)
        test = data['test']
        candidates = test.loc[test.premise.str.contains(pattern) | test.hypothesis.str.contains(pattern)]
        candidates = candidates.sample(n=min(cfg['negation_rows'], len(candidates)), random_state=cfg['sampling_seed'])
        rng, rows = np.random.default_rng(cfg['sampling_seed']), []
        for row in candidates.to_dict('records'):
            sides = [side for side in PAIR_SIDES if pattern.search(row[side])]
            side = sides[int(rng.integers(len(sides)))]
            edited = pattern.sub('', row[side], count=1)
            edited = re.sub(r'\s+', ' ', edited).strip()
            rows.append({'source_id': row['example_id'], 'side': side,
                'premise': edited if side == 'premise' else row['premise'],
                'hypothesis': edited if side == 'hypothesis' else row['hypothesis'],
                'original_label': LABELS[row['label']], 'revised_label': '', 'approved': '', 'notes': ''})
        target.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows, columns=NEGATION_REVIEW_COLUMNS).to_csv(target, index=False)
    return target


def prepare_reviews(root, mnli=None):
    """Prepare the unchanged MNLI sample and the separate negation review."""
    prepare_mnli(root, mnli)
    return prepare_negation(root).parent


def _approved_rows(rows, path, approval='approved', notes='notes'):
    decisions = rows[approval].astype(str).str.strip().str.lower()
    if not decisions.isin(['yes', 'no']).all():
        raise ValueError(f'Complete every {approval} cell in {path} with yes or no.')
    if (decisions.eq('no') & rows[notes].astype(str).str.strip().eq('')).any():
        raise ValueError(f'Give a rejection reason in {notes} for excluded rows in {path}.')
    accepted = rows.loc[decisions.eq('yes')].copy()
    if accepted.empty:
        raise ValueError(f'At least one yes in {approval} is required in {path}.')
    return accepted, int(decisions.eq('no').sum())


def _read_review(path, columns):
    if not path.is_file():
        raise ValueError(f'Generate and complete the review CSV first: {path}')
    text_columns = {name: str for name in columns if name != 'label'}
    rows = pd.read_csv(path, keep_default_na=False, dtype=text_columns)
    missing = set(columns) - set(rows.columns)
    if missing:
        raise ValueError(f'Missing review columns in {path}: {", ".join(sorted(missing))}')
    return rows


def _freeze_paraphrases(root, dev):
    path = root / 'input_paraphrases/paraphrased_inputs.csv'
    columns = ['example_id', 'label', 'premise_original', 'hypothesis_original',
               'premise_paraphrased', 'premise_approved', 'premise_notes']
    rows = _read_review(path, columns).set_index('example_id')
    dev = dev.set_index('example_id')
    if not rows.index.is_unique or not rows.index.isin(dev.index).all():
        raise ValueError('Each paraphrase row needs a unique example ID from SNLI dev.')
    originals = dev.loc[rows.index]
    if not rows.label.eq(originals.label).all():
        raise ValueError('Paraphrase review labels must match the source SNLI dev rows.')
    for side in PAIR_SIDES:
        if not rows[f'{side}_original'].eq(originals[side]).all():
            raise ValueError(f'Paraphrase review original {side} text must match SNLI dev.')
    accepted, rejected = _approved_rows(rows, path, 'premise_approved', 'premise_notes')
    original = originals.loc[accepted.index]
    edits = accepted.premise_paraphrased.str.strip()
    unchanged = edits.str.split().str.join(' ').eq(original.premise.str.split().str.join(' '))
    if edits.eq('').any() or unchanged.any():
        raise ValueError('Approved premise paraphrases must be nonempty and change the sentence.')
    modified = original.assign(premise=edits)
    return {'paraphrase_premise_original': original.reset_index()[PAIR_COLUMNS],
            'paraphrase_premise': modified.reset_index()[PAIR_COLUMNS],
            'review_counts': {'accepted_premise': len(accepted), 'rejected_premise': rejected}}


def _freeze_negation(root, test):
    path = root / 'reviews/negation.csv'
    rows = _read_review(path, NEGATION_REVIEW_COLUMNS)
    original_lookup = test.set_index('example_id')
    if not rows.source_id.is_unique or not rows.source_id.isin(original_lookup.index).all():
        raise ValueError('Each negation row needs a unique source ID from SNLI test.')
    negations, rejected = _approved_rows(rows, path)
    if not negations.revised_label.isin(LABELS).all():
        raise ValueError('Each accepted negation needs a canonical revised label.')
    originals = original_lookup.loc[negations.source_id].reset_index()
    for _, row in negations.iterrows():
        original = original_lookup.loc[row.source_id]
        if row.original_label != LABELS[original.label]:
            raise ValueError('Negation review original labels must match SNLI test.')
        if row.side not in PAIR_SIDES:
            raise ValueError('Edited side must be premise or hypothesis.')
        other = 'hypothesis' if row.side == 'premise' else 'premise'
        if not all(row[side].strip() for side in PAIR_SIDES):
            raise ValueError('Edited sentences cannot be empty.')
        if row[other] != original[other] or row[row.side].split() == original[row.side].split():
            raise ValueError('A negation edit must change only its recorded side.')
    modified = negations[['source_id', 'premise', 'hypothesis', 'revised_label']].rename(
        columns={'source_id': 'example_id', 'revised_label': 'label'})
    modified['label'] = modified.label.map({label: i for i, label in enumerate(LABELS)})
    return {'negation_original': originals[PAIR_COLUMNS],
            'negation_modified': modified.reset_index(drop=True),
            'review_counts': {'accepted_negations': len(negations), 'rejected_negations': rejected}}


def freeze_reviews(root, condition=None):
    """Freeze human-reviewed sets separately, leaving the MNLI sample independent."""
    root = Path(root)
    if condition is None:
        paraphrases = freeze_reviews(root, 'paraphrases')
        negation = freeze_reviews(root, 'negation')
        return {**paraphrases, **negation,
                'review_counts': {**paraphrases['review_counts'], **negation['review_counts']}}
    if condition not in ['paraphrases', 'negation']:
        raise ValueError(f'Unknown review condition: {condition}')
    path = root / 'reviews' / f'{condition}.pkl'
    if path.exists():
        return load(path)
    if not (root / 'selected/final.pkl').exists():
        raise ValueError('Freeze final model selection first.')
    data = load(root / 'data.pkl')
    frozen = (_freeze_paraphrases(root, data['dev']) if condition == 'paraphrases'
              else _freeze_negation(root, data['test']))
    save(path, frozen)
    return frozen


def load_robustness_split(root, stage, split):
    """Load exactly the frozen data expected by a planned prediction task."""
    if split not in ROBUSTNESS_SPLITS.get(stage, ()):
        raise ValueError(f'Unknown robustness split {split!r} for stage {stage!r}.')
    reviews = Path(root) / 'reviews'
    if stage == 'mnli':
        path = reviews / 'mnli.pkl'
        if not path.is_file():
            raise ValueError('Prepare the MNLI sample before planning prediction.')
        return load(path)
    path = reviews / REVIEW_ARTIFACTS[stage]
    if not path.is_file():
        raise ValueError(f'Complete and freeze the review before planning {stage}: {path}')
    return load(path)[split]


def robustness_summary(root, stage=None):
    """Report scores and compare edited pairs to their matched original predictions.

    Agreement requires the same valid label. A flip is any change of prediction,
    including to or from an invalid output. Both rates use all paired rows.
    """
    from .experiment import complete, records

    root = Path(root)
    if stage is not None and stage not in ROBUSTNESS_SPLITS:
        raise ValueError(f'Unknown robustness stage: {stage}')
    stages = [stage] if stage else [name for name in ROBUSTNESS_SPLITS if complete(root, name)]
    baselines = {'paraphrase_premise': 'paraphrase_premise_original',
                 'negation_modified': 'negation_original'}
    results = []
    for name in stages:
        rows = records(root, name, require_all=True)
        frames = {}
        for row in rows.itertuples(index=False):
            frame = load(root / 'runs' / row.id / 'predictions.pkl').set_index('example_id')
            if not frame.index.is_unique:
                raise ValueError(f'Prediction IDs must be unique in {row.id}.')
            frames[row.system, row.split] = frame
        for row in rows.itertuples(index=False):
            frame = frames[row.system, row.split]
            item = {'system': row.system, 'condition': row.split, 'accuracy': row.accuracy,
                    'macro_f1': row.f1, 'rows': len(frame), 'invalid_rate': row.invalid_rate}
            if row.split in baselines:
                original = frames[row.system, baselines[row.split]]
                if len(original) != len(frame) or not frame.index.isin(original.index).all():
                    raise ValueError(f'Prediction IDs differ across paired conditions for {row.id}.')
                original = original.loc[frame.index]
                same = frame.prediction.eq(original.prediction)
                gold_changed = frame.label.ne(original.label)
                item.update(agreement=float((same & frame.prediction.ge(0)).mean()),
                            flip_rate=float((~same).mean()),
                            accuracy_change=row.accuracy - float(original.prediction.eq(original.label).mean()))
                if row.split == 'negation_modified':
                    item['gold_label_change_rate'] = float(gold_changed.mean())
                elif gold_changed.any():
                    raise ValueError(f'Gold labels differ for paired paraphrase predictions in {row.id}.')
            results.append(item)
    return pd.DataFrame(results)
