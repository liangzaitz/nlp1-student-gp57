import os
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from datasets import load_dataset


def evaluate_predictions(output_path, model_name, instruction_type, print_results=True):
    """A function that processes the predictions given the path you have used to save 
    the predictions and the model name and instruction type you have used,
    and returns the classification scores for each assessed fold"""
    predictions = os.listdir(output_path)
    predictions = [p for p in predictions if (model_name + "_") in p and instruction_type in p]

    #Load predictions
    predictions_list = [(p.split("_")[-1].replace(".json", ""),json.load(open(f"{output_path}/{p}", "r"))) for p in predictions]
    
    dict_performance = {}
    p = []
    for i in range(len(predictions_list)):
        fold, predictions = predictions_list[i]
        p.append(predictions)

        preds = []
        gold = []
        for v in predictions.values():
            preds.append(v["predicted_label"])
            gold.append(v["label"])

        dict_performance[fold] = {
            "accuracy": accuracy_score(gold, preds),
            "precision": precision_score(gold, preds, average="macro"),
            "recall": recall_score(gold, preds, average="macro"),
            "f1": f1_score(gold, preds, average="macro")
        }
    
    if print_results:
        for fold, result in dict_performance.items():
            print(f"Fold {fold}:")
            print(f"Accuracy: {result['accuracy']}")
            print(f"Precision: {result['precision']}")
            print(f"Recall: {result['recall']}")
            print(f"F1: {result['f1']}")
            print("--------------------------------")
        
    return dict_performance


# SNLI additions: tutorial evaluate_predictions remains available above.
def score_predictions(frame):
    """Three fixed classes; invalid (-1) outputs are incorrect and retained."""
    from sklearn.metrics import classification_report, confusion_matrix
    gold, pred = frame['label'].astype(int), frame['prediction'].astype(int)
    return {
        'accuracy': accuracy_score(gold, pred),
        'precision': precision_score(gold, pred, labels=[0, 1, 2], average='macro', zero_division=0),
        'recall': recall_score(gold, pred, labels=[0, 1, 2], average='macro', zero_division=0),
        'f1': f1_score(gold, pred, labels=[0, 1, 2], average='macro', zero_division=0),
        'invalid_rate': float(pred.eq(-1).mean()),
        'class_report': classification_report(gold, pred, labels=[0, 1, 2],
            target_names=['entailment', 'neutral', 'contradiction'], output_dict=True, zero_division=0),
        # Fourth prediction column shows invalid outputs; no gold class is invalid.
        'confusion': confusion_matrix(gold, pred, labels=[0, 1, 2, -1])[:3],
    }


def save_figure(figure, directory, name):
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'pdf']:
        figure.savefig(directory / f'{name}.{extension}', dpi=180, bbox_inches='tight')


def confusion_plot(frame, title):
    import matplotlib.pyplot as plt
    import numpy as np
    from .snli import LABELS
    counts = score_predictions(frame)['confusion']
    shares = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(shares, vmin=0, vmax=1, cmap='Blues')
    for i, j in np.ndindex(counts.shape):
        ax.text(j, i, f'{shares[i,j]:.1%}\n(n={counts[i,j]})', ha='center', va='center',
                color='white' if shares[i,j] > .5 else 'black', fontsize=9)
    ax.set(xticks=range(4), xticklabels=LABELS + ['invalid'], yticks=range(3),
           yticklabels=LABELS, xlabel='Predicted label', ylabel='Gold label', title=title)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig


def paired_comparison(a, b, folds=5, rope=.005):
    """Tutorial-style correlated-t approximation for paired CV accuracy B - A."""
    import numpy as np
    from scipy.stats import t
    difference = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if len(difference) < 2 or not np.isfinite(difference).all():
        raise ValueError('Need finite matched fold scores.')
    mean = difference.mean()
    scale = np.sqrt((1 / len(difference) + 1 / (folds - 1)) * difference.var(ddof=1))
    if scale == 0:
        return {'difference': mean, 'low': mean, 'high': mean,
                'p_better': float(mean > rope), 'p_equivalent': float(abs(mean) <= rope)}
    posterior = t(df=len(difference)-1, loc=mean, scale=scale)
    low, high = posterior.ppf([.025, .975])
    return {'difference': mean, 'low': low, 'high': high,
            'p_better': 1-posterior.cdf(rope),
            'p_equivalent': posterior.cdf(rope)-posterior.cdf(-rope)}
