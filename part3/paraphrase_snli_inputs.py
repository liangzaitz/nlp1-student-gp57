"""Generate class-balanced SNLI premise paraphrases for manual review."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


MODEL = "kalpeshk2011/dipper-paraphraser-xxl"
SETTINGS = {
    "lex_diversity": 40,
    "order_diversity": 20,
    "do_sample": True,
    "top_p": 0.75,
    "top_k": 50,
    "max_new_tokens": 256,
}


def generate(root, output_dir, samples_per_class, seed):
    """Write all generation artifacts together after rewriting the premises."""
    from .utils.snli import LABELS, load, save

    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}. Choose a new output directory.")

    dev = load(root / "data.pkl")["dev"]
    counts = dev["label"].value_counts().reindex(range(len(LABELS)), fill_value=0)
    if not 0 < samples_per_class <= counts.min():
        raise ValueError(f"Expected 1 to {counts.min()} samples per class, got {samples_per_class}.")
    sampled = dev.groupby("label").sample(n=samples_per_class, random_state=seed)
    print("Sampled class counts:")
    print(sampled["label"].value_counts().sort_index())

    import nltk
    import pandas as pd
    from transformers import set_seed

    from .utils.paraphrase import DipperParaphraser, _NLTK_DATA

    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
    except LookupError:
        nltk.download("punkt_tab", download_dir=_NLTK_DATA, quiet=True, raise_on_error=True)

    set_seed(seed)
    paraphraser = DipperParaphraser(model=MODEL)
    rows = []
    for i, row in enumerate(sampled.itertuples(index=False), start=1):
        print(f"Paraphrasing {i}/{len(sampled)}")
        label = int(row.label)
        rows.append({
            "example_id": row.example_id,
            "label": label,
            "label_name": LABELS[label],
            "premise_original": row.premise,
            "hypothesis_original": row.hypothesis,
            "premise_paraphrased": paraphraser.paraphrase(row.premise, **SETTINGS).strip(),
            "premise_approved": "",
            "premise_notes": "",
        })

    result = pd.DataFrame(rows)
    metadata = {
        "source_split": "dev",
        "samples_per_class": samples_per_class,
        "total_examples": len(result),
        "seed": seed,
        "paraphraser": MODEL,
        **SETTINGS,
        "paraphrased_fields": ["premise"],
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "generated"
        staged.mkdir()
        save(staged / "paraphrased_inputs.pkl", result)
        result.to_csv(staged / "paraphrased_inputs.csv", index=False)
        (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staged.rename(output_dir)
    print(f"Saved {len(result)} examples to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("PROJECT3_RUN"),
                        help="Existing run directory containing data.pkl. Defaults to PROJECT3_RUN.")
    parser.add_argument("--samples-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path,
                        help="New directory for output. Defaults to <root>/input_paraphrases.")
    args = parser.parse_args()
    if args.root is None:
        parser.error("Pass --root or set PROJECT3_RUN.")
    output_dir = args.output_dir or args.root / "input_paraphrases"
    generate(args.root, output_dir, args.samples_per_class, args.seed)


if __name__ == "__main__":
    main()
