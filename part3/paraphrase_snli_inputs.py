from pathlib import Path
import json
import pickle
import pandas as pd

from part3.utils.paraphrase import DipperParaphraser

RUN = Path("/scratch-shared/scur0565/project3/qwen-r816")
OUT = RUN / "input_paraphrases"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
SAMPLES_PER_CLASS = 100

with open(RUN / "data.pkl", "rb") as f:
    data = pickle.load(f)

dev = data["dev"].copy()

# Sample equally from all three SNLI classes.
sampled = (
    dev.groupby("label", group_keys=False)
       .sample(n=SAMPLES_PER_CLASS, random_state=SEED)
       .reset_index(drop=True)
)

print("Sampled class counts:")
print(sampled["label"].value_counts().sort_index())

# Load DIPPER.
paraphraser = DipperParaphraser()

rows = []
for i, row in sampled.iterrows():    print(f"Paraphrasing {i + 1}/{len(sampled)}")

    premise_para = paraphraser.paraphrase(
        row["premise"],
        lex_diversity=40,
        order_diversity=20,
        do_sample=True,
        top_p=0.75,
        top_k=50,
        max_new_tokens=256,
    )

    hypothesis_para = paraphraser.paraphrase(
        row["hypothesis"],
        lex_diversity=40,
        order_diversity=20,
        do_sample=True,
        top_p=0.75,
        top_k=50,
        max_new_tokens=256,
    )

    rows.append({
        "example_id": row["example_id"],
        "label": int(row["label"]),
        "premise_original": row["premise"],
        "hypothesis_original": row["hypothesis"],
        "premise_paraphrased": premise_para,
        "hypothesis_paraphrased": hypothesis_para,
    })

result = pd.DataFrame(rows)

with open(OUT / "paraphrased_inputs.pkl", "wb") as f:
    pickle.dump(result, f)

result.to_csv(OUT / "paraphrased_inputs.csv", index=False)

metadata = {
    "source_split": "dev",
    "samples_per_class": SAMPLES_PER_CLASS,
    "total_examples": len(result),
    "seed": SEED,
    "paraphraser": "kalpeshk2011/dipper-paraphraser-xxl",
    "lex_diversity": 40,
    "order_diversity": 20,
    "paraphrased_fields": ["premise", "hypothesis"],
}

with open(OUT / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"Saved {len(result)} examples to {OUT}")
print(f"Saved {len(result)} examples to {OUT}")
