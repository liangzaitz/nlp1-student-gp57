# Project 3: experiment design

Implementation: [project.ipynb](project.ipynb), with setup and batch instructions in [README.md](README.md).

## Task, implementation, and artifacts

Continue the SNLI natural language inference task from Projects 1 and 2: given a premise and hypothesis, predict `entailment`, `neutral`, or `contradiction`. Investigate whether LLM prompting and parameter-efficient adaptation improve accuracy and robustness enough to justify their computational costs.

Reuse the `part3` utilities, including `generate.py` and `fine_tuning.py`, adapting their tutorial news-classification assumptions to SNLI. Clearly identify batch-job stages in the notebook, following the tutorial. Save submission scripts in `part3/batch scripts/` so that jobs can be submitted manually in bulk and run independently on Snellius GPUs.

Save cleaned datasets, fold assignments, predictions, and analysis results in organised folders as `.pkl` files. Save adapters and tokenizers in their native formats. Retain example IDs, exact prompts and demonstrations, seeds, hyperparameters, checkpoints, timings, and Slurm job identifiers. Use distinct run paths to avoid parallel jobs overwriting artifacts. Save figures separately for later inspection and reporting.

## Data and evaluation protocol

Use **one fixed, approximately 60,000-pair subset of official SNLI training data**, sampled with seed 0 while keeping complete premise groups. Its exact size may differ slightly from 60,000. Reuse the verified Project 2 training-only subset and example IDs where possible. Apply Project 1's cleaning rules, but verify split membership: its development pool combined official training and validation, so its sample cannot automatically be reused while reserving official validation for dev tuning. Document any necessary differences from earlier samples.

Run **five grouped folds for each of seeds 0 and 3**, following Project 2. These are two CV repetitions on the same subset, not two separately sampled subsets. Use the corresponding seed for model initialisation, demonstration sampling, and batch shuffling, recording these roles separately. Share fold assignments across candidates. Keep examples with the same premise in the same fold and check cross-split premise overlap under the established cleaning policy.

| Data | Purpose | Permitted use |
| --- | --- | --- |
| Fixed training-only 60k subset | Pilots, demonstrations, and adapter training | Fit on training portions; evaluate on held-out pilot/CV portions |
| Official SNLI validation (dev) | Choose shortlisted settings and checkpoints | Evaluate predictions; no gradient updates or demonstrations |
| Official SNLI test | Final evaluation | Evaluate frozen model, prompt, and decoding choices |
| Fixed MNLI sample and stress-test examples | Final robustness analysis | Evaluate frozen choices without further adaptation |

Use grouped pilot splits inside the training subset to check the pipeline, establish an epoch budget, and investigate decoding before the main CV stage. Do not select CV checkpoints using the scored fold: use the fixed pilot-selected epoch budget. Pilot and CV selection scores are exploratory; final generalisation claims rely on held-out evaluation. Disclose earlier projects' use of SNLI test when interpreting comparisons.

**No full-60k training run is required before CV.** Each LoRA CV fit trains a fresh adapter on four folds (approximately 48k pairs) and evaluates on the remaining fold (approximately 12k). Full-60k training follows CV for the shortlisted dev-stage trials.

## 1. Zero-shot and few-shot prompting

### Model and classification format

Use `llama-3b-instruct`, corresponding to `meta-llama/Llama-3.2-3B-Instruct`, for both prompting and LoRA adaptation. Its larger size than the tutorial's Qwen model motivates investigating it for subtle semantic classification; whether that helps is an empirical question.

Llama and Qwen are pretrained model families. LoRA is an adaptation method applicable to either; it does not require Qwen. Using Llama throughout allows comparison against the same untuned backbone. Additional model families are outside the initial implementation scope.

Present the premise and hypothesis with explicit definitions of the three allowed labels. Require exactly one canonical label. Parse labels strictly after defined whitespace/case normalisation, rather than matching a letter or arbitrary substring. Retain raw responses and count invalid outputs as incorrect, reporting their rate separately. Apply the same output-handling policy to all candidates.

### Prompt configurations

Compare four configurations:

1. Zero-shot, with no demonstrations.
2. One-shot, with one entailment demonstration.
3. Three-shot, ordered entailment → neutral → contradiction.
4. Three-shot, ordered contradiction → neutral → entailment.

For each seed/fold, draw demonstrations only from that fold's training portion. Use the same three examples for both three-shot orders, and reuse their entailment example for one-shot, controlling example identity. Record demonstration IDs. The two seeds provide a limited check of example-choice and fold sensitivity; this design does not separately compare one-shot demonstrations of every class.

Score configurations on held-out CV folds and report paired results and uncertainty. Prompting does not update model weights; training folds supply few-shot demonstrations. At a fixed decoding policy, zero-shot predictions can be generated once per example and reused across fold aggregations.

Select the strongest few-shot configuration by mean CV accuracy across both repetitions. Evaluate the selected zero-shot and few-shot systems on dev using training-only demonstrations. Reuse those demonstration IDs for final test evaluation. Keep baseline prompt and decoding choices fixed after selection.

### Initial decoding study and freezing policy

Before main CV, conduct a small zero-shot decoding study on a fixed, grouped held-out pilot portion of the training subset. Compare greedy decoding with this full sampling grid:

| Parameter | Proposed pilot values |
| --- | --- |
| Temperature | 0.2, 0.7 |
| `top_p` | 0.9, 1.0 |
| `top_k` | 0 (disabled), 50 |

This gives eight sampling configurations plus a greedy reference. Use sampling seeds 0 and 3 and identical pilot examples. Finalise pilot sample size and values before running the study. Select by mean pilot accuracy, preferring greedy decoding in an exact tie.

Sampling controls affect predictions only when sampling is enabled. For greedy decoding use `do_sample=False` and one beam; do not interpret temperature or filtering values as active controls. If greedy wins, record `top_p=1.0` and `top_k=0` as the fixed filtering settings for the later temperature study.

Freeze the selected decoding policy for the main prompting comparisons and LoRA CV. Transferring the zero-shot policy to few-shot is a controlled choice, not a claim that it is optimal for few-shot. Final LoRA dev-stage temperature tuning is an **explicit exception** to this freeze; `top_p` and `top_k` remain fixed there.

Produce tutorial-style comparison plots, using accuracy as the primary metric and macro-precision as the main supporting metric. Also retain macro-F1, class reports, and invalid-output rates.

## 2. LoRA fine-tuning and hyperparameter selection

### Method

Apply ordinary LoRA to the same pretrained Llama checkpoint. Freeze its original weights and train low-rank adapter matrices in the attention projections. Start each candidate with a fresh adapter; do not continue adapters across ranks, learning rates, alpha settings, or folds. Use the zero-shot instruction format with the correct canonical label as the supervised target.

LoRA reduces trainable parameters and optimiser state, but still requires computation through the base model. Each independent fit therefore has meaningful GPU cost. See the [LoRA paper](https://arxiv.org/abs/2106.09685) and [PEFT LoRA reference](https://huggingface.co/docs/peft/package_reference/lora).

### Initial rank × learning-rate CV grid

| Setting | Values |
| --- | --- |
| LoRA rank | 4, 8, 16 |
| Learning rate | 5e-5, 1e-4, 2e-4 |
| CV/model seeds | 0, 3 |
| Grouped folds per seed | 5 |

This gives **nine hyperparameter configurations, 18 configuration/seed CV experiments, and 90 independent adapter fits**. Use the common pilot-selected epoch budget and frozen decoding policy. Hold batch size, target modules, dropout, optimiser settings, and other training choices fixed and record them.

Ordinary LoRA scales its adapter update by `alpha / rank`. Hold that ratio at 2 during CV: rank 4 uses alpha 8, rank 8 uses alpha 16, and rank 16 uses alpha 32. This controls explicit scaling while comparing rank; it is a starting convention, not a claim of optimality. Keep rank-stabilised LoRA disabled.

Submit each fit as an independently identifiable job or independently logged array task. Jobs may run concurrently subject to the allocation. Record computational cost for each fit and its held-out prediction stage separately.

### Compute-aware shortlist

Keep resource comparisons simple: use **accuracy and elapsed job time** as separate measurements. Run all compared candidates on the same GPU type with one GPU per fit and matched CPU/memory allocations. Record actual runtime from `sacct` (`ElapsedRaw`, in seconds), rather than the requested time limit or queue waiting time. Save the corresponding `job-statistics` report and job state. Available memory figures are supporting information, not part of the selection score.

Use consistent job boundaries so that setup, training, checkpoint saving, and evaluation are included in the same way across candidates. Record training-job runtime and prediction-job runtime separately; report prediction time per 1,000 examples for inference comparisons. For the overall experiment budget, sum job runtimes, including failed attempts separately. With one identical GPU per job, this also describes the total GPU allocation time, even when jobs run in parallel. Count each allocation or array task once, not again for its job steps.

Plot mean CV accuracy against mean training-job runtime across the ten seed/fold runs. Show fold/seed variability so that small timing differences are not overinterpreted. No combined accuracy/runtime score is needed.

For each rank, identify its highest-mean-CV-accuracy learning rate, breaking exact ties by shorter mean training-job runtime and then lower learning rate. Shortlist:

1. The overall accuracy leader.
2. The fastest candidate of a different rank whose mean accuracy is within **0.5 percentage points** of the leader; break runtime ties by higher accuracy and then lower rank.

If no other rank meets the tolerance, take the highest-accuracy candidate of another rank and explicitly report that the tolerance was not met. The tolerance is a project judgement, not a significance threshold; interpret it alongside paired uncertainty.

### Dev tuning: alpha, epoch, and temperature

For the two shortlisted configurations, **freeze rank and learning rate**. Train fresh adapters on all of the fixed 60k subset and use official dev only for evaluation and selection.

1. Compare alpha values `rank`, `2 × rank`, and `4 × rank`. Each alpha requires fresh training. Changing the multiplier on an existing adapter at inference would be a different experiment.
2. Train to the pilot-defined maximum epoch budget, saving checkpoints after each epoch. Evaluate dev accuracy at those checkpoints with the common frozen decoding policy. This investigates epoch count without training separately for every stopping epoch.
3. Use training seeds 0 and 3. Two shortlisted configurations × three alpha choices × two seeds gives **12 new training runs**, each supplying multiple checkpoints. Choose each shortlist entry's alpha and epoch by mean dev accuracy across seeds; break exact ties by fewer epochs and then smaller alpha.
4. For the selected alpha/epoch checkpoints, compare greedy decoding and sampling temperatures 0.2 and 0.7, keeping the initial study's `top_p` and `top_k` fixed. Use matched sampling seeds for paired comparisons. These prediction runs require no weight training.
5. Select the final rank/learning-rate/alpha/epoch/decoding configuration by mean dev accuracy across the prescribed seeds. Break exact ties by lower measured training cost and then lower inference cost. Do not choose a favourable individual seed: retain both runs and designate seed 0 as the primary model.

This staged search does not test every alpha/epoch/temperature interaction. CV rank/learning-rate conclusions are conditional on initial alpha scaling and decoding. Dev scores are selection scores, not unbiased final estimates.

### Training-size side experiment

Construct a fixed, approximately 180k complete-premise-group subset of eligible official training data containing the 60k subset. Use sampling seed 0 and record membership.

Run **two additional full-subset fits**, at ranks 4 and 8, using each rank's best learning rate from the 60k CV. Use seed 0, `alpha = 2 × rank`, the fixed CV epoch budget, and the same decoding policy. Compare against full-60k fits with these exact settings, reusing matching saved runs or scheduling matching controls. Score both sizes on the same dev examples and compare training and inference costs.

These are two 180k fits, not two extra repeated CV grids. Treat this as a descriptive data-size comparison, separate from the main 60k selection procedure. Count any required 60k controls in the compute budget. Main final-model selection remains based on the 60k protocol above.

## 3. Final evaluation and comparisons

After freezing decisions, evaluate on official SNLI test:

1. The selected zero-shot Llama baseline.
2. The selected few-shot Llama configuration, using shared baseline decoding and fixed training-only demonstrations.
3. The best dev-selected LoRA-adapted Llama configuration.

For LoRA, evaluate both prescribed training seeds to report variability, with seed 0 as the primary run. Do not update weights on dev, merge dev into training, or change settings after inspecting test predictions. Saved full-60k dev-stage checkpoints can be used directly.

Report accuracy, macro-precision, macro-F1, per-class results, and invalid-output rates. Save distinct confusion-matrix pictures for each final system. CV confusion matrices must use out-of-fold predictions, aggregated separately for each seed. Report paired score differences, acknowledging dependent folds and the limited information from two repetitions.

Compare with Projects 1 and 2, documenting differences in training size, data pools, selection rules, and hardware. Reuse reliable earlier timings; label estimates and missing measurements explicitly. Plot accuracy against training and inference costs, reporting total search cost separately. Cross-project comparisons are contextual when protocols differ.

## 4. Final robustness analysis

Run robustness checks at the end on the **best dev-selected, tuned model**, with primary seed 0. Freeze weights, checkpoint, prompts, and decoding before inspecting outcomes. Do not select another winner or tune settings from robustness results.

Also evaluate the frozen zero-shot Llama baseline on the same applicable examples. This adds inference rather than another fine-tuning search and supports comparisons of adaptation. Include earlier models on the same input transformations where feasible, with limitations disclosed. A winner-only analysis establishes that model's robustness; broader superiority claims require matched baselines.

### Domain shift

Use a small, reproducible GLUE MNLI evaluation sample. Specify its split, sample size, sampling seed, class balance, and canonical label mapping before prediction. Choose a split with available gold labels; do not assume numerical label IDs match SNLI. Retain source IDs. Compare the selected model and zero-shot baseline on identical examples without fitting to MNLI.

### Instruction paraphrases

Use DIPPER to paraphrase **only the task instruction**, preserving premise/hypothesis inputs, allowed label strings, and label meanings. Generate and manually inspect a small fixed paraphrase set before final test evaluation. Reject meaning-changing instructions by a predefined semantic check, not by their model accuracy. Adapt the tutorial script, which currently paraphrases input texts.

Evaluate the selected model and zero-shot baseline on identical SNLI test examples under the original instruction and each paraphrase. Report accuracy changes and prediction agreement/flip rates; consistency alone does not establish correctness. Do not select a preferred instruction based on test outcomes.

### Negation perturbations

Build on Project 2's observed association between negation mismatch and correctness. Define a small, seeded test sample and remove negation from either premise or hypothesis where a grammatical transformation is possible. Record original IDs, edited side, transformation, and original and revised labels.

Removing negation can change the correct NLI relationship. Manually validate transformed examples and their labels before model evaluation. Exclude ambiguous/ungrammatical cases under a documented rule and retain exclusion reasons and counts. Report accuracy on original and modified examples alongside the zero-shot baseline. Do not treat prediction changes as failures when the correct label also changes.

## 5. Discussion of mitigation

Use robustness findings to motivate at least one reliability improvement beyond collecting attack-specific training data. One discussion candidate is flagging examples for human review when a fixed set of meaning-preserving instruction paraphrases yields conflicting labels. Explain why disagreement could reveal sensitivity, why agreement can still be wrong, and the extra inference cost. Any operational threshold would need development evidence rather than selection on final test outcomes. Empirically implementing a mitigation is optional, following the assignment's extra-mile exercise.
