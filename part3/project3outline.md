
# Project 3 overview of experiment and experiment design



1. Framing the task as a 0-shot and few-shot prompting:
    * What LLM are you using and why?

    LLama, because it is bigger; and the semantic classification task is subtle.

    * How do you frame classification as prompting? Do you prompt the model to generate the label or did you formulate classification as multiple-choice question, or else?

    Problem with generating label is that synonyms or similar labels might be missed out, and we can't manually review all datapoints. Problem with multiple choice is that simply screening for a letter can schew results. So we go for multiple choice with more sophisticated choice-labels, e.g., 'entailment', 'contradiction', 'neutral, etc. 

    * Does the instruction affect classification performance?

    Whether 0 or few-shot makes a difference in classification -- try all models and check for accuracy accross folds. We want to assess the following models: 0-shot; 1-shot for entailment; 3 examples for two orders: entailment-neutral-contradiction, and contradiction-neutral-entailment. So four models in total. 

    * Do the number, order or particular choice of the examples/demonstrations affect classification performance?

    For few-short prompting, test whether prompting with entailment, contradiction, or neutral relation affects classification performance. We expect maybe that one order will emerge as optimal, for example, showing entailment first, then contradiction, and then contradiction. Run over two different seeds. 

    For non-fine-tuned models, we assess performance as accuracy on CV initially. We then test performance of the best model on the devset.

    * Do sampling parameters used in generation affect classification performance?

    Sampling parameters: temperature is the only hyperparameter that makes sense to vary for us, so we test performance on the devset for the two best model prior models with 3 different temperature values.

    * These are some hyperparameters that need to be considered when employing an LLM for the task. You could even consider to extend your experiments to a different family of LLMs, and see whether they perform better (however, be considerate of the resources available to you; stick to a model of a similar size in terms of model parameters). 

    Use BERT small model, if needed. This uses both encoder and decoder.


2. Fine tuning:
    * What approach did you use and why? Can you sketch, briefly and intuitively, how this technique makes the fine tuning problem more computationally approachable with the resources you have access to?

    Read LoRA paper, but basically, you use a qwen model to learn small matrices that are added to the attention layers, not all parameters of the classification model. This should be evaluated on the base model on the devset which will be the llama model with 0-shot prompting.

    * What hyperparameters did you investigate and why? What impacts did you observe in resource consumption? What were the effects in classification performance? What tradeoffs did you settle for and why?

    We compare all models against the base 0-shot model which has hyperparameters 60k training dataset and LoRA rank 8; this model should be trained initially on the 60k subset of the training data. For CV estimation, we should do this for both rank 8 and rank 4 of LoRA, over two different seeds. We also do one run of CV on rank 8 for the 180k subset, and rank 16 on 60k subset. When the best model has been chosen based on CV performance (manually inspected), we do the following hyperparameter search on the devset: vary number of epochs; vary learning rate, top_k and top_p. We don't train all permutatations, but vary only one hyperparameter at a time. We will evaluate this on the hyperparameter search on the devset for SNLI, not the test set, which should be set aside for final evaluation. Use sacct and sstat and other snellius metrics to compare resource usage for different jobs. These jobs should run separately.

    %% main question is whether we need to do fine-tuning on CV folds, or whether we can make due with just fine-tuning on the devset.

    Alternative. Do a grid search on the devset. Train the base 0-shot model which has hyperparameters 60k training dataset and LoRA rank 8 on three-four different learning rates in a reasonable interval. Then pick the best learning rate, and vary rank with learning rate fixed (this is because the best rank can be confounded by learning rate). Choose number of epochs using a small pilot or citing literature. Also do a parallel experiment where dataset is 180k and rank=8 and learning rate is the best learning rate from the initial experiment. 

We manually inspect the results of CV and devset tuning to decide on best mode for compute.

3. Comparisons:
    * How do the different LLM-based approaches compare? How are you keeping an eye on experimental uncertainty? 

    Reusing same 60,000 subset of data as in project1. We can also try with 180,000 subset of data, as in rerun experiment 2. Reusing seeds from exp2 as well. 

    * Any serious discussion should also take into account the resource perspective (tradeoffs between improved classification and increased demand for resources).

    Submit tasks as separate jobs to keep track of compute resources for every job. Then plot computing resources against accuracy and increase in accuracy. Estimates for this should be given for previous projects as well (how to obtain?).

    * How about comparisons to the techniques from Projects 1 and 2?
    * You now have a lot of results to consider, think of appropriate ways to display them and support meaningful discussions.

    Confusion matrices on the 60k subsets.


4. In most instances, LLM-based approaches should be motivated by much more than some improved accuracy or F1. To even begin to make a case for the costs and broader impact of LLMs, we need to at a minimum be able to show that these LLM-based approaches achieve something that earlier approaches were not likely to achieve. What could that be?


    * In the tutorial we investigate domain shift. You should investigate that too. How did you obtain out-of-domain data (if you cannot find relevant OOD data, feel free to construct some, even a small sample, but give it some thought, motivate your choices and be critical about the quality of your data)? What did you observe in terms of classification performance?

    Use a small subset of the GLUE MNLI (sample as in tutorial). 

    * We also investigated the case of robustness to pharaphrastic variation. You should investigate that too. What paraphrasing approach did you use for your task? Does it seem to work well / did you attempt to evaluate it? What was the impact of paraphrastic variation in your classifiers?

    We use the DIPPER model as in the tutorial trained specifically to paraphrase, and paraphrase only the premise of 100 datapoints from each class; we use the fine-tuned model and the zero-shot model and compare models. 

    * Is there another way in which you could stress test your models further? Motivate another form of 'stress/robustness test' (another form of domain shift, or some other form of unexpected variation, or even an 'adversarial attack') and see how/if your approach holds up. Why did you choose this specific test? How did you operationalise it? And what did you observe?

    We saw last time on the LSTM model that negation-mismatch was a strong predictor of accuracy. So this time, we can remove negations in either premise or hypothesis randomly for some datapoints.
