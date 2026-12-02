
# Project 3 overview of experiment and experiment design

Save training dataset and predictions in organised folders as pkl files using the project3 folder structure as a model, so that results can later be reinspected. Reuse scripts like generate.py from the project 3 folder as much as possible. Clearly demarcate batch job scripts in the notebook like in the tutorial, and save in a folder called "batch scripts", so that these can be submitted in bulk but manually. 

1. Framing the task as a 0-shot and few-shot prompting:
    * What LLM are you using and why?

    LLama, because it is bigger; and the semantic classification task is subtle. Specifically, we are using the llama-3b-instruct supported in this course, as per the tutorial.

    * How do you frame classification as prompting? Do you prompt the model to generate the label or did you formulate classification as multiple-choice question, or else?

    Problem with generating label is that synonyms or similar labels might be missed out, and we can't manually review all datapoints. Problem with multiple choice is that simply screening for a letter can schew results. So we go for multiple choice with more sophisticated choice-labels, e.g., 'entailment', 'contradiction', 'neutral, etc. 

    * Does the instruction affect classification performance?

    Whether 0 or few-shot makes a difference in classification -- try all models and check for accuracy accross folds. We want to assess the following models: 0-shot; 1-shot for entailment; 3 examples for two orders: entailment-neutral-contradiction, and contradiction-neutral-entailment. So four models in total. 

    * Do the number, order or particular choice of the examples/demonstrations affect classification performance?

    For few-short prompting, test whether prompting with entailment, contradiction, or neutral relation affects classification performance. We expect maybe that one order will emerge as optimal, for example, showing entailment first, then contradiction, and then contradiction. Run over two different seeds. 

    For non-fine-tuned models, we assess performance as accuracy on CV initially. We then test performance of the best model on the devset.

    * Do sampling parameters used in generation affect classification performance?

    Sampling parameters: test temperature, top_p, and top-k for 2 different reasonable values each, for the 0-shot base model. 

    Produce plots as in tutorial 3, but use accuracy and precision as main metrics, not precision and recall.

    * These are some hyperparameters that need to be considered when employing an LLM for the task. You could even consider to extend your experiments to a different family of LLMs, and see whether they perform better (however, be considerate of the resources available to you; stick to a model of a similar size in terms of model parameters). 

    We do not code this in the first place, so skip for now. Use BERT small model, if needed. This uses both encoder and decoder. 


2. Fine tuning:
    * What approach did you use and why? Can you sketch, briefly and intuitively, how this technique makes the fine tuning problem more computationally approachable with the resources you have access to?

    Read LoRA paper, but basically, you use a qwen model to learn small matrices that are added to the attention layers, not all parameters of the classification model. This should be evaluated on the base model on the devset which will be the llama model with 0-shot prompting.

    * What hyperparameters did you investigate and why? What impacts did you observe in resource consumption? What were the effects in classification performance? What tradeoffs did you settle for and why?

    We do a full 5-fold CV grid comparisons for the following model configurations. Always use base 0-shot model with best hyperparameters decided in question 1. Then over 2 seeds of 60K subsets of the training data (these subsets should be the same as in project 2, with one subset being the same as in project 1) where the data is cleaned in the same way as in project 1, we train the following LoRA models: rank 4, rank 8, rank 16; learning rates 1e-4, 2e-4, and 5e-5. So 18 CV models in total. 
    These models should be programmed so that the training can run in parallel on GPU on Snellius; and we can submit all trainings as batches, where we keep track of computational costs for each model training. 

    As a side-experiment, we additionally train 2 models on a 180k subset of the training data on rank 4 and rank 8, with the learning rates are chosen as the best learning rates in the 60K training rounds. Again, we should be able to train in parallel. 

    We asses the computational costs versus accuracy of each model. So we need some visualizations of CV results for each model that e.g., show accuracy/computational cost (choose some metric available on Snellius, like sacct, etc.). This should be a clearly defined metric.

    We then do hyperparameter tuning of learning rate, epoch, temperature, and alpha on the devset for the two best-performing models with distinct LoRA ranks, according to the accuracy-for-compute metric (and not just accuracy). Choose one model as the best fine-tuned model based on accuracy on the devset here.

Finally, evaluate the following models on the test set: the highest-accuracy 0-shot model, the highest-accuracy few-shot model with the optimal parameters from the hyperparameter tuning of the 0-shot model, and the best LoRA fine-tuned model. We want confusion matrices for the test set, to be saved as distinct pictures.

3. Comparisons:
    * How do the different LLM-based approaches compare? How are you keeping an eye on experimental uncertainty? 

    Reusing same 60,000 subset of data as in project1. We can also try with 180,000 subset of data, as in rerun experiment 2. Reusing seeds from exp2 as well. 

    * Any serious discussion should also take into account the resource perspective (tradeoffs between improved classification and increased demand for resources).

    Submit tasks as separate jobs to keep track of compute resources for every job. Then plot computing resources against accuracy and increase in accuracy. Estimates for this should be given for previous projects as well (how to obtain?).

    * How about comparisons to the techniques from Projects 1 and 2?
    * You now have a lot of results to consider, think of appropriate ways to display them and support meaningful discussions.

    Confusion matrices on the 60k subsets, and the test set for the best performing model on the 60k training data.


4. In most instances, LLM-based approaches should be motivated by much more than some improved accuracy or F1. To even begin to make a case for the costs and broader impact of LLMs, we need to at a minimum be able to show that these LLM-based approaches achieve something that earlier approaches were not likely to achieve. What could that be?


    * In the tutorial we investigate domain shift. You should investigate that too. How did you obtain out-of-domain data (if you cannot find relevant OOD data, feel free to construct some, even a small sample, but give it some thought, motivate your choices and be critical about the quality of your data)? What did you observe in terms of classification performance?

    Use a small subset of the GLUE MNLI (sample as in tutorial). 

    * We also investigated the case of robustness to pharaphrastic variation. You should investigate that too. What paraphrasing approach did you use for your task? Does it seem to work well / did you attempt to evaluate it? What was the impact of paraphrastic variation in your classifiers?

    We use the DIPPER model as in the tutorial trained specifically to paraphrase, and paraphrase only the instruction prompt; we use the fine-tuned model. This is evaluated on the test set as well.

    * Is there another way in which you could stress test your models further? Motivate another form of 'stress/robustness test' (another form of domain shift, or some other form of unexpected variation, or even an 'adversarial attack') and see how/if your approach holds up. Why did you choose this specific test? How did you operationalise it? And what did you observe?

    We saw last time on the LSTM model that negation-mismatch was a strong predictor of accuracy. So this time, we can remove negations in either premise or hypothesis randomly for some 
