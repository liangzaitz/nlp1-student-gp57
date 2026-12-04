"""LoRA training, adapted from the supplied FineTuning tutorial class.

Uses Transformers Trainer directly to keep completion-only supervision explicit.
Heavy GPU execution is dispatched by ``python -m part3.experiment run``.
"""
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainerCallback, TrainingArguments, DataCollatorForSeq2Seq)
from .snli import MODEL_IDS, chat_messages, save


def _ids(output):
    """Token ids from apply_chat_template, whether it returns a list or a BatchEncoding."""
    return output["input_ids"] if hasattr(output, "keys") else output


def tokenize_example(tokenizer, row, max_length):
    prefix = _ids(tokenizer.apply_chat_template(chat_messages(row), tokenize=True,
                                                add_generation_prompt=True, return_dict=True))
    complete = _ids(tokenizer.apply_chat_template(chat_messages(row, target=True), tokenize=True,
                                                  add_generation_prompt=False, return_dict=True))
    if complete[:len(prefix)] != prefix:
        raise ValueError('Chat template does not preserve the supervised prompt prefix.')
    if len(complete) > max_length:
        raise ValueError(f'Example {row["example_id"]} exceeds max_length; increase the limit.')
    return {'input_ids': complete, 'attention_mask': [1] * len(complete),
            'labels': [-100] * len(prefix) + complete[len(prefix):]}


def tokenize_frame(tokenizer, frame, max_length):
    """Batch tokenisation avoids two separate tokenizer calls for every pair."""
    messages = [chat_messages(row, target=True) for row in frame.to_dict('records')]
    prefixes = _ids(tokenizer.apply_chat_template([m[:-1] for m in messages], tokenize=True,
                                                  add_generation_prompt=True, return_dict=True))
    complete = _ids(tokenizer.apply_chat_template(messages, tokenize=True,
                                                  add_generation_prompt=False, return_dict=True))
    if not (len(prefixes) == len(complete) == len(frame)):
        raise ValueError('Tokenised batch size does not match the number of examples.')
    rows = []
    for example_id, prefix, tokens in zip(frame.example_id, prefixes, complete):
        if tokens[:len(prefix)] != prefix or len(tokens) > max_length:
            raise ValueError(f'Check chat prefix / max_length for example {example_id}.')
        rows.append({'input_ids': tokens, 'attention_mask': [1] * len(tokens),
                     'labels': [-100] * len(prefix) + tokens[len(prefix):]})
    return Dataset.from_list(rows)


class EpochAdapters(TrainerCallback):
    def __init__(self, path, tokenizer):
        self.path, self.tokenizer = Path(path), tokenizer

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero:
            directory = self.path / f'epoch-{round(state.epoch)}'
            model.save_pretrained(directory)
            self.tokenizer.save_pretrained(directory)


class FineTuning:
    def __init__(self, device='cuda', model_name='qwen-0.5b-instruct', use_bf16=True,
                 model=None, tokenizer=None):
        self.device = device
        self.use_bf16 = use_bf16 and str(device).startswith('cuda')
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(MODEL_IDS[model_name])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'right'
        self.model = model if model is not None else AutoModelForCausalLM.from_pretrained(
            MODEL_IDS[model_name], torch_dtype=torch.bfloat16 if self.use_bf16 else torch.float32,
            attn_implementation='sdpa')
        self.model.to(device)

    def load_lora_config(self, r, lora_alpha, lora_dropout=.05,
                         target_modules=('q_proj', 'k_proj', 'v_proj', 'o_proj'),
                         bias='none', task_type='CAUSAL_LM'):
        self.lora_config = LoraConfig(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=list(target_modules), bias=bias, task_type=task_type, use_rslora=False)

    def train(self, training_set, output_dir, config, seed=0, validation_set=None, checkpoints=False):
        output_dir = Path(output_dir)
        # Every worker constructs a new base model and a new adapter.
        self.model = get_peft_model(self.model, self.lora_config)
        self.model.config.use_cache = False
        train_data = tokenize_frame(self.tokenizer, training_set, config['max_length'])
        eval_data = (tokenize_frame(self.tokenizer, validation_set, config['max_length'])
                     if validation_set is not None else None)
        cuda = str(self.device).startswith('cuda')
        args = TrainingArguments(output_dir=str(output_dir / 'trainer'),
            num_train_epochs=config['epochs'], learning_rate=config['learning_rate'],
            per_device_train_batch_size=config['batch_size'],
            per_device_eval_batch_size=config['batch_size'],
            gradient_accumulation_steps=config['gradient_accumulation'],
            gradient_checkpointing=config['gradient_checkpointing'],
            gradient_checkpointing_kwargs={'use_reentrant': False},
            bf16=self.use_bf16, tf32=cuda, use_cpu=not cuda,
            optim='adamw_torch_fused' if cuda else 'adamw_torch',
            lr_scheduler_type='constant', warmup_steps=0, weight_decay=0.,
            eval_strategy='epoch' if eval_data is not None else 'no',
            prediction_loss_only=True, save_strategy='no', logging_strategy='epoch',
            report_to=[], disable_tqdm=False, seed=seed, data_seed=seed,
            dataloader_num_workers=config['workers'] if cuda else 0,
            dataloader_pin_memory=cuda, train_sampling_strategy="group_by_length",
            remove_unused_columns=False, max_grad_norm=1.)
        collator = DataCollatorForSeq2Seq(self.tokenizer, padding=True,
            pad_to_multiple_of=8, label_pad_token_id=-100)
        trainer = Trainer(model=self.model, args=args, train_dataset=train_data,
            eval_dataset=eval_data, processing_class=self.tokenizer, data_collator=collator,
            callbacks=[EpochAdapters(output_dir, self.tokenizer)] if checkpoints else [])
        trainer.train()
        if any(not torch.isfinite(p).all() for p in self.model.parameters() if p.requires_grad):
            raise FloatingPointError('Training produced non-finite adapter weights.')
        if not checkpoints:
            self.model.save_pretrained(output_dir / 'adapter')
            self.tokenizer.save_pretrained(output_dir / 'adapter')
        result = {'history': trainer.state.log_history,
                  'parameters': sum(p.numel() for p in self.model.parameters()),
                  'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                  'training_rows': len(training_set), 'training_args': args.to_dict(),
                  'lora': self.lora_config.to_dict()}
        save(output_dir / 'training.pkl', result)
        return result
