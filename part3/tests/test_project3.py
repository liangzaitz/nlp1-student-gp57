"""CPU/offline checks for the experimental protocol and real tiny-model adapters."""
import ast
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from part3 import experiment as ex
from part3.robustness import prepare_reviews, freeze_reviews
from part3.utils.snli import (DEFAULTS, INSTRUCTION, LABELS, instruction_for, load,
                              parse_label, prepare, save)
from part3.utils.eval_analysis_utils import score_predictions


def synthetic():
    result = {}
    for split, groups in [('train', 100), ('validation', 10), ('test', 10)]:
        rows = [dict(example_id=f'{split}:{3*i+label}', premise=f'{split} person {i} is not running',
                     hypothesis=f'person does action {label}', label=label)
                for i in range(groups) for label in range(3)]
        result[split] = pd.DataFrame(rows)
    # An unlabelled row is removed; premise overlap is excluded from fitting.
    result['train'] = pd.concat([result['train'], pd.DataFrame([
        dict(example_id='train:invalid', premise='blank', hypothesis='x', label=-1),
        dict(example_id='train:overlap', premise=result['test'].iloc[0].premise, hypothesis='x', label=0)])])
    return result


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='p3 test ')
        self.root = Path(self.temp.name) / 'experiment'
        self.cfg = {**DEFAULTS, 'training_rows': 60, 'large_rows': 180, 'pilot_rows': 9, 'max_epochs': 2}
        self.data = prepare(self.root, self.cfg, raw=synthetic())
        self.script_temp = tempfile.TemporaryDirectory()
        self.repo_patch = patch.object(ex, 'REPO', Path(self.script_temp.name))
        self.repo_patch.start()
        self.accounting = []

    def tearDown(self):
        self.repo_patch.stop()
        self.script_temp.cleanup()
        self.temp.cleanup()

    def finish(self, task, accuracy=.8, **kwargs):
        job_id = str(len(self.accounting) + 100)
        self.accounting.append({'job_id': job_id, 'State': 'COMPLETED', 'job_seconds': 100 + task.get('rank', 0)})
        save(self.root / 'runs' / task['id'] / 'result.pkl',
             {'task': task, 'job_id': job_id, 'accuracy': accuracy, 'precision': accuracy,
              'f1': accuracy, 'invalid_rate': 0., 'seconds_per_1000': 10., **kwargs})
        save(self.root / 'accounting/jobs.pkl', pd.DataFrame(self.accounting))

    def pilot(self):
        script = ex.plan(self.root, 'pilot')
        subprocess.run(['bash', '-n', str(script)], check=True)
        self.assertIn('--array=0-18%8', script.read_text())
        for task in ex.manifest(self.root, 'pilot'):
            self.finish(task, accuracy=.9 if task.get('policy_id') == 'greedy' else .8,
                        history=[{'epoch': 1., 'eval_loss': .4}, {'epoch': 2., 'eval_loss': .5}])
        self.assertEqual(ex.select_pilot(self.root), {'policy': ex.GREEDY, 'epochs': 1})

    def cv(self):
        self.pilot()
        for stage, count in [('prompts', 32), ('cv_train', 90), ('cv_predict', 90)]:
            ex.plan(self.root, stage)
            tasks = ex.manifest(self.root, stage)
            self.assertEqual(len(tasks), count)
            for task in tasks:
                self.finish(task, accuracy=.8 + task.get('rank', 0) / 1000)
                if stage == 'prompts':
                    _, frame = ex.task_data(self.data, task)
                    frame = frame.copy()
                    frame['prediction'] = frame.label
                    if task['mode'] != 'enc':
                        frame.loc[frame.index[::3], 'prediction'] = -1
                    save(self.root / 'runs' / task['id'] / 'predictions.pkl', frame)
        picked = ex.select_cv(self.root)
        self.assertEqual(picked['few_shot'], 'enc')
        self.assertEqual([x['rank'] for x in picked['shortlist']], [16, 8])
        return picked

    def test_splits_demonstrations_and_ids(self):
        self.assertEqual(len(self.data['train']), 60)
        self.assertTrue(set(self.data['train'].example_id) <= set(self.data['large'].example_id))
        self.assertTrue(set(self.data['train'].premise).isdisjoint(self.data['dev'].premise))
        self.assertTrue(set(self.data['pilot_train'].premise).isdisjoint(self.data['pilot'].premise))
        for seed in self.cfg['seeds']:
            counts = []
            for fold in range(5):
                fit, val = ex.task_data(self.data, dict(split='cv', seed=seed, fold=fold))
                self.assertTrue(set(fit.premise).isdisjoint(val.premise))
                counts.extend(val.example_id)
                enc, enc_ids = instruction_for(fit, 'enc', seed)
                cne, cne_ids = instruction_for(fit, 'cne', seed)
                _, one_ids = instruction_for(fit, 'one', seed)
                self.assertEqual(enc_ids, cne_ids[::-1])
                self.assertEqual(one_ids, enc_ids[:1])
                self.assertTrue(set(enc_ids).isdisjoint(val.example_id))
            self.assertEqual(set(counts), set(self.data['train'].example_id))
            self.assertEqual(len(counts), len(set(counts)))
        with self.assertRaises(ValueError):
            prepare(self.root, {**self.cfg, 'batch_size': 9}, raw=synthetic())

    def test_end_to_end_planning_and_selection(self):
        self.cv()
        ex.plan(self.root, 'dev_train')
        self.assertEqual(len(ex.manifest(self.root, 'dev_train')), 12)
        ex.plan(self.root, 'dev_predict')
        self.assertEqual(len(ex.manifest(self.root, 'dev_predict')), 28)
        for stage in ['dev_train', 'dev_predict']:
            for task in ex.manifest(self.root, stage):
                self.finish(task, accuracy=.8 + task.get('rank', 0)/1000 + task.get('epoch', 0)/100)
        finalists = ex.select_dev(self.root)
        self.assertEqual({x['epoch'] for x in finalists}, {2})
        ex.plan(self.root, 'temperature')
        self.assertEqual(len(ex.manifest(self.root, 'temperature')), 12)
        for task in ex.manifest(self.root, 'temperature'):
            self.finish(task, accuracy=.8 + task['rank']/1000 + int(task['policy_id'] == 'greedy')/100)
        final = ex.select_final(self.root)
        self.assertEqual(final['rank'], 16)
        self.assertFalse(final['policy']['do_sample'])
        ex.plan(self.root, 'test')
        tests = ex.manifest(self.root, 'test')
        self.assertEqual(len(tests), 6)
        for task in tests:
            self.assertEqual(task['split'], 'test')
        ex.plan(self.root, 'side_train')
        self.assertEqual(len(ex.manifest(self.root, 'side_train')), 4)
        self.assertEqual(sum(t['split'] == 'large' for t in ex.manifest(self.root, 'side_train')), 2)
        # Reviews are semantic input, not automatically approved by the runner.
        mnli = self.data['dev'].copy()
        prepare_reviews(self.root, mnli=mnli)
        reviews = self.root / 'reviews'
        pd.DataFrame([dict(instruction=INSTRUCTION, approved='', notes='')]).to_csv(reviews / 'instructions.csv', index=False)
        with self.assertRaises(ValueError):
            freeze_reviews(self.root)
        instructions = pd.read_csv(reviews / 'instructions.csv')
        instructions['approved'] = 'yes'
        instructions.to_csv(reviews / 'instructions.csv', index=False)
        neg = pd.read_csv(reviews / 'negation.csv', keep_default_na=False)
        neg['approved'], neg['revised_label'] = 'yes', 'neutral'
        neg.to_csv(reviews / 'negation.csv', index=False)
        reviewed = freeze_reviews(self.root)
        self.assertEqual(set(reviewed['negation_modified'].label), {1})
        ex.plan(self.root, 'robustness')
        self.assertEqual(len(ex.manifest(self.root, 'robustness')), 10)

    def test_no_partial_selection_or_silent_accounting_fallback(self):
        ex.plan(self.root, 'pilot')
        with self.assertRaises(ValueError):
            ex.select_pilot(self.root)
        self.cv()
        (self.root / 'accounting/jobs.pkl').unlink()
        with self.assertRaisesRegex(ValueError, 'sacct'):
            ex.select_cv(self.root)

    def test_accounting_keeps_failed_attempts_and_queries_allocations(self):
        import types
        for job, state in [('100_0', 'FAILED'), ('101_0', 'COMPLETED')]:
            save(self.root / 'runs/example/attempts' / f'{job}.pkl', {'job_id': job, 'state': state})
        raw = ('JobID|State|ElapsedRaw|Partition|AllocCPUS|AllocTRES|\n'
               '100_0|FAILED|30|gpu_a100|4|gres/gpu=1|\n'
               '101_0|COMPLETED|60|gpu_a100|4|gres/gpu=1|\n')
        with patch.object(ex.subprocess, 'run', return_value=types.SimpleNamespace(stdout=raw)), \
             patch.object(ex.shutil, 'which', return_value=None):
            table = ex.collect_accounting(self.root)
            self.assertEqual(table.job_seconds.sum(), 90)
            command = ex.subprocess.run.call_args.args[0]
            self.assertIn('-X', command)
            self.assertIn('100_0,101_0', command)
        self.assertTrue((self.root / 'accounting/sacct.txt').exists())

    def test_oof_reconstruction_and_duplicate_rejection(self):
        self.cv()
        zero = ex.out_of_fold(self.root, 0, mode='zero')
        few = ex.out_of_fold(self.root, 0, mode='enc')
        self.assertEqual(zero.example_id.tolist(), self.data['train'].example_id.tolist())
        self.assertEqual(few.example_id.tolist(), zero.example_id.tolist())
        path = self.root / 'runs/prompt-enc-s0-f0/predictions.pkl'
        frame = load(path)
        save(path, pd.concat([frame, frame.iloc[:1]], ignore_index=True))
        with self.assertRaisesRegex(ValueError, 'exactly once'):
            ex.out_of_fold(self.root, 0, mode='enc')

    def test_strict_labels_and_invalid_metrics(self):
        self.assertEqual(parse_label('  ENTAILMENT\n'), 0)
        for text in ['A', 'not entailment', 'neutral.', 'entailment or neutral']:
            self.assertEqual(parse_label(text), -1)
        frame = pd.DataFrame({'label': [0, 1, 2], 'prediction': [-1, -1, -1]})
        scores = score_predictions(frame)
        self.assertEqual(scores['accuracy'], 0)
        self.assertEqual(scores['invalid_rate'], 1)
        self.assertEqual(scores['confusion'].shape, (3, 4))
        self.assertEqual(scores['confusion'][:, 3].sum(), 3)

    def test_notebook_cells_compile_and_are_unexecuted(self):
        path = Path(__file__).resolve().parents[1] / 'project.ipynb'
        notebook = json.loads(path.read_text())
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(''.join(cell['source']))
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])


class TinyModelTests(unittest.TestCase):
    def test_completion_training_and_adapter_reload(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, LlamaConfig, LlamaForCausalLM
        from peft import PeftModel
        from part3.utils.fine_tuning import FineTuning, tokenize_example
        from part3.utils.generate import Generation
        torch.set_num_threads(1)
        vocabulary = ['[UNK]', '[PAD]', '[EOS]', '<system>', '<user>', '<assistant>',
                      'entailment', 'neutral', 'contradiction', 'person', 'running', 'not', 'is']
        backend = Tokenizer(WordLevel(dict(zip(vocabulary, range(len(vocabulary)))), unk_token='[UNK]'))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]',
                                            pad_token='[PAD]', eos_token='[EOS]')
        tokenizer.chat_template = ("{% for m in messages %}{{ '<' + m['role'] + '> ' + m['content'] + ' ' }}"
            "{% if m['role'] == 'assistant' %}{{ eos_token + ' ' }}{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<assistant> ' }}{% endif %}")
        frame = synthetic()['train'].iloc[:6].copy()
        item = tokenize_example(tokenizer, frame.iloc[0], 512)
        supervised = [i for i in item['labels'] if i != -100]
        self.assertEqual(supervised[0], tokenizer.convert_tokens_to_ids('entailment'))
        self.assertEqual(supervised[-1], tokenizer.eos_token_id)
        config = LlamaConfig(vocab_size=len(vocabulary), hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=512, pad_token_id=1, eos_token_id=2, bos_token_id=2)
        base = LlamaForCausalLM(config)
        originals = [(p, p.detach().clone()) for p in base.parameters()]
        tuning = FineTuning(device='cpu', model=base, tokenizer=tokenizer, use_bf16=False)
        tuning.load_lora_config(2, 4, lora_dropout=0.)
        cfg = {**DEFAULTS, 'epochs': 2, 'learning_rate': .01, 'max_length': 512,
               'batch_size': 2, 'gradient_accumulation': 1, 'gradient_checkpointing': False}
        with tempfile.TemporaryDirectory() as directory:
            history = tuning.train(frame, directory, cfg, validation_set=frame, checkpoints=True)
            self.assertTrue(any('eval_loss' in h for h in history['history']))
            self.assertLess(history['trainable_parameters'], history['parameters'])
            self.assertTrue(all(torch.equal(p, before) for p, before in originals))
            self.assertTrue(any(p.detach().abs().sum() > 0 for name, p in tuning.model.named_parameters()
                                if 'lora_B' in name))
            saved = Path(directory) / 'epoch-2'
            self.assertTrue((saved / 'adapter_config.json').exists())
            restored = PeftModel.from_pretrained(LlamaForCausalLM(config), saved)
            restored.eval()
            generator = Generation.__new__(Generation)
            generator.model, generator.tokenizer, generator.device = restored, tokenizer, 'cpu'
            generator.max_length, generator.max_new_tokens = 512, 3
            tokenizer.padding_side = 'left'
            predictions, elapsed = generator.predict_snli(frame, INSTRUCTION, ex.GREEDY, batch_size=2)
            self.assertEqual(predictions.example_id.tolist(), frame.example_id.tolist())
            self.assertEqual(len(predictions), len(frame))
            self.assertTrue((predictions.prediction.isin([-1, 0, 1, 2])).all())
            self.assertGreater(elapsed, 0)
            policy = dict(do_sample=True, temperature=.7, top_p=1., top_k=0)
            first, _ = generator.predict_snli(frame, INSTRUCTION, policy, seed=3, batch_size=2)
            second, _ = generator.predict_snli(frame, INSTRUCTION, policy, seed=3, batch_size=2)
            self.assertEqual(first.generated_string.tolist(), second.generated_string.tolist())
            generator.max_length = 1
            with self.assertRaisesRegex(ValueError, 'exceeds'):
                generator.predict_snli(frame, INSTRUCTION, ex.GREEDY, batch_size=2)


if __name__ == '__main__':
    unittest.main()
