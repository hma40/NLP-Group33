"""End-to-end and leakage checks for the transformer baseline (CPU, tiny model)."""
import importlib.util
import json
import shutil
import unittest
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch
from types import SimpleNamespace

import pandas as pd

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('transformers') is not None
if HAS_TORCH:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import AutoTokenizer, PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification
    from src import train_bert
    from src.experiment import model_slug, directory_hash

TEST_TEMP = Path(__file__).resolve().parents[1] / '.cache' / 'tests'
PRED_COLUMNS = ['id', 'label', 'pred', 'prob_positive']


def synthetic_split(split, n):
    """Small frame with the processed-data schema."""
    rows = []
    for i in range(n):
        label = i % 2
        rows.append({'id': f'{split}:{i}',
                     'text': (f'@friend{i} oh great, another monday {i} 🙃 http://t.co/x{i}' if label
                              else f'Lunch with family number {i} today'),
                     'label': label, 'irony_type': (1 + i % 3) if label else 0, 'context': '[]',
                     'source': 'fixture', 'platform': 'Twitter', 'original_text': 'unused',
                     'group_id': f'g{split}{i}'})
    return pd.DataFrame(rows)


@unittest.skipUnless(HAS_TORCH, 'torch/transformers not installed (pip install -r requirements-bert.txt)')
class TrainBertTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.temp = TEST_TEMP / uuid4().hex
        self.data = self.temp / 'data' / 'fixture'
        self.data.mkdir(parents=True)
        self.train = synthetic_split('train', 40)
        self.dev = synthetic_split('dev', 40)
        self.test = synthetic_split('test', 20)
        self.train.to_csv(self.data / 'train.csv', index=False)
        self.dev.to_csv(self.data / 'dev.csv', index=False)
        # Entirely local tiny random model/tokenizer: tests need no network or pretrained download.
        self.model_dir = self.temp / 'tiny-source'
        self.model_dir.mkdir()
        vocab = {token: i for i, token in enumerate(['<s>', '<pad>', '</s>', '<unk>', 'oh', 'great', 'Lunch', 'today'])}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.post_processor = processors.TemplateProcessing(single='<s> $A </s>', special_tokens=[('<s>', 0), ('</s>', 2)])
        fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token='<unk>', pad_token='<pad>',
                                       bos_token='<s>', eos_token='</s>', model_input_names=['input_ids', 'attention_mask'])
        fast.save_pretrained(self.model_dir)
        config = RobertaConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                               num_attention_heads=2, intermediate_size=32, max_position_embeddings=130,
                               pad_token_id=1, bos_token_id=0, eos_token_id=2, num_labels=2)
        RobertaForSequenceClassification(config).save_pretrained(self.model_dir)
        # test.csv is written only right before --eval-test: earlier modes must not need it.
        self.out = self.temp / 'results' / 'fixture' / (model_slug(str(self.model_dir)) + '-limit32')

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)
        torch.set_num_threads(self.threads)

    def run_cli(self, *mode):
        train_bert.main(['--dataset', 'fixture', '--model', str(self.model_dir), '--limit', '32',
                         '--epochs', '1', '--lrs', '1e-5', '--batch-sizes', '16', '--device', 'cpu',
                         '--max-length', '32',
                         '--data-dir', str(self.temp / 'data'),
                         '--results-dir', str(self.temp / 'results'),
                         '--checkpoint-dir', str(self.temp / 'checkpoints'), *mode])

    def test_full_pipeline_writes_expected_outputs(self):
        self.run_cli('--search')
        self.run_cli('--final', '--seeds', '42')
        for name in ['search.csv', 'selected_config.json', 'train_log_seed42.csv',
                     'subtype_recall_dev.csv', 'summary.json']:
            self.assertTrue((self.out / name).exists(), name)
        dev_pred = pd.read_csv(self.out / 'predictions_dev_seed42.csv', keep_default_na=False)
        self.assertEqual(dev_pred.columns.tolist(), PRED_COLUMNS)
        self.assertEqual(len(dev_pred), 32)
        self.assertEqual(dev_pred.id.tolist(), self.dev.id.head(32).tolist())
        self.assertTrue(dev_pred.prob_positive.between(0, 1).all())

        self.test.to_csv(self.data / 'test.csv', index=False)
        self.run_cli('--eval-test', '--seeds', '42')
        test_pred = pd.read_csv(self.out / 'predictions_test_seed42.csv', keep_default_na=False)
        self.assertEqual(test_pred.columns.tolist(), PRED_COLUMNS)
        self.assertEqual(len(test_pred), len(self.test))
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertIn('test', summary['seeds']['42'])
        self.assertIn('test_evaluated_at', summary['seeds']['42'])
        # A second test evaluation of the same seed is refused.
        with self.assertRaises(SystemExit):
            self.run_cli('--eval-test', '--seeds', '42')
        before = directory_hash(self.out)
        with self.assertRaises(SystemExit):
            self.run_cli('--final', '--seeds', '42')
        with self.assertRaises(SystemExit):
            self.run_cli('--search', '--force')
        self.assertEqual(directory_hash(self.out), before)

    def test_eval_test_requires_frozen_config(self):
        self.test.to_csv(self.data / 'test.csv', index=False)
        with self.assertRaises(SystemExit) as raised:
            self.run_cli('--eval-test', '--seeds', '42')
        self.assertIn('selected_config.json', str(raised.exception))
        self.assertFalse((self.out / 'predictions_test_seed42.csv').exists())

    def test_irony_type_and_metadata_do_not_reach_model(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        original = train_bert.Encoded(self.dev, tokenizer, 'original')
        altered_frame = self.dev.copy()
        altered_frame['irony_type'] = 3 - altered_frame['irony_type']
        altered_frame['context'] = '["ironic sarcastic context"]'
        altered_frame['original_text'] = 'SARCASM'
        altered = train_bert.Encoded(altered_frame, tokenizer, 'altered')
        self.assertEqual(original.encodings['input_ids'], altered.encodings['input_ids'])
        self.assertEqual(set(original[0]), {'input_ids', 'attention_mask', 'labels'})

    def test_normalization_replaces_mentions_and_urls_only(self):
        texts, counts = train_bert.normalize(['@bob Love it 😍 https://t.co/a!', 'Mail me@x.com', 'plain'])
        self.assertEqual(texts, ['@user Love it 😍 http', 'Mail me@x.com', 'plain'])
        self.assertEqual(counts, {'mention_rows': 1, 'url_rows': 1})

    def test_changed_training_data_is_rejected_before_loading_a_model(self):
        self.run_cli('--search')
        self.train.loc[0, 'text'] = 'Changed target'
        self.train.to_csv(self.data / 'train.csv', index=False)
        with patch.object(train_bert.AutoTokenizer, 'from_pretrained') as loader:
            with self.assertRaisesRegex(SystemExit, 'data changed'):
                self.run_cli('--final', '--seeds', '42')
            loader.assert_not_called()

    def test_frozen_encoding_settings_override_cli_defaults(self):
        self.run_cli('--search', '--warmup-fraction', '0.25', '--weight-decay', '0.02')
        with patch.object(train_bert, 'Encoded', wraps=train_bert.Encoded) as encoded, \
                patch.object(train_bert, 'train_run', wraps=train_bert.train_run) as training:
            self.run_cli('--final', '--seeds', '42', '--max-length', '8', '--warmup-fraction', '0.9', '--weight-decay', '0.5')
            self.assertTrue(all(call.args[3] == 32 for call in encoded.call_args_list))
            self.assertEqual(training.call_args.args[0].warmup_fraction, 0.25)
            self.assertEqual(training.call_args.args[0].weight_decay, 0.02)
        config = json.loads((self.out / 'selected_config.json').read_text())
        summary = json.loads((self.out / 'summary.json').read_text())
        self.assertEqual(summary['selected_config'], config)

    def test_modified_checkpoint_is_rejected_before_test_is_read(self):
        self.run_cli('--search')
        self.run_cli('--final', '--seeds', '42')
        # No test.csv exists: a checkpoint failure must happen first.
        checkpoint = self.temp / 'checkpoints/fixture' / self.out.name / 'seed42/config.json'
        checkpoint.write_text(checkpoint.read_text() + '\n')
        with self.assertRaisesRegex(SystemExit, 'Checkpoint'):
            self.run_cli('--eval-test', '--seeds', '42')

    def test_pretrained_source_tampering_is_rejected(self):
        self.run_cli('--search')
        source = self.model_dir / 'config.json'
        source.write_text(source.read_text() + '\n')
        with self.assertRaisesRegex(SystemExit, 'pretrained model'):
            self.run_cli('--final', '--seeds', '42')

    def test_remote_branch_resolves_through_public_hub_api(self):
        args = train_bert.parse_args(['--search', '--model', 'org/model', '--revision', 'branch'])
        with patch.object(train_bert, 'HfApi') as hub:
            hub.return_value.model_info.return_value = SimpleNamespace(sha='b' * 40)
            train_bert.resolve_model_source(args)
            hub.return_value.model_info.assert_called_once_with('org/model', revision='branch')
        self.assertEqual(args.revision, 'b' * 40)
        self.assertIsNone(args.model_source_sha256)


if __name__ == '__main__':
    unittest.main()
