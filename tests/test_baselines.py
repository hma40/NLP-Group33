"""Baseline outputs, frozen test configuration, and feature-path regression checks."""
import contextlib
import io
import json
import unittest
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.baseline import main
from src.evaluate import metrics
from src.experiment import ROOT


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = ROOT / '.cache/tests' / uuid4().hex
        self.data = self.temp / 'data/semeval2018'
        self.data.mkdir(parents=True)
        rows = [{'id': str(i), 'text': ('WOW!!! I love this awful delay but hate it' if i % 2 else 'A calm pleasant family lunch'),
                 'label': i % 2} for i in range(20)]
        pd.DataFrame(rows).to_csv(self.data / 'train.csv', index=False)
        pd.DataFrame(rows[:8]).assign(id=[f'dev:{i}' for i in range(8)]).to_csv(self.data / 'dev.csv', index=False)

    def run_model(self, number, *extra):
        with contextlib.redirect_stdout(io.StringIO()):
            return main(number, ['--data-dir', str(self.temp / 'data'), '--results-dir', str(self.temp / 'results'), *extra])

    def test_all_models_write_complete_metrics_and_unique_predictions_without_test_file(self):
        for number, name in [(1, 'majority'), (2, 'tfidf'), (3, 'features-all')]:
            result = self.run_model(number)
            out = self.temp / f'results/semeval2018/{name}/default'
            pred = pd.read_csv(out / 'predictions_dev.csv')
            self.assertTrue(pred.id.is_unique)
            self.assertEqual(len(pred), 8)
            self.assertIn('macro_f1', result)
            self.assertEqual(result['confusion_matrix'], metrics(pred.label, pred.pred)['confusion_matrix'])
            self.assertTrue((out / 'config.json').exists())

    def test_test_requires_dev_and_refuses_changed_config_and_repeat_evaluation(self):
        with self.assertRaises(SystemExit):
            self.run_model(2, '--split', 'test')
        self.run_model(2)
        with self.assertRaises(SystemExit):
            self.run_model(2, '--split', 'test', '--C', '2')
        # Explicit synthetic test evaluation only; never use project test data in tests.
        pd.read_csv(self.data / 'dev.csv').assign(id=[f'test:{i}' for i in range(8)]).to_csv(self.data / 'test.csv', index=False)
        self.run_model(2, '--split', 'test')
        with self.assertRaises(SystemExit):
            self.run_model(2, '--split', 'test')

    def test_feature_ablation_has_separate_output(self):
        self.run_model(3, '--ablation', 'sentiment')
        self.assertTrue((self.temp / 'results/semeval2018/features-sentiment/default/predictions_dev.csv').exists())


if __name__ == '__main__':
    unittest.main()
