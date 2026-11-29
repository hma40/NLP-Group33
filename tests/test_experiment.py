"""Fast safeguard regressions run even without optional transformer dependencies."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from src.experiment import (ROOT, split_hashes, model_slug, reserve, ensure_final_allowed,
                            ensure_search_allowed, validate_frozen)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = ROOT / '.cache/tests' / uuid4().hex
        self.temp.mkdir(parents=True)
        self.paths = {'out': self.temp, 'config': self.temp / 'selected_config.json',
                      'checkpoints': self.temp / 'checkpoints'}
        (self.temp / 'train.csv').write_text('training')
        (self.temp / 'dev.csv').write_text('development')
        self.args = SimpleNamespace(model='org/model', dataset='fixture', limit=None, revision=None, input_mode='text')
        self.config = {'schema_version': 2, 'model': self.args.model, 'dataset': 'fixture', 'limit': None,
                       'input_mode': 'text', 'model_revision': 'a' * 40, 'data_sha256': split_hashes(self.temp),
                       'implementation_sha256': {'code': 'hash'}}

    def test_frozen_identity_and_code_are_enforced(self):
        validate_frozen(self.config, self.args, self.temp, {'code': 'hash'})
        for field, value in [('model', 'other/model'), ('dataset', 'different'), ('limit', 5), ('input_mode', 'mwe')]:
            with self.subTest(field=field):
                changed = {**self.config, field: value}
                with self.assertRaises(SystemExit):
                    validate_frozen(changed, self.args, self.temp, {'code': 'hash'})
        with self.assertRaises(SystemExit):
            validate_frozen(self.config, self.args, self.temp, {'code': 'changed'})

    def test_model_names_do_not_collide(self):
        self.assertNotEqual(model_slug('org-one/model'), model_slug('org-two/model'))

    def test_evaluated_results_block_search_and_final_even_with_force(self):
        (self.temp / 'predictions_test_seed42.csv').write_text('existing results')
        with self.assertRaises(SystemExit):
            ensure_final_allowed(self.paths)
        with self.assertRaises(SystemExit):
            ensure_search_allowed(self.paths, force=True)

    def test_summary_test_record_alone_protects_evaluated_run(self):
        (self.temp / 'summary.json').write_text(json.dumps({'seeds': {'42': {'test': {}}}}))
        with self.assertRaises(SystemExit):
            ensure_final_allowed(self.paths)

    def test_reservation_cannot_be_repeated_after_partial_failure(self):
        path = self.temp / 'evaluation_seed42.json'
        reserve(path, {'status': 'started'})
        with self.assertRaises(SystemExit):
            reserve(path, {})
        with self.assertRaises(SystemExit):
            ensure_final_allowed(self.paths)


if __name__ == '__main__':
    unittest.main()
