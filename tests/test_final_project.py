"""Statistical alignment, controlled ablations and context-input regressions."""
import json
import unittest

import numpy as np
import pandas as pd

from src.baseline import build_model
from src.experiment import input_texts
from src.statistical_analysis import paired_bootstrap, align_predictions
from review.annotation_agreement import agreement


class FinalProjectTests(unittest.TestCase):
    def test_alignment_uses_ids_and_rejects_missing_or_conflicting_gold(self):
        gold = pd.DataFrame({'id': ['a', 'b'], 'label': [0, 1]})
        pred = pd.DataFrame({'id': ['b', 'a'], 'label': [1, 0], 'pred': [1, 0]})
        self.assertEqual(align_predictions(gold, pred).id.tolist(), ['a', 'b'])
        with self.assertRaises(ValueError):
            align_predictions(gold, pred.iloc[:1])
        pred.loc[0, 'label'] = 0
        with self.assertRaises(ValueError):
            align_predictions(gold, pred)

    def test_paired_cluster_bootstrap_identity_and_perfect_improvement(self):
        gold = pd.DataFrame({'id': list('abcd'), 'label': [0, 1, 0, 1], 'group_id': ['g1', 'g1', 'g2', 'g2']})
        bad = gold.assign(pred=0)
        perfect = gold.assign(pred=gold.label)
        equal = paired_bootstrap(gold, perfect, perfect, iterations=100)
        self.assertEqual((equal['delta_f1'], equal['ci_low'], equal['ci_high']), (0, 0, 0))
        improvement = paired_bootstrap(gold, bad, perfect, iterations=100)
        self.assertEqual(improvement['groups'], 2)
        self.assertEqual(improvement['ci_low'], 1)
        self.assertEqual(improvement['delta_f1'], 1)

    def test_four_ablation_feature_groups_are_distinct_and_control_classifier_settings(self):
        examples = ['GREAT!!! I love delays but hate waiting today', 'A calm pleasant lunch today', 'Sad news yet hopeful today']
        dimensions = {}
        for ablation in ['sentiment-only', 'sentiment-contrast', 'all']:
            model = build_model(3, ablation=ablation)
            union = model.steps[0][1]
            transformed = union.fit_transform(examples)
            tfidf_size = union.transformer_list[0][1].transform(examples).shape[1]
            dimensions[ablation] = transformed.shape[1] - tfidf_size
            classifier = model.steps[-1][1]
            self.assertEqual((classifier.C, classifier.class_weight, classifier.max_iter), (1.0, 'balanced', 1000))
        self.assertEqual(dimensions, {'sentiment-only': 5, 'sentiment-contrast': 7, 'all': 13})

    def test_context_never_uses_label_or_annotation_metadata(self):
        frame = pd.DataFrame({'text': ['response'], 'context': [json.dumps(['oldest', 'newest'])],
                              'label': [1], 'irony_type': [3], 'original_text': ['SECRET']})
        text = input_texts(frame, 'context')[0]
        self.assertEqual(text, '[CONTEXT] oldest [TURN] newest [TARGET] response')
        self.assertNotIn('SECRET', text)

    def test_agreement_rejects_blank_human_templates(self):
        blank = pd.DataFrame({'id': ['a', 'b'], 'annotator_id': ['', ''], 'judgment': ['', '']})
        with self.assertRaises(ValueError):
            agreement(blank, blank)

    def test_agreement_on_synthetic_fixture_is_computed_honestly(self):
        # Synthetic fixture only, not a claim about actual group annotations.
        a = pd.DataFrame({'id': list('abcd'), 'annotator_id': ['synthetic-a']*4, 'judgment': ['0', '0', '1', '1']})
        b = pd.DataFrame({'id': list('abcd'), 'annotator_id': ['synthetic-b']*4, 'judgment': ['0', '1', '1', '1']})
        result = agreement(a, b)
        self.assertEqual(result['agreement_fraction'], .75)
        self.assertEqual(result['cohen_kappa'], .5)


if __name__ == '__main__':
    unittest.main()
