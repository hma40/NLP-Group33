"""Prepare a purposive development disagreement sample; keep corpus text gitignored."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .experiment import ROOT, reserve
    from .complete_experiments import read_gold, out_dir, LEGACY
    from .statistical_analysis import align_predictions
except ImportError:
    from experiment import ROOT, reserve
    from complete_experiments import read_gold, out_dir, LEGACY
    from statistical_analysis import align_predictions


def prepare(run_id='final-project-v1'):
    out = ROOT / 'results/error_analysis'
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'sample_manifest.json'
    gold = read_gold('semeval2018', 'dev')
    for name, path in [('tfidf', out_dir('semeval2018', 'tfidf', run_id) / 'predictions_dev.csv'),
                       ('features', out_dir('semeval2018', 'features-all', run_id) / 'predictions_dev.csv'),
                       ('roberta42', LEGACY / 'predictions_dev_seed42.csv')]:
        gold[name + '_pred'] = align_predictions(gold, pd.read_csv(path)).pred.to_numpy()
        gold[name + '_correct'] = gold[name + '_pred'].eq(gold.label)
    masks = {
        'tfidf_correct_roberta_wrong': gold.tfidf_correct & ~gold.roberta42_correct,
        'roberta_correct_tfidf_wrong': gold.roberta42_correct & ~gold.tfidf_correct,
        'handcrafted_helps': gold.features_correct & ~gold.tfidf_correct,
        'handcrafted_hurts': gold.tfidf_correct & ~gold.features_correct}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        selected = manifest['selection']
    else:
        selected, seen = [], set()
        rng = np.random.default_rng(42)
        for bucket, mask in masks.items():
            candidates = gold.loc[mask & ~gold.id.isin(seen)]
            indices = rng.permutation(len(candidates))[:10]
            for ident in candidates.iloc[indices].id:
                selected.append({'id': ident, 'selection_bucket': bucket})
                seen.add(ident)
        if len(selected) < 40:
            candidates = gold.loc[~gold.id.isin(seen) & (~gold.tfidf_correct | ~gold.features_correct | ~gold.roberta42_correct)]
            for ident in candidates.iloc[rng.permutation(len(candidates))[:40 - len(selected)]].id:
                selected.append({'id': ident, 'selection_bucket': 'additional_disagreement'})
        reserve(manifest_path, {'seed': 42, 'split': 'development only', 'count': len(selected),
                               'sampling': 'Purposive 10-per-disagreement bucket; deduplicate IDs; not a prevalence sample.',
                               'roberta_reference': 'Prespecified seed 42, not selected using test performance', 'selection': selected})
    sample = pd.DataFrame(selected).merge(gold, on='id', validate='one_to_one')
    private = ROOT / 'review/private'
    private.mkdir(parents=True, exist_ok=True)
    sample.to_csv(private / 'development_cases_private.csv', index=False)
    blinded = sample[['id', 'text']].copy()
    for column in ['annotator_id', 'judgment', 'confidence', 'phenomena', 'notes']:
        blinded[column] = ''
    for slot in ['A', 'B']:
        path = private / f'annotator_{slot}_private.csv'
        if not path.exists():  # Never overwrite completed human work.
            blinded.to_csv(path, index=False)
    # Public metadata contains IDs/outcomes only, never original social-media text.
    sample[['id', 'selection_bucket', 'label', 'irony_type', 'tfidf_pred', 'features_pred', 'roberta42_pred']].to_csv(
        out / 'case_outcomes.csv', index=False)
    print(f'Prepared {len(sample)} development cases; blinded forms are in review/private (existing forms preserved).')


if __name__ == '__main__':
    prepare()
