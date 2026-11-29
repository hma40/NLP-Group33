"""Refit the five frozen primary recipes on train and compare dev predictions.

No test data are loaded. This checks the current installed environment, not a
fresh dependency installation or reconstruction of historical RoBERTa weights.
"""
import contextlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from . import baseline
    from .complete_experiments import RECIPES
    from .experiment import ROOT, file_hash
except ImportError:
    import baseline
    from complete_experiments import RECIPES
    from experiment import ROOT, file_hash


def main():
    temp = ROOT / '.cache/reproduction'
    run_id = 'refit-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    rows = []
    for name, number, ablation in RECIPES:
        with contextlib.redirect_stdout(io.StringIO()):
            baseline.main(number, ['--dataset', 'semeval2018', '--split', 'dev', '--seed', '42',
                '--ablation', ablation, '--C', '1', '--min-df', '2', '--run-id', run_id, '--results-dir', str(temp)])
        new = temp / 'semeval2018' / name / run_id / 'predictions_dev.csv'
        original = ROOT / 'results/baselines/semeval2018' / name / 'final-project-v1/predictions_dev.csv'
        a, b = pd.read_csv(original), pd.read_csv(new)
        assert a[['id','label','pred']].equals(b[['id','label','pred']]), name
        assert np.array_equal(a.prob_positive, b.prob_positive), name
        rows.append({'model': name, 'count': len(a), 'predictions_identical': True,
                     'probabilities_identical': True, 'original_sha256': file_hash(original),
                     'refit_sha256': file_hash(new)})
    report = {'scope': 'Five new train-only refits; development predictions compared in current installed environment. No test access.',
              'checked_utc': datetime.now(timezone.utc).isoformat(), 'runs': rows,
              'historical_roberta': 'Stored output consistency only; original checkpoints absent; training not reproduced.'}
    path = ROOT / 'results/final_project/reproduction_check.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('All five primary development refits exactly match saved predictions and probabilities.')


if __name__ == '__main__': main()
