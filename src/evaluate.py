"""Shared binary metrics and an evaluator for ID-aligned prediction CSVs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def metrics(labels, predictions):
    return {'precision': float(precision_score(labels, predictions, zero_division=0)),
            'recall': float(recall_score(labels, predictions, zero_division=0)),
            'f1_positive': float(f1_score(labels, predictions, zero_division=0)),
            'macro_f1': float(f1_score(labels, predictions, average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(labels, predictions)),
            'confusion_matrix': confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
            'confusion_matrix_labels': [0, 1]}


def prediction_frame(frame, predictions, probabilities):
    if frame.id.duplicated().any() or len(frame) != len(predictions) or len(frame) != len(probabilities):
        raise ValueError('Predictions require one unique ID and one probability per example.')
    if not set(frame.label.unique()).issubset({0, 1}) or not set(np.unique(predictions)).issubset({0, 1}):
        raise ValueError('Labels and predictions must be binary.')
    if not np.isfinite(probabilities).all() or not ((np.asarray(probabilities) >= 0) & (np.asarray(probabilities) <= 1)).all():
        raise ValueError('Invalid positive-class probabilities.')
    return pd.DataFrame({'id': frame.id.to_numpy(), 'label': frame.label.to_numpy(),
                         'pred': predictions, 'prob_positive': probabilities})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--gold', type=Path, help='Optional gold CSV; verify IDs and labels by ID, not row order')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions, keep_default_na=False, dtype={'id': str})
    prediction_frame(frame, frame.pred.to_numpy(), frame.prob_positive.to_numpy())
    if args.gold:
        gold = pd.read_csv(args.gold, keep_default_na=False, dtype={'id': str}).set_index('id', verify_integrity=True)
        if set(frame.id) != set(gold.index) or not np.array_equal(frame.label, gold.loc[frame.id].label):
            raise ValueError('Saved predictions do not match the supplied gold IDs/labels.')
    result = json.dumps(metrics(frame.label, frame.pred), indent=2)
    if args.output:
        with args.output.open('x', encoding='utf-8') as out:
            out.write(result + '\n')
    print(result)


if __name__ == '__main__':
    main()
