"""ID-aligned paired cluster bootstrap for positive-class F1 differences."""
import numpy as np
import pandas as pd


def align_predictions(gold, predictions):
    if gold.id.duplicated().any() or predictions.id.duplicated().any():
        raise ValueError('Duplicate example IDs')
    if set(gold.id) != set(predictions.id):
        raise ValueError('Different evaluation examples')
    aligned = predictions.set_index('id').loc[gold.id].reset_index()
    if not np.array_equal(gold.label.to_numpy(), aligned.label.to_numpy()):
        raise ValueError('Prediction labels disagree with gold')
    if not set(aligned.pred.unique()).issubset({0, 1}):
        raise ValueError('Nonbinary predictions')
    return aligned


def f1_from_counts(counts):
    tp, fp, fn = np.asarray(counts).T
    return np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float),
                     where=(2 * tp + fp + fn) != 0)


def paired_bootstrap(gold, reference, candidate, iterations=5000, seed=42):
    """Resample observable leakage groups, retaining paired predictions within each group.

    CIs are conditional on trained models and this dataset. Multiple secondary contrasts
    are exploratory; this routine does not fabricate independent observations from seeds.
    """
    a = align_predictions(gold, reference).pred.to_numpy()
    b = align_predictions(gold, candidate).pred.to_numpy()
    y = gold.label.to_numpy()
    groups = gold.group_id if 'group_id' in gold else gold.id
    codes, uniques = pd.factorize(groups)
    contributions = []
    for pred in [a, b]:
        row = np.column_stack([(y == 1) & (pred == 1), (y == 0) & (pred == 1), (y == 1) & (pred == 0)])
        sums = np.zeros((len(uniques), 3), dtype=int)
        np.add.at(sums, codes, row)
        contributions.append(sums)
    rng = np.random.default_rng(seed)
    deltas = []
    for start in range(0, iterations, 128):
        weights = rng.multinomial(len(uniques), np.full(len(uniques), 1 / len(uniques)),
                                  size=min(128, iterations - start))
        deltas.extend(f1_from_counts(weights @ contributions[1]) - f1_from_counts(weights @ contributions[0]))
    point = float(f1_from_counts(contributions[1].sum(axis=0)[None, :])[0]
                  - f1_from_counts(contributions[0].sum(axis=0)[None, :])[0])
    low, high = np.quantile(deltas, [.025, .975])
    return {'delta_f1': point, 'ci_low': float(low), 'ci_high': float(high),
            'groups': len(uniques), 'examples': len(gold), 'iterations': iterations, 'seed': seed,
            'method': 'paired percentile cluster bootstrap; resample group_id with replacement'}
