"""Compute agreement only after two real independent annotators fill the blinded forms."""
import argparse
import json

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def agreement(a, b):
    for frame in [a, b]:
        if frame.id.duplicated().any() or frame.annotator_id.astype(str).str.strip().eq('').any():
            raise ValueError('Require unique example IDs and actual annotator identities, not blank templates.')
        if len(set(frame.annotator_id)) != 1:
            raise ValueError('One independent annotator per form.')
        if not set(frame.judgment.astype(str)).issubset({'0', '1', 'uncertain'}):
            raise ValueError('Judgments must be 0, 1, or uncertain; blanks are not annotations.')
    if a.annotator_id.iloc[0] == b.annotator_id.iloc[0] or set(a.id) != set(b.id):
        raise ValueError('Need two different annotators and the same examples.')
    joined = a.merge(b, on='id', validate='one_to_one', suffixes=('_a', '_b'))
    usable = joined.loc[~joined.judgment_a.astype(str).eq('uncertain') & ~joined.judgment_b.astype(str).eq('uncertain')]
    if len(usable) < 2:
        raise ValueError('Not enough paired binary human judgments.')
    left, right = usable.judgment_a.astype(int), usable.judgment_b.astype(int)
    kappa = float(cohen_kappa_score(left, right))
    return {'paired_examples': len(joined), 'binary_pairs': len(usable), 'uncertain_pairs_excluded': len(joined) - len(usable),
            'agreement_fraction': float(left.eq(right).mean()), 'cohen_kappa': kappa if pd.notna(kappa) else None,
            'note': 'Agreement on a purposive disagreement sample; not population annotation reliability.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotator_a')
    parser.add_argument('annotator_b')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = agreement(pd.read_csv(args.annotator_a, keep_default_na=False, dtype=str),
                       pd.read_csv(args.annotator_b, keep_default_na=False, dtype=str))
    with open(args.output, 'x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
