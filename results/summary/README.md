# Test results: Models 1-4 on all 8 datasets

Bold marks the best model per dataset.
Model 4 values are the mean ± standard deviation over 3 seeds (42, 43, 44); Models 1-3 are single runs.

## Positive-class F1 (main metric)

![Test F1 for Models 1-4 on all 8 datasets](all_models_test_f1.png)

| Dataset | Majority | TF-IDF | TF-IDF + features | Twitter RoBERTa |
|---|---|---|---|---|
| semeval2018 | 0.000 | 0.617 | 0.597 | **0.746 ± 0.005** |
| semeval2022 | 0.000 | 0.273 | 0.272 | **0.398 ± 0.026** |
| figlang2020/twitter | 0.667 | 0.669 | 0.647 | **0.768 ± 0.004** |
| figlang2020/reddit | 0.667 | 0.594 | 0.623 | **0.702 ± 0.017** |
| sarc | 0.653 | 0.581 | 0.603 | **0.682 ± 0.005** |
| nikesh66 | 0.000 | **1.000** | 0.696 | 0.396 ± 0.343 |
| hahackathon | 0.762 | 0.827 | 0.828 | **0.956 ± 0.006** |
| semeval2022_idioms | 0.674 | 0.580 | 0.544 | **0.820 ± 0.036** |

## Macro F1

| Dataset | Majority | TF-IDF | TF-IDF + features | Twitter RoBERTa |
|---|---|---|---|---|
| semeval2018 | 0.376 | 0.656 | 0.647 | **0.775 ± 0.008** |
| semeval2022 | 0.462 | 0.527 | 0.513 | **0.619 ± 0.021** |
| figlang2020/twitter | 0.333 | 0.651 | 0.636 | **0.744 ± 0.010** |
| figlang2020/reddit | 0.333 | 0.620 | 0.630 | **0.688 ± 0.005** |
| sarc | 0.326 | 0.606 | 0.624 | **0.667 ± 0.017** |
| nikesh66 | 0.340 | **1.000** | 0.758 | 0.562 ± 0.192 |
| hahackathon | 0.381 | 0.799 | 0.793 | **0.942 ± 0.009** |
| semeval2022_idioms | 0.337 | 0.606 | 0.571 | **0.800 ± 0.045** |

## Accuracy

| Dataset | Majority | TF-IDF | TF-IDF + features | Twitter RoBERTa |
|---|---|---|---|---|
| semeval2018 | 0.603 | 0.661 | 0.654 | **0.779 ± 0.009** |
| semeval2022 | **0.857** | 0.662 | 0.632 | 0.747 ± 0.022 |
| figlang2020/twitter | 0.500 | 0.652 | 0.636 | **0.747 ± 0.008** |
| figlang2020/reddit | 0.500 | 0.622 | 0.631 | **0.689 ± 0.005** |
| sarc | 0.484 | 0.608 | 0.625 | **0.668 ± 0.015** |
| nikesh66 | 0.516 | **1.000** | 0.774 | 0.634 ± 0.104 |
| hahackathon | 0.615 | 0.803 | 0.799 | **0.945 ± 0.008** |
| semeval2022_idioms | 0.508 | 0.608 | 0.573 | **0.803 ± 0.044** |

## Notes

- Model 4 hyperparameters were chosen per dataset on dev data (learning rate 1e-5/2e-5/3e-5, batch size 16/32,
  up to 5 epochs); test was evaluated once afterwards. Runs are under `results/bert/<dataset>/`.
- Models 1-3 were retrained and retested from scratch on 2026-12-05 (run ID `rerun-20261205`, pinned
  `requirements-lock.txt` environment): all 48 dev/test scores and every predicted label matched the stored results.
- Model 1 always predicts the majority class, so its positive F1 is 0 whenever the positive class is the minority.
- nikesh66 has only 31 test examples, so its scores are very noisy; one Model 4 seed predicted every example
  as negative (F1 = 0), which explains its large standard deviation. Its texts are highly repetitive
  templates (see docs/DATASETS.md), which is why TF-IDF scores a perfect 1.000; treat it as exploratory only.
- hahackathon is humor detection and semeval2022_idioms is idiomaticity detection, not irony/sarcasm.
- The full per-metric table, including standard deviations, is in `all_models_test.csv`.
