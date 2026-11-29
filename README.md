# Verbal irony detection in social media

Classify irony and sarcasm with majority, TF-IDF, handcrafted-feature and Twitter RoBERTa models. SemEval 2018 Task A is the primary benchmark. Humor and idiomaticity are separate auxiliary classification tasks.

## Repository structure

```text
.
├── model1.py                   # Majority-class baseline
├── model2.py                   # TF-IDF plus logistic regression
├── model3.py                   # TF-IDF plus linguistic features
├── src/                        # Data preparation, models and evaluation
├── config/dataset_sources.json # Pinned download sources and checksums
├── Data/
│   ├── Raw/                    # Downloaded corpora, local only
│   └── Processed/              # Train/dev/test CSVs, local only
├── results/
│   ├── baselines/              # Classical configurations and predictions
│   ├── bert/                   # Stored Transformer runs
│   ├── final_project/          # Combined metrics, intervals and figures
│   ├── dataset_statistics/     # Counts, audits and overlap diagnostics
│   └── error_analysis/         # Development sample IDs and model outcomes
├── Notebooks/                  # Dataset exploration
├── tests/                      # Data, model and experiment regression tests
├── docs/                       # Technical methods and reproduction guide
├── review/                     # Separate review instructions and history
└── requirements*.txt           # Dependencies and tested environment pins
```

## Get started

Use Python 3.12. From the repository root in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/download_data.py --dataset semeval2018
.\.venv\Scripts\python.exe src/preprocess.py --dataset semeval2018
```

On macOS/Linux, create the environment with `python3.12 -m venv .venv` and use `.venv/bin/python` for the same commands. `requirements-lock.txt` records the tested Windows classical-model environment.

The primary split contains 3,067 training, 767 development and 784 official test examples. Read [dataset sources and terms](docs/DATASETS.md) before obtaining or redistributing corpora. Text and model weights remain local; Git includes preparation code, source manifests, aggregate statistics and text-free predictions.

## Run the classical models

Evaluate development data first. Choose a new run ID for each configuration:

```powershell
.\.venv\Scripts\python.exe model1.py --dataset semeval2018 --run-id example-v1
.\.venv\Scripts\python.exe model2.py --dataset semeval2018 --run-id example-v1
.\.venv\Scripts\python.exe model3.py --dataset semeval2018 --run-id example-v1
```

| Model | Implementation | Inputs |
| --- | --- | --- |
| 1 | Most-frequent training label | Class prior |
| 2 | Word unigram/bigram TF-IDF and balanced logistic regression | Target text |
| 3 | Model 2 plus 13 standardized numerical features | Target text, sentiment, clause contrast and style |
| 4 | Fine-tuned `cardiffnlp/twitter-roberta-base` | Tokenized target text |

Classical defaults use `C=1`, `min_df=2`, seed 42 and train-only vectorizer/scaler fitting. Model 3 supports controlled feature ablations:

```powershell
# B: TF-IDF plus five sentiment features
.\.venv\Scripts\python.exe model3.py --dataset semeval2018 --ablation sentiment-only --run-id example-v1
# C: add two clause-contrast features
.\.venv\Scripts\python.exe model3.py --dataset semeval2018 --ablation sentiment-contrast --run-id example-v1
```

A is Model 2; D is Model 3 with the default `--ablation all`. The legacy `sentiment` option means sentiment plus contrast.

After selecting a configuration using development data, append `--split test` to its identical command:

```powershell
.\.venv\Scripts\python.exe model2.py --dataset semeval2018 --run-id example-v1 --split test
```

Each run saves `config.json`, `predictions_<split>.csv`, `metrics_<split>.json` and reservation files under `results/baselines/<dataset>/<model>/<run-id>/`. Predictions contain `id,label,pred,prob_positive`. Metrics include positive precision/recall/F1, macro-F1, accuracy and confusion matrices ordered `[0,1]`. Completed stages cannot be overwritten; test requires matching development data, code, environment and settings.

## Run Twitter RoBERTa

Install optional dependencies. A GPU is recommended for full training; offline regression tests use a tiny CPU model.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-bert.txt
.\.venv\Scripts\python.exe src/train_bert.py --dataset semeval2018 --run-id example-roberta --search
.\.venv\Scripts\python.exe src/train_bert.py --dataset semeval2018 --run-id example-roberta --final --seeds 42 43 44
# Run only after the configuration and checkpoints are frozen:
.\.venv\Scripts\python.exe src/train_bert.py --dataset semeval2018 --run-id example-roberta --eval-test --seeds 42 43 44
```

Search selects settings on development data. Final training and evaluation bind model identity, data/code hashes and checkpoint fingerprints. New outputs go under `results/bert/`; weights go under the ignored `checkpoints/` directory. See [experiment safeguards](docs/EXPERIMENTS.md) for interrupted runs and historical artifacts. `requirements-bert-lock.txt` records the tested Windows Transformer environment.

## Use other datasets and inputs

Prepared dataset names are `semeval2018`, `semeval2022`, `figlang2020/twitter`, `figlang2020/reddit`, `sarc`, `nikesh66`, `hahackathon` and `semeval2022_idioms`. Download/preparation uses `--dataset figlang2020` for both FigLang portions, or `--dataset all` for all sources:

```powershell
.\.venv\Scripts\python.exe src/download_data.py --dataset all
.\.venv\Scripts\python.exe src/preprocess.py --dataset all
.\.venv\Scripts\python.exe src/validate_data.py
.\.venv\Scripts\python.exe src/explore_data.py
```

All portions use train/dev/test CSVs with `id`, `text`, `label` and metadata. Fit only on training, tune on development and reserve test for frozen evaluation. Source labels, irony subtypes, ratings and rephrasings are excluded from model inputs.

- FigLang context: use `model2.py --dataset figlang2020/twitter --input-mode context --run-id example-context`; the default is target text only. Compare the same rows/splits.
- Idiomaticity: `--dataset semeval2022_idioms` defaults to specified MWE plus target sentence. `--input-mode text` requests a sentence-only variant. The local split is MWE-disjoint; 916 official test records have no gold labels and are excluded from labeled evaluation.
- Humor: `--dataset hahackathon` predicts humorous versus non-humorous text. Its labels are separate from sarcasm labels.
- SARC: the default is a bounded official-source sample. Scores do not represent the full corpus. See [sampling and leakage methods](docs/DATASETS.md) and `src/sample_training.py --help` for size experiments.

## Inspect results and verify experiments

The recorded `final-project-v1` study includes primary ablations, traditional models on seven secondary portions, FigLang context comparisons and stored three-seed RoBERTa predictions.

| Primary model | Test positive F1 |
| --- | --- |
| Majority | 0.0000 |
| TF-IDF | 0.6167 |
| TF-IDF plus all features | 0.5973 |
| Twitter RoBERTa | 0.7462 ± 0.0050 seed standard deviation |

The all-feature minus TF-IDF test difference is −0.0194 with a 95% paired bootstrap interval [−0.0484, 0.0092]. A held-out feature improvement is not established. Stored RoBERTa predictions/metrics are verified; original training checkpoints and complete historical training provenance are unavailable.

- [Primary comparison](results/final_project/main_comparison.csv), [ablations](results/final_project/ablation.csv), [paired intervals](results/final_project/paired_bootstrap.csv) and [figures](results/final_project/figures/).
- [All evaluation metrics](results/final_project/all_metrics.csv) and [text-free predictions](results/final_project/all_predictions.csv).
- [Dataset statistics](results/dataset_statistics/comparison.csv), [auxiliary dataset methods](docs/AUXILIARY_DATASETS.md) and [reproduction guide](docs/REPRODUCING_FINAL_RESULTS.md).

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe src/download_data.py --verify-only
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe src/verify_final_artifacts.py
.\.venv\Scripts\python.exe src/verify_reproduction.py
```

The refit check trains five primary classical recipes and compares development predictions/probabilities exactly. It does not retrain RoBERTa or read test data. To verify an individual prediction file, use `src/evaluate.py <predictions.csv> --gold <gold.csv>`. Full orchestration commands and verification limits are documented in [the reproduction guide](docs/REPRODUCING_FINAL_RESULTS.md).
