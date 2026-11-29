# NLP Group 33 — Detecting Verbal Irony in Social Media

The repository prepares five irony/sarcasm datasets plus two auxiliary humor/idiom datasets and implements all four model families. Models 1–3 now save configurations, predictions and complete metrics; committed SemEval 2018 Twitter RoBERTa results are available. See [experiment instructions](docs/EXPERIMENTS.md) for frozen runs, safeguards and validation. SemEval 2018 remains the primary irony benchmark. Read the [November 21 expansion report](docs/FIGURATIVE_EXPANSION.md) for the response to proposal feedback, source selection, new task meanings and limitations.

## Windows quick start

Run these PowerShell commands from the repository root. Python 3.12 is validated. The current machine already has `.venv`; teammates create their own environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/download_data.py --dataset semeval2018
.\.venv\Scripts\python.exe src/preprocess.py --dataset semeval2018
```

SemEval 2018 is then ready at `Data/Processed/semeval2018/{train,dev,test}.csv` with 3,067 / 767 / 784 examples. For all seven datasets, including both FigLang platforms, a manageable official SARC sample, humor and English idioms:

```powershell
.\.venv\Scripts\python.exe src/download_data.py --dataset all
.\.venv\Scripts\python.exe src/preprocess.py --dataset all
.\.venv\Scripts\python.exe src/validate_data.py
.\.venv\Scripts\python.exe src/explore_data.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m jupyter notebook Notebooks
```

Read [dataset terms, provenance and methodology](docs/DATASETS.md) before downloading or distributing data. The SARC download is about 430 MiB, and its streaming scan can take several minutes. No GPU, torch, transformers or sentiment downloads are needed for preparation. Requirements retain the previously listed libraries; `ijson` adds streaming. `requirements-lock.txt` records the tested Windows Python 3.12 environment. Use it instead of the unpinned requirements when exact package reproduction on Windows is required. On macOS/Linux use `python` in your environment instead of the Windows executable path.

The existing `Data/Raw` and `Data/Processed` capitalization is preserved for compatibility with the repository. Scripts resolve paths with `pathlib` relative to their own source files, so their working directory does not control output locations. Raw and processed text are gitignored. Downloads are pinned by revision and checksum in [the source manifest](config/dataset_sources.json), and `download_data.py --verify-only` checks local bytes without network access.

## Model interface for teammates

Each directory has identical train/dev/test CSV names. The eight prepared portions are `semeval2018`, `semeval2022`, `figlang2020/twitter`, `figlang2020/reddit`, `sarc`, `nikesh66`, `hahackathon`, and `semeval2022_idioms`.

The added tasks remain independent: `hahackathon` uses 1 = humorous (7,996 / 1,000 / 1,000); `semeval2022_idioms` uses 1 = idiomatic use of the specified MWE (3,043 / 378 / 372). Idiom splits are new local MWE-disjoint splits because official test gold is unavailable. Its separate `unlabeled_official_test.csv` has 916 English texts and must not enter labeled evaluation. Consult `src/dataset_catalog.py` for task meanings; do not treat humor/idiom labels as sarcasm gold or combine them into exclusive classes.

For idiomaticity, supply `mwe` to identify the target expression. `context` holds the preceding sentence and `following_context` the following sentence. Keep `source_label` and human annotations out of model inputs. Unlike the original sarcasm datasets, these new tasks retain sarcasm hashtags because they do not reveal humor/idiom gold labels.

```python
from pathlib import Path
import pandas as pd

folder = Path('Data/Processed/semeval2018')
train = pd.read_csv(folder / 'train.csv', keep_default_na=False)
dev = pd.read_csv(folder / 'dev.csv', keep_default_na=False)
X_train, y_train = train['text'], train['label']
X_dev, y_dev = dev['text'], dev['label']
```

Use `text` as the response-only input and `label` as the target. Keep capitalization, emojis and punctuation for linguistic features. Fit model vectorizers, feature scalers and classifiers only on training data. Tune with development positive-class F1; load test data for final evaluation after decisions are frozen. The schema also retains `id`, `irony_type`, JSON-list `context`, `source`, `platform`, `original_text` and available metadata. Subtypes and rephrasings are label-related metadata and must not enter ordinary target-only classifiers. Context experiments must use the same rows and splits for both model settings.

Use SemEval Task B codes **2 = situational irony; 3 = other verbal irony**, following the official README. Authors/threads/rephrasings/duplicates are grouped where observable; see the methodology for unavailable identifiers and near-duplicate limitations. All official tests are retained, except that SARC explicitly uses a sampled official test by default. Do not compare its sample score to published full-test numbers.

## SARC size experiments

Prepare a larger base pool once, then generate nested training subsets while retaining that base development/test split:

```powershell
.\.venv\Scripts\python.exe src/preprocess.py --dataset sarc --sarc-sample-size 70000 --sarc-test-size 2000
.\.venv\Scripts\python.exe src/sample_training.py --sizes 10000 20000 50000
```

The source pool must exceed the largest desired training size because of the 20% dev reservation and cleaning. The subset command rejects sizes larger than the actual prepared training set. Increasing the pool can require substantially more CPU/RAM for duplicate analysis; the default 10,000 + 2,000 selection is the locally validated configuration. Use `--sarc-test-size 0` only when full official-test preparation is feasible. Changing the source pool regenerates dev; use nested subsets of a fixed base for valid learning curves.

## Traditional baselines and feature ablations

Models 1–3 retain the existing default algorithms. The root scripts remain supported; reusable implementations now live in `src/baseline.py` and `src/features.py`. Model 1 uses `DummyClassifier(strategy="most_frequent")`. Model 2 uses word unigram/bigram TF-IDF and balanced logistic regression. Model 3 adds the original 13 style/sentiment/contrast features. VADER is declared in `requirements.txt` and bundles its lexicon.

Run development experiments from PowerShell:

```powershell
.\.venv\Scripts\python.exe model1.py --dataset semeval2018 --run-id baseline-v2
.\.venv\Scripts\python.exe model2.py --dataset semeval2018 --run-id baseline-v2
.\.venv\Scripts\python.exe model3.py --dataset semeval2018 --run-id baseline-v2
.\.venv\Scripts\python.exe model3.py --dataset semeval2018 --ablation sentiment --run-id baseline-v2
```

Outputs go to `results/baselines/<dataset>/<majority|tfidf|features-all|features-sentiment>/<run-id>/`: `config.json`, `predictions_dev.csv`, `metrics_dev.json`, and stage reservation files. Metrics include positive precision/recall/F1, macro-F1, accuracy and the `[0,1]` confusion matrix. Predictions contain `id,label,pred,prob_positive` without source text. New development settings require a new run ID. Both vectorizers and scalers are fitted on training data only.

After freezing a configuration, use the identical command with `--split test`. It requires a completed development run with matching data/code/settings/environment and refuses repeat evaluation. The completed `final-project-v1` study now contains dev/test predictions for Models 1–3 and all four feature ablations. Use `sentiment-only` for pure sentiment and `sentiment-contrast` for sentiment plus contrast; legacy `sentiment` is the latter. `src/evaluate.py` can independently recompute saved scores and verify gold IDs/labels:

```powershell
.\.venv\Scripts\python.exe src/evaluate.py results/baselines/semeval2018/tfidf/baseline-v2/predictions_dev.csv --gold Data/Processed/semeval2018/dev.csv
```

## Transformer baseline

`src/train_bert.py` fine-tunes Twitter RoBERTa (`cardiffnlp/twitter-roberta-base`), rather than the initially proposed `bert-base-uncased`. It uses target text for irony/sarcasm/humor. All model families default to explicit MWE + target input for idioms; use `--input-mode text` in a separate run for a sentence-only ablation. The completed context study compares TF-IDF target-only with context concatenation; Transformer context experiments remain future work.

Install optional transformer dependencies (PyTorch minimum 2.3 for the AMP API):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-bert.txt
```

`requirements-lock.txt` pins the baseline/data environment. `requirements-bert-lock.txt` extends it with the tested Windows Python 3.12 transformer environment. The separate heavyweight file keeps ordinary data preparation torch-free.

Use the same explicit run ID for each stage:

```powershell
.\.venv\Scripts\python.exe src/train_bert.py --dataset semeval2018 --run-id transformer-v2 --search
.\.venv\Scripts\python.exe src/train_bert.py --dataset semeval2018 --run-id transformer-v2 --final --seeds 42 43 44
```

Only after the experiment is frozen, the group may run the same invocation with `--eval-test --seeds 42 43 44`. Search/final never read `test.csv`. Search defaults to learning rates 1e-5/2e-5/3e-5, batch sizes 16/32 and 5 epochs, choosing positive-class dev F1 then macro-F1. Final training selects its best development epoch per seed.

New configurations pin the full model identity and exact remote commit (or local model/tokenizer directory hash), input mode, token limit, warmup, weight decay, training/dev file hashes, implementation hashes and environment metadata. Final training honors those saved settings. Test evaluation verifies the final checkpoint hashes. Run names include the model namespace and an identity digest, preventing different repositories with the same short name from colliding.

Final artifacts are immutable, even before test evaluation. `--force` only replaces search-only configurations; it cannot replace final or evaluated runs. Exclusive stage reservations block repeated/concurrent writes and mark failed attempts. Use a new `--run-id` for another experiment; do not delete reservation files to hide a previous test access. See [failure handling](docs/EXPERIMENTS.md).

Historical committed results in `results/bert/semeval2018/twitter-roberta-base/` remain unchanged. Their IDs, labels, probabilities, metrics and seed summaries were verified, while older configs lack the new bindings and original checkpoints are absent. This establishes output consistency, not reconstruction of historical training. Without a new run ID the CLI detects that historical directory and protects it. Start a new named experiment to use the updated pipeline.

New results go to `results/bert/<dataset>/<qualified-model-and-run-id>/`, including search/config, per-seed logs and predictions, subtype recall, summary, test evaluation log and reservation files. Checkpoints remain in gitignored `checkpoints/bert/`. The historical M1 Pro run timings are recorded in the saved artifacts; CUDA timings have not been measured.

Run all regression tests without network access:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Transformer tests build a tiny random model/tokenizer locally on CPU. They require the optional dependencies but no model downloads. Colab can use the same commands with `python` after installing requirements and preparing the dataset; select a GPU for the real transformer. Keep each experiment's stages in an environment with identical prepared data and implementation files. Preserve result artifacts and store checkpoints privately rather than committing weights.

## Outputs and ownership

- [Final result tables](results/final_project/main_comparison.csv), [ablation table](results/final_project/ablation.csv), [paired intervals](results/final_project/paired_bootstrap.csv), and `results/final_project/figures/`: primary and exploratory secondary evidence.
- [Reproduction guide](docs/REPRODUCING_FINAL_RESULTS.md): commands, verification evidence and historical-run limitations. Academic writing, presentation materials and their authoring scripts remain local and gitignored.
- [Annotation guide](docs/ANNOTATION_GUIDE.md): private blinded forms are ready; independent human judgments and contribution confirmation remain team work.

- [Preparation checklist](DATA_PREPARATION_CHECKLIST.md): current progress and validation status.
- [Dataset statistics](results/dataset_statistics/comparison.csv): report table with platform, annotation, loaded/processed sizes, splits, positive percentage, context, subtypes and limitations.
- `results/dataset_statistics/*.json`: detailed per-dataset missing-value, duplicate, conflict, cleaning and split audits, source-size metadata, and output checksums.
- `results/dataset_statistics/cross_dataset*_overlap.csv`: transfer-experiment overlap diagnostics. FigLang Reddit and the SARC sample share 177 normalized targets; filter source training against target evaluation in a separately documented derived experiment before interpreting transfer scores.
- `results/figures/`: class distributions, length histograms, split sizes and size comparison. SARC charts describe the sample.
- `Notebooks/01_...` through `08_...`: individual exploration and consolidated comparison (06), including humor (07) and idioms (08). Notebooks show aggregates, avoiding restricted text in outputs. The original `exploration.ipynb` is preserved.

The reusable model/evaluation modules now have implementations; compatibility root entry points are retained. Share code, result metrics, ID-only predictions and documentation. Keep corpus text and weights out of Git. The nikesh66 results are exploratory: its 5,000 input rows yield 224 nonconflicting unique texts and are split by template, with unverified provenance.
