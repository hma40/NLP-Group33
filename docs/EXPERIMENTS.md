# Reproducible model experiments

## Model definitions and ownership

- `model1.py` / `src/baseline.py --model 1`: majority-class `DummyClassifier`.
- `model2.py` / `src/baseline.py --model 2`: word unigram/bigram TF-IDF (`min_df=2`) and balanced logistic regression (`C=1`, `max_iter=1000`).
- `model3.py` / `src/train_features.py`: the same classifier plus the original six style, five VADER sentiment and two clause-contrast features. `--ablation sentiment` drops the style branch. The algorithms and all-feature branch order match the original implementation.
- `src/train_bert.py`: Twitter RoBERTa transformer baseline. The filename is historical; do not describe the current checkpoint as `bert-base-uncased` in the report.
- `src/evaluate.py`: common binary evaluation; accepts prediction CSVs and an optional gold CSV to verify IDs/labels independent of row order.

Data preparation and the original model results remain unchanged. Humor/idiomaticity remain separate auxiliary tasks. For idioms, the default input now includes the specified MWE and target sentence; `--input-mode text` explicitly requests the earlier sentence-only baseline. Other metadata, source labels and ratings do not become inputs. Context-aware models, transfer experiments and SARC learning-curve orchestration remain separate experimental work.

## Baseline workflow

Install `requirements.txt` (now including `vaderSentiment==3.3.2`), or the baseline/data `requirements-lock.txt`. No torch is needed for Models 1–3. The VADER package includes its own sentiment lexicon.

Run each root script with `--dataset semeval2018 --run-id YOUR_RUN`. Development is the default. Parameters `--C`, `--min-df`, `--ablation` and `--input-mode` are recorded alongside the training/dev file hashes, source hashes, Python/package versions and Git revision. Each run writes:

- `config.json`: frozen reconstruction settings/provenance.
- `predictions_dev.csv`: `id,label,pred,prob_positive`, with no original text.
- `metrics_dev.json`: count, positive precision/recall/F1, macro-F1, accuracy and confusion matrix with rows=true/columns=predicted, class order `[0,1]`.
- `dev_started.json`: exclusive reservation protecting completed and interrupted attempts.

Results live under `results/baselines/<dataset>/<model>/<run-id>/`. Reusing a completed stage is refused. Use different run IDs for development candidates. After choosing a configuration without consulting test, use the same settings/run ID with `--split test`. This refits the deterministic training pipeline on the same training data and evaluates the frozen configuration; it does not add dev rows to training. Test requires the completed matching development experiment and is reserved before test data are read. The test file hash is recorded at evaluation. Repeated test invocation is refused.

Changing only the Git commit after dev is allowed if source bytes, environment, data and parameters remain identical. The source hashes retain the actual code identity, including uncommitted edits. Changing implementation or package versions requires a new development run.

## Transformer workflow and binding

Install optional `requirements-bert.txt` or the tested Windows `requirements-bert-lock.txt`; torch 2.3+ is required by `torch.amp.GradScaler`. Select a GPU for real training. The tests use a tiny local random model on CPU without network downloads.

Use one explicit `--run-id` for `--search`, `--final --seeds 42 43 44`, and eventually `--eval-test --seeds 42 43 44`. Model directory names include the full model identifier plus a digest, rather than only its last path segment. Search resolves a remote model to an immutable commit. Local pretrained model/tokenizer files are hashed instead. Duplicate seeds and invalid numeric arguments are rejected.

The schema-v2 selected config binds:

- Dataset, full model ID, immutable revision/local-source hash, debug limit and input mode.
- Train/dev CSV SHA-256 values (test is not opened or hashed during search/final).
- Training implementation hashes, package versions and Git revision.
- Learning rate, batch size, maximum epochs, maximum token length, warmup and weight decay.

Final training validates identities/data/code/source before loading the tokenizer, applies the frozen preprocessing/optimizer settings, and reserves the stage exclusively. It refuses any existing final/partial/evaluated artifacts; `--force` cannot override this. Each saved final checkpoint directory gets a content fingerprint in the summary, binding weights and tokenizer files to that recorded training run.

Test evaluation checks config and checkpoint fingerprints before reading test. It reserves all requested seeds, records the test file hash, writes predictions and confusion matrices, and updates summary metrics after each seed. This preserves already completed seeds if a later seed fails. A completed or started evaluation cannot silently be repeated, even if prediction files are removed. New inference environment provenance is also recorded.

Historical `results/bert/semeval2018/twitter-roberta-base/` predictions and summaries remain intact. Legacy configs have no trustworthy data/revision bindings, so the tool does not invent or backfill them. Their matching old output directory is detected and protected. Use a fresh explicit run ID to create a schema-v2 experiment.

## Interrupted stages

Reservations are retained if training/evaluation crashes. This is deliberate: a partial stage must not be mistaken for an untouched experiment. Do not delete a test reservation and call the repeat evaluation a first evaluation. Keep the failed run and its artifacts for review; use a new run ID for an independently documented replacement experiment. The code blocks accidental overwrites, not a person deliberately deleting/relabeling experiments.

`--force` can replace only an unevaluated search-only config. Final runs, checkpoint files and evaluation artifacts remain immutable through the normal CLI. Never select a replacement experiment based on the old test score.

## Final project experiments

The `final-project-v1` study now contains the complete primary comparison, explicit A/B/C/D ablations, paired uncertainty, secondary traditional models, FigLang context comparison, 40 development error analyses, figures and the final report draft. Use `--ablation sentiment-only` for B and `--ablation sentiment-contrast` for C; legacy `sentiment` already includes contrast. `--input-mode context` serializes only preceding conversation and target, excluding annotation metadata.

See REPRODUCING_FINAL_RESULTS.md for executed commands and exact scope. Independent human annotation/agreement remain outstanding. Cross-dataset transfer and sample-size/full-SARC experiments were not run. Academic deliverables and drafting materials remain local and gitignored.
