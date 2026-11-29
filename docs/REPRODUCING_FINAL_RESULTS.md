# Reproducing and verifying final results

Run from the repository root using Windows PowerShell and Python 3.12. `requirements-lock.txt` pins the tested classical environment; `requirements-bert-lock.txt` adds optional Transformer dependencies for offline tiny-model tests. CI installs compatible declared dependencies on its configured platforms. The recorded local checks did not repeat a clean environment installation.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe src/download_data.py --verify-only
.\.venv\Scripts\python.exe src/validate_data.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Data acquisition/preprocessing commands and source access conditions remain in README.md and docs/DATASETS.md. Raw/processed corpora, private annotation forms and model weights are gitignored. A checkout containing only Git-tracked files must acquire the permitted sources and prepare matching splits first. Do not substitute another data release while claiming the recorded hashes.

## Verify saved experiments

```powershell
.\.venv\Scripts\python.exe src/complete_experiments.py --stage all
.\.venv\Scripts\python.exe src/verify_final_artifacts.py
.\.venv\Scripts\python.exe src/final_figures.py
```

With existing `final-project-v1` artifacts, the orchestrator reuses completed runs after checking current source/data hashes and recomputed metrics; it regenerates aggregate tables and paired intervals without retraining. If artifacts are absent, the same command executes the prespecified development, frozen-test, secondary and context stages. It does not select new settings from known test scores. Preserve `protocol.json`, `test_release.json`, configs and reservations. Interrupted runs require an explicit documented replacement namespace; never delete a test reservation to disguise repeat access.

`all_metrics.csv` and `all_predictions.csv` cover 56 classical evaluations plus six stored Transformer evaluations. Dataset/model/input-mode/split/seed distinguish rows. Main RoBERTa means use three seeds; the individual confusion matrix and qualitative sample use prespecified seed 42. Confidence intervals resample paired observable groups 5,000 times, seed 42. Auxiliary/context contrasts are exploratory.

## Independently refit the primary classical recipes

```powershell
.\.venv\Scripts\python.exe src/verify_reproduction.py
```

This writes new temporary train-only refits beneath `.cache/reproduction/`, loads development only, and compares IDs, gold, predictions and probabilities exactly with all five frozen primary recipes. `results/final_project/reproduction_check.json` records the executed check. This verifies the current installed environment; it is not a claim about every OS or a fresh installation. The expensive historical RoBERTa training is not reproduced: original checkpoints and immutable pretrained/training-text provenance are unavailable. Stored ID/gold/probability/metric/seed-summary consistency is verified separately in `roberta_verification.json`.
