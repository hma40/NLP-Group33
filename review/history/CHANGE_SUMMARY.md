# Final project changes and handoff

The core computational study and report draft are complete. Existing group work and historical Transformer outputs were preserved. No commit, push, merge, submission or expensive Transformer retraining was performed.

| Files | What changed and why |
| --- | --- |
| model1.py, model2.py, model3.py; src/baseline.py, src/features.py, src/train_features.py | Compatibility entry points now share model execution and outputs. Added explicit sentiment-only and sentiment-plus-contrast ablations, seed recording, idiom MWE inputs and FigLang context serialization. Preserved the original default 13 features and classifiers. |
| src/experiment.py, src/evaluate.py, src/train_bert.py | Added common metrics/ID-only predictions, provenance and train/dev fingerprints, immutable reservations, model identity/revision binding and checkpoint validation. Historical results remain intact. |
| src/complete_experiments.py, src/statistical_analysis.py | Executed the frozen primary comparison, four ablations, 21 secondary model/dataset combinations and two additional context conditions. Added aligned tables, stored Transformer checks and paired cluster bootstrap. |
| src/final_figures.py, results/final_project/ | Saved unified predictions and metrics for 62 evaluations, report tables, uncertainty, subtype recall, eight PNG/SVG figures, protocol, test release and verification records. |
| src/error_analysis.py, src/annotation_agreement.py; results/error_analysis/; docs/ANNOTATION_GUIDE.md | Prepared 40 development cases, disclosed AI-assisted interpretations, blank blinded human forms and honest agreement scoring. Corpus text and forms are private/gitignored. |
| tests/test_baselines.py, tests/test_experiment.py, tests/test_final_project.py, tests/test_train_bert.py; .github/workflows/tests.yml | Expanded regression coverage to 31 passing tests, including local tiny Transformers and overwrite/leakage rejection paths. Added core Windows/Linux and CPU Transformer CI configuration; remote CI has not run. |
| requirements files; .gitignore | Declared VADER, corrected the torch minimum and recorded tested environment pins; excluded private analyses, corpora, cache and weights. |
| docs/report_template.md, src/render_report.py, scripts/build_report_docx.py, scripts/render_report_word.py | Generated a result-backed Markdown and Word paper. Corrected UTF-8 table-symbol handling and stripped default title decoration/theme fonts. Final Word layout has eight body pages and one reference page, all visually inspected. |
| src/verify_reproduction.py, src/verify_final_artifacts.py | Verified five exact classical development refits and all 60,676 unified prediction rows against gold and reported metrics. Preserved 14 historical Git artifacts and checked data exclusions. |
| README.md, DATA_PREPARATION_CHECKLIST.md, docs/EXPERIMENTS.md, docs/COMPLETION_STATUS.md, docs/PROJECT_REQUIREMENTS.md, docs/REPRODUCING_FINAL_RESULTS.md, docs/PRESENTATION_OUTLINE.md | Reconciled stale status claims, mapped the supplied class instructions, documented reproduction limits and remaining team work, and supplied an eight-minute presentation outline with speaking notes. |

The humor and idiom sources added in the preceding dataset phase remain included and were evaluated separately here. We retained the other sources rather than deleting data to simplify the story. Humor, idiomaticity, sarcasm and irony labels are not pooled into fabricated mutually exclusive classes. SARC remains explicitly sampled; nikesh66 remains exploratory.

## Findings

| Primary model | Test positive F1 |
| --- | --- |
| Majority | 0.0000 |
| TF-IDF | 0.6167 |
| TF-IDF plus all features | 0.5973 |
| Twitter RoBERTa | 0.7462 ± 0.0050 across three seeds |

All features improve development F1 from 0.6258 to 0.6472, but the primary test difference is −0.0194 with 95% paired interval [−0.0484, 0.0092]. A held-out improvement is not established. Context concatenation gives mixed results. Auxiliary humor/idiom tasks have distinct gold meanings and limitations. The report explains these findings rather than claiming a universal gain or state-of-the-art performance.

## Verification and limits

31 local tests passed. Dependency consistency, all 29 source checksums and eight processed portions passed validation. All 62 evaluations' gold alignment, five scalar metrics, counts, probabilities and confusion matrices were verified. Five independent classical refits reproduced saved development predictions/probabilities exactly in the installed environment. Full fresh-install/other-platform reproducibility and original Transformer training reconstruction are not established. Native Word rendering initially encountered local script-policy/temp-directory restrictions; task-local command execution and an approved renderer invocation resolved them without changing execution policy. Render QA also caught and corrected title decoration and an encoding defect before delivery.

## What the group should do next

1. Complete independent human judgments using the two private forms, run agreement scoring, and review the AI-assisted qualitative interpretations. No human kappa is currently reported.
2. Confirm full author names, actual member contributions and final manuscript claims, then submit through the class process at the confirmed deadline.
3. Build slides from the timed presentation outline, assign speakers and rehearse/deliver the required eight-minute talk.
4. Review the intended Git changes and source terms before choosing to commit/push; remote CI is configured but unexecuted. Keep raw data, private forms and weights out of Git.

Optional research extensions include richer context, overlap-filtered transfer, full SARC/learning curves and stronger idiom models. They are not necessary to make the completed core report defensible and should use a fresh prespecified evaluation plan.
