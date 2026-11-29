# Final project completion ledger

Audit basis: remote/local `main` at `5d72defe75be173e761aec522dad6d9c55cdfd09`, plus the existing uncommitted integration fixes. The GitHub connector confirmed the remote head matches the checkout. Existing work is preserved; no reset, merge, commit or push is authorized by this document.

The attachment contains the completion brief; no separate original submitted proposal is present. During execution the user supplied the class Final Project page text: 6–10 single-spaced pages excluding references, suggested ACL style, an eight-minute presentation, baseline comparisons, an implemented component, data separation and contribution tracking. These now govern the deliverables; see PROJECT_REQUIREMENTS.md. The initial missing-rubric warning is resolved for the supplied requirements.

## Priorities at takeover

| Priority | Requirement | Initial status | Action |
|---|---|---|---|
| Essential | Seven datasets/eight portions, fixed splits | Complete and verified previously; recheck required | Run dataset/source validation without regenerating splits |
| Essential | Models 1–4 integrated | Implemented and verified by 25 local tests in preceding work | Preserve compatibility wrappers and frozen-run safeguards |
| Essential | RoBERTa results for seeds 42/43/44 | Implemented; artifact verification required | Recompute metrics, match IDs/labels/logs; do not retrain |
| Essential | Full A/B/C/D ablations | Incomplete: pure sentiment B missing; legacy sentiment option actually includes contrast | Add explicit variants, control classifier settings, run dev first |
| Essential | Main final held-out comparison | Incomplete for traditional models | Freeze a preregistered protocol, then evaluate all specified variants once |
| Essential | Paired uncertainty, unified tables/predictions/figures | Incomplete | Build ID-aligned analysis and bootstrap differences |
| Essential | Final academic report draft | Incomplete | Write from generated results and verified references |
| Important | Other datasets, including auxiliaries | Incomplete experimental evaluation | Run traditional baselines with separate task meanings |
| Important | FigLang target/context comparison | Incomplete | Paired TF-IDF experiment, identical rows and settings |
| Important | 30–50 development error examples | Incomplete | Produce local-only examples and transparent AI-assisted analyses |
| Important | Human annotation guide/sample | Incomplete | Prepare blinded forms; judgments and agreement remain blocked on humans |
| Important | CI configuration | Incomplete; no confirmed remote CI run | Add offline synthetic tests workflow; distinguish configuration from execution |
| Optional | Transformer on every secondary dataset | Not required by supplied brief | Reuse primary results; local hardware is CPU only |
| Optional | Actual BERT-base experiment | Not required unless absent rubric demands it | Report Twitter RoBERTa accurately |
| Optional | Transfer and full-corpus SARC experiments | Not required for the essential core | Avoid uncontrolled scope expansion; document what is not run |
| Resolved in part | Official requirements and original proposal compliance | Class requirements subsequently supplied; original proposal unavailable | Verify supplied requirements; no claim of line-by-line original-proposal compliance |
| Blocked | Human agreement statistics | Blocked by missing actual judgments | Never substitute AI judgments for human annotators |

## Execution record

This ledger is supplemented by `results/final_project/` machine-readable manifests, tables, checks and figures. FINAL_REPORT.md and FINAL_REPORT.docx distinguish verified experiments, historical evidence, exploratory analyses, and work requiring the team.

## Completed work

- Integrated model entry points, shared schema/evaluation, train-only fitting, run reservations and frozen data/code/model provenance. Preserved existing algorithms, group work and all 14 historical RoBERTa artifacts.
- Added explicit B sentiment-only and C sentiment-plus-contrast variants alongside A lexical and D all features. Frozen primary settings and test release are recorded under `final-project-v1`.
- Executed 56 classical evaluations: ten primary, 42 secondary (three models × seven portions × two splits) and four additional context evaluations. Verified six historical RoBERTa seed/split outputs without retraining.
- Generated unified predictions, all metrics, per-run/aggregate comparisons, confusion matrices, subtype development recall and 5,000-replicate paired cluster-bootstrap differences. All saved evaluation metrics and gold IDs/labels were checked.
- Created eight figures in PNG/SVG, report tables and a report with verified references, results, linguistic discussion, negative findings, limitations and disclosed contributions/AI assistance.
- Rendered the Word report through native Word and the packaged document rasterizer; inspected all nine pages. Eight single-spaced body pages plus one reference page meet the supplied length guidance.
- Inspected 40 purposively selected development cases and labeled every interpretation AI-assisted. Prepared separate private blinded A/B forms, annotation instructions and agreement scoring that refuses blank identities/judgments.
- Added a timed eight-minute presentation outline and speaking notes. No finished slide deck or delivered presentation is claimed.
- Added Windows/Linux core and offline CPU Transformer CI jobs. Configuration is local; no remote CI execution is claimed.

## Verification actually executed

- 31 unit/regression tests passed, including local tiny Transformer training/search/evaluation and rejection paths; no model downloads were required.
- `pip check` passed; all 29 source checksums passed; all eight processed portions passed schema, labels, IDs, grouping, counts and hash validation. Official test retention/source alignment passed where applicable.
- Full experiment orchestrator rechecked all existing outputs. Five independent train-only primary refits exactly matched saved development predictions and probabilities in the installed environment; see `reproduction_check.json`.
- All report numbers derive from saved prediction/evaluation tables. Historical Transformer output consistency is established; original training reconstruction is not.
- Raw/processed data, private forms, checkpoints and cache artifacts remain gitignored. Nothing was committed, pushed or merged.

## Main findings

SemEval test positive F1: majority 0.0000, TF-IDF 0.6167, all features 0.5973, Twitter RoBERTa 0.7462 ± 0.0050 (three-seed sample SD). D–A is −0.0194 with 95% paired interval [−0.0484, 0.0092]. A held-out feature improvement is not established, despite higher development F1. Context concatenation is mixed; humor and unseen-MWE idiomaticity remain separate auxiliary tasks. No cross-dataset transfer or full-corpus SARC experiment was run.

## Remaining team actions

1. Have two real annotators independently complete the private forms, then compute agreement and review AI-assisted interpretations. No human agreement statistic currently exists. This is a requested project component, not an added class requirement.
2. Confirm full author names and each member's actual completed contribution. Review the manuscript and references before submitting; provided responsibilities are not evidence that every planned role was completed.
3. Build slides from PRESENTATION_OUTLINE.md, assign speakers, rehearse to eight minutes, and deliver the presentation. Confirm the actual deadline/submission destination locally.
4. If sharing changes, review intended files and data terms first. No commit/push/merge has been performed. Remote CI can run only after the team chooses to publish the workflow.

Optional future research remains richer context/incongruity models, dev-only regularization, stronger idiom representations, overlap-filtered transfer and full SARC/learning curves. These are outside the completed core and must use a new prespecified evaluation plan. Do not retune on the known test findings.
