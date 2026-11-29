# Review workspace

This directory separates review instructions, process history and provisional interpretations from executable models, technical documentation and measured results. Files in `history/` are records of earlier work, not current status or verified contribution claims.

## Remaining work

1. Two independent reviewers should complete the blinded A/B forms using [the annotation guide](ANNOTATION_GUIDE.md). Do not read model outcomes or AI-generated interpretations before judging the forms. Record real identities and mark ambiguous cases uncertain.
2. Compute agreement only after real judgments exist. Review disagreements afterward without replacing the original independent forms. No completed human agreement result currently exists.
3. Review the 40 [provisional interpretations](analysis/qualitative_analysis.csv) after independent annotation. Preserve their AI-assistance attribution; they are not human annotations or new gold labels. Tag counts describe a selected disagreement sample, not population frequencies.
4. Confirm full author names and each member's actual contribution. Historical role assignments are plans unless supported by completed work; do not infer participation from an assignment alone.
5. Review manuscript claims, citations and framing. The core measured finding is a development gain without an established held-out feature improvement. Confirm limits around historical Transformer provenance, sampling and auxiliary task meanings.
6. Build slides and rehearse the eight-minute presentation using the existing local outline. Confirm the submission deadline and destination, then perform the required class submission.

## Files and commands

| Location | Contents |
| --- | --- |
| `ANNOTATION_GUIDE.md` | Independent judgment procedure, uncertainty and blinding |
| `annotation_agreement.py` | Agreement calculator; rejects blank forms and shared identities |
| `analysis/` | AI-assisted case interpretations and descriptive tag counts |
| `private/` | Local-only examples, blank/completed forms and outputs; ignored by Git |
| `history/` | Preparation checklist, role notes, requirements, proposal-response context and completion records |

Generate missing private forms from the prepared datasets and saved predictions:

```powershell
.\.venv\Scripts\python.exe src/error_analysis.py
```

This retains the existing fixed development sample and never overwrites existing A/B forms. `development_cases_private.csv` includes model outcomes; annotators should see only their separate blinded form. Selection IDs and text-free model outcomes remain under `results/error_analysis/`.

After independent judgments are complete:

```powershell
.\.venv\Scripts\python.exe review/annotation_agreement.py review/private/annotator_A_private.csv review/private/annotator_B_private.csv --output review/private/human_agreement.json
```

Paper and presentation files remain local and gitignored under `docs/`, along with their authoring scripts, as previously requested. They are not included in this directory's Git upload. No raw corpus text, completed forms or model weights should be uploaded. This directory's instructions, provenance notes and text-free analysis files are tracked separately from project documentation.
