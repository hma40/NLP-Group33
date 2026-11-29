# Independent development annotation guide

## Purpose and status

Two group members should independently judge the 40 prepared development examples before discussing them. Forms `review/private/annotator_A_private.csv` and `review/private/annotator_B_private.csv` are blank local-only templates. A/B are slots, not fabricated people. Enter each real annotator's identity in `annotator_id`. No agreement result exists until actual judgments are supplied.

This is a purposive disagreement sample, selected with seed 42: ten cases each where lexical TF-IDF succeeds and seed-42 RoBERTa fails, the reverse, handcrafted features help, and handcrafted features hurt, with unique IDs. It is designed for qualitative investigation, not population prevalence or an unbiased human-performance estimate. Forms omit gold/model labels and sampling buckets to reduce anchoring. Do not inspect `results/error_analysis/case_outcomes.csv` or the AI analysis before independently judging your form.

## Fields

- `judgment`: `1` if irony/sarcasm is supported by the available wording; `0` for a literal/non-ironic interpretation; `uncertain` if missing context or ambiguity prevents a defensible binary judgment.
- `confidence`: low, medium or high.
- `phenomena`: optional semicolon-separated tags: explicit sentiment contrast, implicit incongruity, situational contradiction, context missing, exaggeration, literal positive, literal negative, humor possible, idiom/metaphor possible, ambiguous.
- `notes`: a brief reason grounded in the text. Distinguish observed wording from inferred intentions. Do not introduce personal assumptions about demographic or political groups.

Positive sentiment, negative criticism, capitalization, emojis, quoted speech, idioms and humor are not individually sufficient evidence of irony. A positive evaluation juxtaposed with an adverse event can support inversion. Implicit incongruity often needs pragmatic/world knowledge, but missing content is a reason for uncertainty, not an automatic ironic label. Figurative categories can overlap. Gold Task B codes are not provided in blinded forms and do not exactly equal explicit/implicit incongruity.

## Procedure

1. Each annotator completes a separate copy independently; no model outputs or AI notes should be consulted.
2. Preserve original IDs and texts. Use all 40 rows; mark uncertain rather than leaving blanks.
3. Save completed files locally under private filenames. Do not commit restricted tweet text.
4. Run `python review/annotation_agreement.py path/to/a_private.csv path/to/b_private.csv --output review/private/human_agreement.json` with the project environment's Python.
5. The script rejects empty judgments, shared annotator identities, mismatched IDs and insufficient paired data. It reports raw agreement and Cohen's kappa on paired binary judgments, separately counting uncertain pairs. Kappa can be undefined when there is no marginal variation; the script reports null rather than inventing reliability.
6. Discuss disagreements afterward and preserve the independent judgments. Any adjudication is a separate artifact, not a replacement for the original agreement calculation.

`review/analysis/qualitative_analysis.csv` contains AI-assisted interpretations of the same examples, clearly labeled as such. It is useful for a draft discussion but is not human annotation, validation of the gold labels, or a substitute for this procedure.
