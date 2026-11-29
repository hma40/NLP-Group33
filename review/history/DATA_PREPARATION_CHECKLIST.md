# Dataset preparation progress

All work is local; do not commit or push raw/processed social media text.

- [x] Inspect repository; preserve empty model placeholders and original exploration notebook.
- [x] Check Python 3.12 and existing `.venv`; no BERT dependencies installed.
- [x] Verify sources, current schemas, official test labels and source restrictions.
- [x] Complete SemEval 2018 first: verified Task A/B join, splits, audit and notebook.
- [x] Complete English iSarcasmEval with annotations and rephrasing protection.
- [x] Complete FigLang Twitter and Reddit separately, preserving labeled official tests.
- [x] Complete official SARC 2.0 balanced sample with streaming context lookup.
- [x] Complete nikesh66 with conflict removal and template-group splitting.
- [x] Validate all CSVs, leakage checks, statistics, plots and reproducibility.
- [x] Document teammate commands, dataset limitations and final observed counts.

See `docs/DATASETS.md` for provenance and decisions, and generated JSON audits for actual removals. Sampled SARC statistics must never be described as full-corpus statistics.

## Validated outcomes

- All 22 raw-source checksums pass; pinned download command and offline verification supplied.
- All 18 main CSVs reload and pass schema, binary label, nonempty input, ID, group, text-overlap, metadata-link, count and checksum checks.
- Full official SemEval/FigLang test membership, original targets and labels checked against raw sources; SARC sampled test identifiers/labels checked against official sequence records.
- All six exploration notebooks executed successfully in the project environment. Seven aggregate chart PNGs generated; primary dataset and comparison figures visually inspected for layout.
- Five regression tests cover minimal cleaning, transitive context/rephrasing/author links, duplicate bridge preservation, seeded stratification and bounded seeded reservoir sampling.
- Nested 1,000/5,000-example SARC training subsets created; dev/test files remain fixed.
- Cross-dataset overlap diagnostics saved; FigLang Reddit/SARC share 177 normalized targets. Future transfer experiments require derived source-training exclusions.
- No classifiers, model weights, commits or pushes created. Full-corpus SARC and larger source samples have not been run; the bounded default is complete.

## November 21: humor/idiom expansion

- [x] Research academic sources and inspect official releases/terms.
- [x] Add HaHackathon humor, preserve official dev/test, exclude four linked training rows.
- [x] Add English SemEval 2022 Task 2; verify reversed source label mapping and ID-joined dev gold.
- [x] Prepare MWE-disjoint local idiom splits and retain 916 official test records as explicitly unlabeled.
- [x] Extend download manifest (29 files), task catalog, preprocessing, exploration and validation.
- [x] Add exploration notebooks 07/08; refresh consolidated comparison.
- [x] Expand regression tests from five to eight, all passing.
- [x] Document separate task meanings and the limits of cross-category evaluation.

See docs/FIGURATIVE_EXPANSION.md. Original datasets and model placeholders retained; no joint-label dataset or classifier results fabricated.

## November 28: model integration and review fixes

- [x] Protect final/evaluated transformer artifacts, including partial attempts, from overwrite.
- [x] Bind new frozen configurations to full model identity/revision, source/data hashes and saved settings.
- [x] Verify saved checkpoint contents before test evaluation; retain historical RoBERTa results unchanged.
- [x] Declare VADER, raise the PyTorch minimum to 2.3, and supply tested model environment pins.
- [x] Preserve Models 1–3 default algorithms behind compatibility entry points; save configs, ID-only predictions and complete metrics.
- [x] Add sentiment/incongruity versus all-feature ablation commands and explicit MWE task input.
- [x] Implement the common evaluator and update README/experiment instructions.
- [x] Run all 25 regression tests, including offline tiny-transformer end-to-end tests, with no skips.
- [x] Save development outputs and verify unchanged baseline/default-feature scores; no real test evaluation performed.
- [x] Subsequently freeze `final-project-v1` recipes and complete the all-model final test comparison and A/B/C/D ablations.
- [x] Complete paired uncertainty, 40 AI-assisted development analyses, traditional secondary/context experiments, figures, final report draft and eight-minute presentation outline.
- [x] Run the expanded 31-test suite, revalidate all sources/splits and exactly reproduce five primary classical development refits.
- [ ] Collect actual independent human judgments/agreement, confirm member contributions, review the paper and build/rehearse/deliver the presentation.

See docs/EXPERIMENTS.md for run IDs, historical-run handling and failed-stage reservations.
