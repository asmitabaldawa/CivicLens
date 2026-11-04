# Dataset Card — proddatasets

## Provenance
These are representative/synthetic test datasets for CivicLens, modelled on three Indian public-consultation sources described in the CivicLens dataset-testing handoff. They are **not real downloaded MyGov submissions**. Real MyGov data requires separate access, permission, and reuse-term review before collection (see handoff §4 and §7).

| File | Modelled source | Rows | Suggested local name (handoff §8) |
|---|---|---:|---|
| `mygov_open_data_license.csv` | Government Open Data Use License – India (MyGov) | 34 | `mygov_open_data_license` |
| `mygov_data_accessibility_2022.csv` | Draft India Data Accessibility and Use Policy 2022 (MyGov) | 34 | `mygov_data_accessibility_policy_2022` |
| `mygov_intra_village_road_coding_2026.csv` | Intra-village Road Coding and Grading System (MyGov / MoPR) | 23 | `mygov_intra_village_road_coding_2026` |

## Intended use
- End-to-end smoke testing of CivicLens ingestion → profiling → analysis pipeline.
- Verifying automatic column-role detection and adaptive module activation.
- Testing clause-aware feedback (clause references included).
- Testing coordination-risk detection (near-duplicate clusters included).
- Cross-consultation comparison (Datasets 1 and 2 are related data-policy consultations; Dataset 3 is a different domain).
- Small domain-shift generalization testing (Dataset 3).

## Limitations
- Synthetic data: comment text, author IDs, dates, and ratings are generated, not sourced from real consultations.
- Small size (23–34 rows per file): suitable for smoke tests, not for training supervised models or reporting statistically significant evaluation metrics.
- No attachment text (PDF suggestion uploads mentioned on the source pages are not represented).
- No `emotion_label` or `constructiveness_label` reference columns; those are produced by the pipeline, not supplied.
- Real MyGov data may have different schemas, missing fields, pagination gaps, or access restrictions not represented here.

## Privacy considerations
- No real personal data is included.
- `author_id` values are pseudonymized synthetic identifiers (e.g. `USR-0011`, `SPAM-AUTH-1`).
- No sensitive personal attributes are inferred or published.

## Known biases
- Comments are written in English; no multilingual or code-mixed Indian-language feedback is represented.
- Regional distribution is synthetic and may not reflect actual consultation participation.
- Spam clusters are deliberately planted; real coordination patterns may be more varied.

## Verification
Each dataset was loaded through `utils.data_loader.load_dataframe`, profiled with `utils.profiler.profile_dataframe`, and run through `analysis.pipeline.run_pipeline`. All nine analysis modules produced output on all three datasets (sentiment, emotion, constructiveness, topics, coordination, arguments, blindspots, temporal, clause_mapping).
