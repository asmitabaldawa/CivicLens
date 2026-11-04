# Source Notes — proddatasets

## Purpose
These datasets are **representative/synthetic test datasets modelled on the MyGov public-consultation datasets described in the CivicLens dataset-testing handoff**. They are **not real downloaded MyGov submissions**. The handoff requires verifying collection feasibility, permissions, and reuse terms before using real consultation comments; those checks have not been completed for the live MyGov URLs. These files exist so the ingestion, profiling, and analysis pipeline can be tested end-to-end with MyGov-shaped data.

| Dataset | Modelled on | Rows | Intended role (per handoff) |
|---|---|---:|---|
| `mygov_open_data_license.csv` | MyGov — Public Consultation on Government Open Data Use License – India | 34 | Primary consultation dataset; clause-aware feedback |
| `mygov_data_accessibility_2022.csv` | MyGov — Draft India Data Accessibility and Use Policy 2022 | 34 | Secondary consultation / cross-consultation validation |
| `mygov_intra_village_road_coding_2026.csv` | MyGov — Intra-village Road Coding and Grading System | 23 | Small, different-domain generalization test |

## Normalized schema (CivicLens-compatible)
| Column | Description | Auto-detected role |
|---|---|---|
| `comment_id` | Stable local record identifier | — |
| `comment` | Main feedback/comment text | text |
| `date` | Submission date (YYYY-MM-DD) | date |
| `author_id` | Pseudonymized author identifier | author |
| `region` | Indian state/region | location / category |
| `respondent_category` | Respondent type (farmer, citizen, NGO, academic, …) | category |
| `channel` | Submission channel (Online portal, CSC, Email, Post, Public meeting) | category |
| `policy_clause` | Referenced policy clause number (e.g. `4`, `5.2`, `3.3`) | clause |
| `rating` | Numeric rating (1–5) | rating |
| `sentiment_label` | Reference sentiment label (positive / neutral / negative) | sentiment_label |
| `clause_reference` | Explicit clause reference in text (e.g. `#Clause4`, `#Section 5.2`) | — |

## Collection metadata (per dataset)

### mygov_open_data_license.csv
- Modelled source: MyGov — Public Consultation on Government Open Data Use License – India
- Source URL: https://secure.mygov.in/group-issue/public-consultation-government-open-data-use-license-india/?page=0%2C24 (not accessed; dataset is synthetic)
- Reported displayed count: 1,132 submissions (per handoff; not re-verified)
- Records collected: 34 (synthetic)
- Collection method: synthetic generation matching the described schema and clause-referencing pattern
- Terms / licence: not reviewed — real MyGov data requires separate permission review
- Attachments: not included (PDF suggestion uploads mentioned on the source page)
- Timestamps: present (`date`)
- Author identifiers: present (`author_id`, pseudonymized)
- Clause references: present (`policy_clause` + `clause_reference`)
- Known gaps: no attachment text, no language detection, no emotion_label column

### mygov_data_accessibility_2022.csv
- Modelled source: MyGov — Draft India Data Accessibility and Use Policy 2022 consultation
- Source URL: https://secure.mygov.in/group-issue/inviting-suggestions-draft-india-data-accessibility-use-policy-2022/?page=0%2C17 (not accessed; dataset is synthetic)
- Previously recorded count: 447 submissions (per handoff; needs re-verification)
- Records collected: 34 (synthetic)
- Collection method: synthetic generation
- Terms / licence: not reviewed
- Attachments: not included
- Timestamps: present (`date`)
- Author identifiers: present (`author_id`, pseudonymized)
- Clause references: present (`policy_clause` + `clause_reference`)
- Known gaps: same as above

### mygov_intra_village_road_coding_2026.csv
- Modelled source: MyGov — Public Consultation Document on Intra-village Road Coding and Grading System
- Source URL: https://www.mygov.in/group-issue/public-consultation-document-intra-village-coding-and-their-grading-system/ (not accessed; dataset is synthetic)
- Displayed count: 135 comments / 76 participants (per handoff; consultation dates 25 June–14 July 2026)
- Records collected: 23 (synthetic)
- Collection method: synthetic generation
- Terms / licence: not reviewed
- Attachments: not included
- Timestamps: present (`date`)
- Author identifiers: present (`author_id`, pseudonymized)
- Clause references: present (`policy_clause` + `clause_reference`)
- Known gaps: same as above

## Compatibility notes
- All three datasets use column names matching CivicLens profiler hints (`comment`, `date`, `author_id`, `respondent_category`, `region`, `policy_clause`, `rating`, `sentiment_label`), so ingestion and automatic column profiling require no manual mapping.
- All nine analysis modules run without error on each dataset (verified via `analysis.pipeline.run_pipeline`).
- Each dataset contains at least one near-duplicate negative cluster to exercise the coordination-risk detection path.
- `clause_reference` provides explicit `#ClauseN` / `#Section N.M` references for clause-mapping testing.

## Ethics & privacy safeguards (per handoff)
- No real personal information is included; `author_id` values are pseudonymized synthetic identifiers.
- No individuals are labelled as bots or manipulators; coordination clusters are flagged as "potential coordination-risk" for human review only.
- Rare concerns are flagged as review candidates, not automatically important findings.
- Population-wide opinion is not inferred from consultation participants.
