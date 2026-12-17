# Data

No patient data is shipped here, and none should ever be committed (`.gitignore` blocks `data/*`).

## MIMIC-IV chest X-ray cohort
MIMIC-IV / MIMIC-CXR-JPG require credentialed PhysioNet access and a signed data use agreement
(https://physionet.org). Redistribution, including of derived row-level tables, is not allowed.
Build your own `Train.csv` (admissions + CheXpert findings, columns listed in `schema.py`, preset `mimic_cxr`)
and keep it outside version control. Synthetic output trained on it is still derived from restricted data,
so check the DUA before sharing it.

## Diabetes 130-US hospitals
Public (UCI ML Repository, "Diabetes 130-US hospitals for years 1999-2008"). Download `diabetic_data.csv` and
`IDS_mapping.csv` (the latter is in the repo root), then:

    python prepare_diabetes130.py --raw data/diabetic_data.csv --out data/Diabetes130.csv

Options: `--first_encounter_only` (one row per patient), `--drop_expired`.
A 2,500-row random sample is in `examples/diabetes130_sample.csv` for quick tests.

## Your own table
Upload any CSV in the app and choose "Custom" under Dataset type, then set label, tags and roles in "Dataset setup".
