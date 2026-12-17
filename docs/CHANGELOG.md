# EHRForge changelog (schema layer, Dataset setup, Dataset type selector)

Drop these files into your app folder (next to the existing ones). `schema.py` and `prepare_diabetes130.py` are new.

| File | Change |
|---|---|
| schema.py (new) | Dataset schema registry (mimic_cxr default, diabetes130). `detect_schema(columns)` picks one from a CSV header. |
| prepare_diabetes130.py (new) | diabetic_data.csv + IDS_mapping.csv -> Diabetes130.csv (`--first_encounter_only`, `--drop_expired`). |
| app.py | Detects the schema from the uploaded CSV and reloads EHRGen / utils / baselines when it changes; hold-out stratifies on the schema label; baselines use schema column roles; schema clinical rules are passed to the evaluator for non-MIMIC data; shows the detected schema on the Data step. |
| EHRGen.py, EHRGen_DP.py | Schema-driven columns, constraints, rules, derived column `diabetesMed` (EHRGen_DP keeps the app's `timing` / `progress_callback`). |
| utils.py | Schema-aware label / LOS / sensitive columns; hold-out patch kept; fixed Exact Duplicate Rate (blank findings broke the row join and returned None); `np.trapz` NumPy-2 fix. |
| baselines.py | `make_prep` (schema roles; fully blank column -> NA category), ID columns dropped, new `--holdout` flag (same 70/30 split Evaluate_EHR uses). |
| Evaluate_baselines.py | Detects the schema from `--real` before importing the evaluator; docs the held-out protocol. |
| Evaluate_EHR.py | Schema-driven (same file as the run_rigour set). |
| requirements.txt | Unchanged. |

Held-out CLI run: `python baselines.py --train Diabetes130.csv --models core --holdout` then
`python Evaluate_baselines.py --real Diabetes130.csv`.

## Dataset setup panel (new)
Step 1 now has an expander "Dataset setup" for any uploaded table: choose the label (+ positive class), regression/time-to-event output, extra downstream outputs, disease tags (with text→state mapping), numeric/categorical/sensitive columns, patient identifier, DP context column, excluded columns. Includes validation warnings and JSON save/load; setup is stored under "Dataset Roles" in the metrics JSON.
- Hold-out split is patient-disjoint when a patient ID is set and patients repeat.
- EHRGen-DP: "Max rows per patient" field (per-patient guarantee).
- Zero disease-tag columns are supported.
- Tested: script-level runs plus one developer UI run on a renamed Diabetes 130 copy; JSON save/load, DP patient cap and baselines not UI-tested.

## Dataset type selector (new)
Sidebar "Dataset type": Auto-detect (default), MIMIC-IV chest X-ray, Diabetes 130, or Custom. A preset forces that schema and shows an error if the CSV lacks its label/numeric columns; Custom opens the Dataset setup panel. Presets ignore any saved custom setup.
