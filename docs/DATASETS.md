# Dataset schemas

| Preset | Label | Notes |
|---|---|---|
| `mimic_cxr` (default) | chest X-ray / admission outcome columns per `schema.py` | four-state findings {blank, 0, -1, 1}; the original EHRForge cohort |
| `diabetes130` | 30-day readmission | no findings columns; derived `diabetesMed`; clinical rules in `schema.py` |
| `custom` | chosen in the app | `suggest_roles` -> `validate_roles` -> `prepare_frame` -> `build_schema` -> `use` |

Selection order: `EHR_SCHEMA` env var, else the app's Dataset type selector, else header auto-detection.
The schema is bound when `EHRGen` / `utils` are imported, so run one dataset per Python process.

To add a preset: copy a `Schema(...)` entry in `schema.py`, register it in `REGISTRY`, and give `detect_schema` a header test.
