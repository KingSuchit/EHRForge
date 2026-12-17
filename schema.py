"""
schema.py - dataset schema registry for EHRForge / EHRGen / EHRGen-DP / the evaluators / the baselines.

WHY
---
EHRGen v2.x was written against one table (MIMIC-IV admissions + CheXpert findings), so its column roles were
module-level constants. This module names every ROLE once, so a second dataset only needs a new Schema entry:

    numeric block      numeric_cols           -> ContextCopula / DP histograms / Gaussian copula
    label              label_col              -> boosted (or DP-logistic) label model, TSTR target
    second outcome     los_col                -> regression utility + Kaplan-Meier / RMST / C-index
    categoricals       categorical_cols       -> joint categorical model (DP: public Cartesian histogram)
    "findings"         auto-detected          -> columns whose values are in {-1, 0, 1} with blank = absent
    derived columns    derived                -> deterministic functions of the findings, re-computed after
                                                  sampling (never modelled, so they cannot be inconsistent)

SELECTING A SCHEMA
------------------
    EHR_SCHEMA=mimic_cxr   (default; behaviour identical to the original code)
    EHR_SCHEMA=diabetes130
Set it in the shell BEFORE starting python / streamlit, e.g.   set EHR_SCHEMA=diabetes130   (Windows)
or `from schema import use; use("diabetes130")` as the very first import in a script.

DIABETES 130-US HOSPITALS -> EHRGen ROLES (see prepare_diabetes130.py for the exact transformation)
-------------------------------------------------------------------------------------------------
    findings   : 15 diabetes medications. Original states No / Steady / Down / Up map to
                 blank / 0 / -1 / 1, i.e. blank = "not prescribed", so "mention rate" = prescription rate.
    label      : readmitted_30d = 1 if readmitted == "<30"
    los_col    : time_in_hospital (integer days, 1-14)
    derived    : diabetesMed = "Yes" iff any medication is prescribed (holds exactly in the source data)
    subject_id : patient_nbr (several encounters per patient -> use max_rows_per_subject for DP)
"""
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =====================================================================================
# Schema container
# =====================================================================================
@dataclass
class Schema:
    name: str
    default_data: str
    id_cols: List[str]
    numeric_cols: List[str]
    label_col: str
    categorical_cols: List[str]
    sensitive_cols: List[str]
    los_col: str
    ctx_col: str                                   # default public context for EHRGen-DP
    int_clip: Dict[str, Tuple[Optional[float], Optional[float]]]   # integer columns -> (lo, hi) hard clip
    leq_pairs: List[Tuple[str, str]]               # (a, b): a <= b enforced after sampling
    intlike: set
    spacing: Dict[str, str]                        # DP bin spacing ("log" | linear default)
    fixed_bounds: Dict[str, Tuple[float, float]]   # public (non-sensitive) ranges used by EHRGen-DP
    public_range: Dict[str, Tuple[float, float]]   # wide ranges within which EHRGen-DP estimates bounds
    plot_numeric: List[str]
    collapse: str = "positive"                     # how findings collapse to 0/1 in the legacy metrics
    finding_cols: Optional[List[str]] = None       # explicit list (None -> auto-detected from the data)
    derived: Dict[str, Callable] = field(default_factory=dict)   # name -> f(df, finding_cols) -> Series
    rule_factory: Optional[Callable] = None        # f(finding_cols, ClinicalRule) -> List[ClinicalRule]
    los_unit: str = "days"
    fix: Optional[Callable] = None                 # public hard-constraint repair, applied in apply_constraints
    subject_col: Optional[str] = "subject_id"      # patient identifier (patient-disjoint split, subject-level DP cap)

    @property
    def task_cols(self) -> List[str]:
        return [self.label_col]

    @property
    def derived_cols(self) -> List[str]:
        return list(self.derived)


# =====================================================================================
# Collapsing findings to 0/1 for the legacy (collapsed) metrics
# =====================================================================================
def collapse_series(s: pd.Series, mode: str) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    if mode == "mentioned":                 # any recorded state (0 / -1 / 1) counts as present
        return x.notna().astype(int)
    x = x.fillna(0)                         # "positive": only a recorded 1 counts
    return x.where(x.isin([0, 1]), 0).astype(int)


# =====================================================================================
# MIMIC-IV + CheXpert (original behaviour, unchanged)
# =====================================================================================
def _mimic_rules(disease_cols, ClinicalRule):
    rules = [
        ClinicalRule("Age out of plausible range [0,120]", lambda df: ~df["anchor_age"].between(0, 120)),
        ClinicalRule("Admission year out of plausible range [1900,2300]", lambda df: ~df["anchor_year"].between(1900, 2300)),
        ClinicalRule("Abnormal lab flags exceed lab count", lambda df: df["abnormal_lab_flags"] > df["lab_count"]),
        ClinicalRule("Length of stay non-positive",
                     lambda df: df["stay_los"] <= 0 if "stay_los" in df.columns else pd.Series(False, index=df.index)),
    ]
    if disease_cols:
        burden_cols = [c for c in disease_cols if c != "No Finding"]

        def _bad_finding_code(df, cols=disease_cols):
            x = df[cols].astype("float64")
            return (x.notna() & ~x.isin([-1, 0, 1])).any(axis=1)

        def _label_disease_inconsistency(df, cols=burden_cols):
            burden = (df[cols].astype("float64") == 1).sum(axis=1)
            return (df["has_chronic_issue"] == 0) & (burden >= 2)

        rules.append(ClinicalRule("Finding value outside {-1,0,1}", _bad_finding_code))
        rules.append(ClinicalRule("Chronic-issue label contradicts multi-disease burden", _label_disease_inconsistency))
    return rules


MIMIC_CXR = Schema(
    name="mimic_cxr", default_data="Train.csv",
    id_cols=["subject_id", "hadm_id", "stay_id", "study_id"],
    numeric_cols=["stay_los", "anchor_age", "anchor_year", "icd_code_count", "lab_count", "abnormal_lab_flags"],
    label_col="has_chronic_issue",
    categorical_cols=["race", "admission_type", "admission_location", "insurance", "marital_status", "gender"],
    sensitive_cols=["race", "gender", "insurance"],
    los_col="stay_los", ctx_col="admission_type",
    int_clip={"anchor_age": (0, 120), "anchor_year": (1900, 2300), "icd_code_count": (0, None),
              "lab_count": (0, None), "abnormal_lab_flags": (0, None)},
    leq_pairs=[("abnormal_lab_flags", "lab_count")],
    intlike={"anchor_age", "anchor_year", "icd_code_count", "lab_count", "abnormal_lab_flags"},
    spacing={"stay_los": "log", "icd_code_count": "log", "lab_count": "log"},
    fixed_bounds={"anchor_age": (0, 120), "abnormal_lab_flags": (0, 1)},
    public_range={"anchor_year": (1900, 2300), "icd_code_count": (0, 2000), "lab_count": (0, 20000), "stay_los": (0, 50000)},
    plot_numeric=["anchor_age", "anchor_year", "icd_code_count", "lab_count"],
    collapse="positive", finding_cols=None, derived={}, rule_factory=_mimic_rules, los_unit="days",
)


# =====================================================================================
# Diabetes 130-US hospitals (Strack et al. 2014; UCI)
# =====================================================================================
# Medications with >= 20 non-"No" rows in the source table (the other 8 are constant or near-constant:
# examide, citoglipton, acetohexamide, troglitazone, glimepiride-pioglitazone, metformin-rosiglitazone,
# metformin-pioglitazone, glipizide-metformin). Fixed list so every model and the evaluator see the same columns.
DIABETES_MEDS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "glipizide", "glyburide",
                 "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "tolazamide", "insulin",
                 "glyburide-metformin"]

DIABETES_NUMERIC = ["time_in_hospital", "age_mid", "num_lab_procedures", "num_procedures", "num_medications",
                    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
DIABETES_CATEGORICAL = ["race", "gender", "admission_type", "admission_location", "insurance",
                        "discharge_disposition", "medical_specialty", "primary_dx", "a1c_result", "glucose_result"]


def _diabetes_med_derived(df: pd.DataFrame, finding_cols: List[str]) -> pd.Series:
    cols = [c for c in finding_cols if c in df.columns]
    any_med = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce").notna() for c in cols}).any(axis=1)
    return pd.Series(np.where(any_med, "Yes", "No"), index=df.index)


def _diabetes_rules(finding_cols, ClinicalRule):
    nn = DIABETES_NUMERIC
    rules = [
        ClinicalRule("Hospital stay outside [1,14] days", lambda df: ~df["time_in_hospital"].between(1, 14)),
        ClinicalRule("Age outside [0,100]", lambda df: ~df["age_mid"].between(0, 100)),
        ClinicalRule("Negative count", lambda df: (df[[c for c in nn if c in df.columns]] < 0).any(axis=1)),
        ClinicalRule("No diagnoses recorded (number_diagnoses < 1)", lambda df: df["number_diagnoses"] < 1),
        # Exact in the source table: no patient who died in hospital was readmitted.
        ClinicalRule("Readmitted after in-hospital death",
                     lambda df: (df["discharge_disposition"] == "Expired") & (df["readmitted_30d"] == 1)),
    ]
    if finding_cols:
        def _bad_state(df, cols=finding_cols):
            x = df[[c for c in cols if c in df.columns]].astype("float64")
            return (x.notna() & ~x.isin([-1, 0, 1])).any(axis=1)

        def _med_flag(df, cols=finding_cols):
            if "diabetesMed" not in df.columns:
                return pd.Series(False, index=df.index)
            return df["diabetesMed"].astype(str).ne(_diabetes_med_derived(df, cols))

        rules.append(ClinicalRule("Medication state outside {-1,0,1}", _bad_state))
        rules.append(ClinicalRule("diabetesMed contradicts the medication columns", _med_flag))
    return rules


def _diabetes_fix(df: pd.DataFrame) -> pd.DataFrame:
    """Public clinical constraint (post-processing, costs no privacy budget): a patient who died in hospital
    cannot be readmitted. Holds exactly in the source table (1,652 of 1,652 expired encounters)."""
    if "discharge_disposition" in df.columns and "readmitted_30d" in df.columns:
        df = df.copy()
        df.loc[df["discharge_disposition"] == "Expired", "readmitted_30d"] = 0
    return df


DIABETES130 = Schema(
    name="diabetes130", default_data="Diabetes130.csv",
    id_cols=["subject_id", "hadm_id", "stay_id", "study_id"],
    numeric_cols=DIABETES_NUMERIC, label_col="readmitted_30d",
    categorical_cols=DIABETES_CATEGORICAL, sensitive_cols=["race", "gender", "insurance"],
    los_col="time_in_hospital", ctx_col="admission_type",
    int_clip={"time_in_hospital": (1, 14), "age_mid": (0, 100), "num_lab_procedures": (0, None),
              "num_procedures": (0, None), "num_medications": (0, None), "number_outpatient": (0, None),
              "number_emergency": (0, None), "number_inpatient": (0, None), "number_diagnoses": (1, None)},
    leq_pairs=[],
    intlike=set(DIABETES_NUMERIC),
    spacing={"num_lab_procedures": "log", "num_medications": "log", "number_outpatient": "log",
             "number_emergency": "log", "number_inpatient": "log"},
    fixed_bounds={"time_in_hospital": (1, 14), "age_mid": (0, 100)},
    public_range={"num_lab_procedures": (0, 200), "num_procedures": (0, 20), "num_medications": (0, 100),
                  "number_outpatient": (0, 100), "number_emergency": (0, 100), "number_inpatient": (0, 100),
                  "number_diagnoses": (0, 30)},
    plot_numeric=["age_mid", "num_lab_procedures", "num_medications", "number_diagnoses"],
    collapse="mentioned", finding_cols=DIABETES_MEDS,
    derived={"diabetesMed": _diabetes_med_derived}, rule_factory=_diabetes_rules, los_unit="days", fix=_diabetes_fix,
)

REGISTRY: Dict[str, Schema] = {"mimic_cxr": MIMIC_CXR, "diabetes130": DIABETES130}


# =====================================================================================
# Active schema
# =====================================================================================
def detect_schema(columns) -> Optional[str]:
    """Name of the registered schema whose label and numeric columns all appear in `columns` (None if none does)."""
    header = set(columns)
    for name, sc in REGISTRY.items():
        if sc.label_col in header and set(sc.numeric_cols) <= header:
            return name
    return None


def _sniff_from_argv() -> Optional[str]:
    """If EHR_SCHEMA is not set, look at the CSV files named on the command line (--data / --train ...) and pick the
    schema whose label and numeric columns all appear in a file's header. Returns None when nothing matches."""
    import sys
    for tok in sys.argv[1:]:
        if tok.lower().endswith(".csv") and os.path.isfile(tok):
            try:
                header = set(pd.read_csv(tok, nrows=0).columns)
            except Exception:
                continue
            name = detect_schema(header)
            if name:
                return name
    return None


def _load(name: Optional[str] = None) -> Schema:
    explicit = name or os.environ.get("EHR_SCHEMA")
    name = (explicit or _sniff_from_argv() or "mimic_cxr").strip().lower()
    if name not in REGISTRY:
        raise ValueError(f"unknown EHR_SCHEMA '{name}'; choose from {sorted(REGISTRY)}")
    if not explicit and name != "mimic_cxr":
        print(f"[schema] EHR_SCHEMA not set; detected '{name}' from the data file's columns "
              f"(set EHR_SCHEMA={name} to make this explicit)")
    return REGISTRY[name]


S: Schema = _load()


def use(name: str) -> Schema:
    """Select a schema programmatically. Call BEFORE importing EHRGen / EHRGen_DP / Evaluate_EHR / utils."""
    global S
    os.environ["EHR_SCHEMA"] = name
    S = _load(name)
    return S


def add_derived(df: pd.DataFrame, finding_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Append the schema's derived columns (a no-op for schemas without any). Call once, after all sampling and
    repair steps, so the derived value always agrees with the final finding columns."""
    if not S.derived:
        return df
    fc = finding_cols if finding_cols is not None else (S.finding_cols or [])
    out = df.copy()
    for name, fn in S.derived.items():
        out[name] = fn(out, fc)
    return out


def ordered_columns(real_cols: List[str], df: pd.DataFrame) -> List[str]:
    """Column order of a synthetic table = column order of the real table (extra columns appended)."""
    return [c for c in real_cols if c in df.columns] + [c for c in df.columns if c not in real_cols]


# =====================================================================================
# Custom schemas: let the user declare the column roles of ANY table (used by the app's "Dataset setup" panel)
# =====================================================================================
FINDING_STATES = {"blank (not recorded / absent)": None, "0  (recorded, negative)": 0,
                  "-1 (uncertain)": -1, "1  (positive)": 1}


@dataclass
class RoleSpec:
    """Plain-data description of a table's column roles. JSON-serialisable (see to_json / from_json), so a setup can
    be saved next to the results and re-used for the command-line tools."""
    name: str = "custom"
    label_col: str = ""
    label_positive: Optional[str] = None           # for a non-0/1 label: the value that counts as the positive class
    los_col: Optional[str] = None                  # regression / time-to-event target (e.g. length of stay), optional
    finding_cols: List[str] = field(default_factory=list)       # "disease tags": multi-state finding columns
    finding_map: Dict[str, Optional[int]] = field(default_factory=dict)   # raw value (as text) -> {None,0,-1,1}
    numeric_cols: List[str] = field(default_factory=list)
    categorical_cols: List[str] = field(default_factory=list)
    sensitive_cols: List[str] = field(default_factory=list)     # groups used by the fairness diagnostics
    id_cols: List[str] = field(default_factory=list)            # excluded from generation
    subject_col: Optional[str] = None              # patient identifier: patient-disjoint split + subject-level DP cap
    ctx_col: Optional[str] = None                  # public context for EHRGen-DP
    extra_targets: List[str] = field(default_factory=list)      # additional downstream outputs to keep (documented only)

    def to_json(self) -> str:
        import json
        return json.dumps(self.__dict__, indent=2, default=str)

    @staticmethod
    def from_json(text: str) -> "RoleSpec":
        import json
        d = json.loads(text)
        return RoleSpec(**{k: v for k, v in d.items() if k in RoleSpec.__dataclass_fields__})


def _norm_token(v) -> str:
    return str(v).strip().lower()


def suggest_roles(df: pd.DataFrame) -> RoleSpec:
    """Best-guess roles for an arbitrary table: a heuristic starting point the user can override in the interface."""
    spec = RoleSpec()
    cols = list(df.columns)
    spec.id_cols = [c for c in cols if str(c).lower().endswith(("_id", "_key", "_nbr")) or str(c).lower() in {"id", "uuid"}]
    for c in spec.id_cols:
        if any(t in str(c).lower() for t in ("patient", "subject", "pid")):
            spec.subject_col = c
            break
    rest = [c for c in cols if c not in spec.id_cols]
    for c in rest:                                              # finding-like: values within {-1,0,1}, some blanks
        x = pd.to_numeric(df[c], errors="coerce")
        vals = set(x.dropna().unique())
        if vals and vals <= {-1, 0, 1} and (x.isna().mean() > 0 or -1 in vals):
            spec.finding_cols.append(c)
    rest = [c for c in rest if c not in spec.finding_cols]
    lab = [c for c in rest if any(t in str(c).lower() for t in ("label", "target", "outcome", "readmit", "mortality", "died"))]
    for c in (lab or rest):
        if df[c].dropna().nunique() == 2:
            spec.label_col = c
            break
    los = [c for c in rest if pd.api.types.is_numeric_dtype(df[c]) and any(t in str(c).lower() for t in ("los", "length", "time_in", "duration"))]
    spec.los_col = los[0] if los else None
    for c in rest:
        if c == spec.label_col:
            continue
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 6:
            spec.numeric_cols.append(c)
        else:
            spec.categorical_cols.append(c)
    if spec.los_col and spec.los_col in spec.categorical_cols:
        spec.categorical_cols.remove(spec.los_col)
    if spec.los_col and spec.los_col not in spec.numeric_cols:
        spec.numeric_cols.append(spec.los_col)
    spec.sensitive_cols = [c for c in spec.categorical_cols if any(t in str(c).lower() for t in ("race", "gender", "sex", "insurance", "ethnic"))]
    spec.ctx_col = next((c for c in spec.categorical_cols if "admission" in str(c).lower()), None) or \
        (spec.categorical_cols[0] if spec.categorical_cols else None)
    return spec


def validate_roles(df: pd.DataFrame, spec: RoleSpec) -> Tuple[List[str], List[str]]:
    """(errors, warnings) for a role assignment. Errors block 'Apply'; warnings are shown but allowed."""
    err, warn = [], []
    cols = set(df.columns)
    if not spec.label_col or spec.label_col not in cols:
        return ["Choose the label (binary outcome) column."], warn
    roles = {"label": [spec.label_col], "numeric": spec.numeric_cols, "categorical": spec.categorical_cols,
             "findings": spec.finding_cols, "excluded/id": spec.id_cols}
    seen: Dict[str, str] = {}
    for r, cs in roles.items():
        for c in cs:
            if c not in cols:
                err.append(f"Column '{c}' ({r}) is not in the table.")
            elif c in seen:
                err.append(f"Column '{c}' is assigned to both '{seen[c]}' and '{r}'.")
            seen[c] = r
    unassigned = [c for c in df.columns if c not in seen]
    if unassigned:
        warn.append(f"{len(unassigned)} column(s) have no role and will be excluded: {', '.join(map(str, unassigned[:8]))}"
                    + (" ..." if len(unassigned) > 8 else ""))
    lab = df[spec.label_col].dropna()
    if lab.nunique() != 2 and not spec.label_positive:
        err.append(f"Label '{spec.label_col}' has {lab.nunique()} distinct values; pick the positive class to make it binary.")
    if df[spec.label_col].isna().any():
        warn.append("The label has missing values; those rows are dropped.")
    for c in spec.numeric_cols:
        if c in cols and not pd.api.types.is_numeric_dtype(df[c]):
            err.append(f"Numeric column '{c}' is not numeric.")
    for c in spec.finding_cols:
        if c in cols and not pd.api.types.is_numeric_dtype(df[c]):
            raw = {_norm_token(v) for v in df[c].dropna().unique()}
            miss = [v for v in raw if v not in {_norm_token(k) for k in spec.finding_map}]
            if miss:
                err.append(f"Finding '{c}' has values without a state mapping: {sorted(miss)[:6]}")
    if spec.los_col and spec.los_col not in spec.numeric_cols:
        err.append("The regression target must also be a numeric column.")
    if spec.los_col and spec.los_col in cols and (pd.to_numeric(df[spec.los_col], errors="coerce") <= 0).any():
        warn.append(f"'{spec.los_col}' has non-positive values; time-to-event metrics need positive durations.")
    if spec.subject_col and spec.subject_col in cols:
        rep = 1 - df[spec.subject_col].nunique() / max(len(df), 1)
        if rep > 0.01:
            warn.append(f"{rep:.0%} of rows repeat a patient: the hold-out split will be patient-disjoint.")
    elif len(df) and any(str(c).lower().startswith(("patient", "subject")) for c in df.columns):
        warn.append("A patient-like column exists but no patient identifier is selected: the split is row-level and may share patients.")
    pos = (lab.astype(str) == str(spec.label_positive)) if spec.label_positive is not None else (pd.to_numeric(lab, errors="coerce") == 1)
    if len(lab) and (pos.mean() < 0.02 or pos.mean() > 0.98):
        warn.append(f"The label is very imbalanced (positive rate {pos.mean():.1%}).")
    prod = 1
    for c in spec.categorical_cols:
        if c in cols:
            prod *= max(int(df[c].nunique(dropna=True)), 1)
    if prod > 5_000_000:
        warn.append(f"EHRGen-DP: the categorical columns span {prod:,} combinations (limit 5,000,000). Move some to excluded "
                    "or pool rare levels before using the differentially private model; EHRGen and the baselines are not affected.")
    if len(spec.finding_cols) == 0:
        warn.append("No disease/finding tags selected: EHRGen will model numeric, categorical and label columns only.")
    return err, warn


def prepare_frame(df: pd.DataFrame, spec: RoleSpec) -> pd.DataFrame:
    """Apply the role assignment to the raw table: binarise the label, map finding values to {blank,0,-1,1},
    keep only assigned columns. Returns the model table."""
    out = df.copy()
    lab = out[spec.label_col]
    if spec.label_positive is not None:
        out[spec.label_col] = np.where(lab.isna(), np.nan, (lab.astype(str) == str(spec.label_positive)).astype(float))
    else:
        out[spec.label_col] = pd.to_numeric(lab, errors="coerce")
    out = out[out[spec.label_col].notna()].copy()
    out[spec.label_col] = out[spec.label_col].astype(int)
    fm = {_norm_token(k): v for k, v in spec.finding_map.items()}
    for c in spec.finding_cols:
        if pd.api.types.is_numeric_dtype(out[c]):
            continue
        out[c] = out[c].map(lambda v: np.nan if pd.isna(v) else (np.nan if fm.get(_norm_token(v)) is None else float(fm[_norm_token(v)])))
    keep = [c for c in out.columns if c in set(spec.numeric_cols + spec.categorical_cols + spec.finding_cols
                                               + spec.id_cols + [spec.label_col])]
    return out[keep].reset_index(drop=True)


def _custom_rules(finding_cols, ClinicalRule, numeric_ranges, label_col):
    rules = []
    for c, (lo, hi) in numeric_ranges.items():
        rules.append(ClinicalRule(f"{c} outside observed range [{lo:g},{hi:g}]",
                                  (lambda df, c=c, lo=lo, hi=hi: ~df[c].between(lo, hi) if c in df.columns
                                   else pd.Series(False, index=df.index))))
    if finding_cols:
        def _bad_state(df, cols=finding_cols):
            x = df[[c for c in cols if c in df.columns]].astype("float64")
            return (x.notna() & ~x.isin([-1, 0, 1])).any(axis=1)
        rules.append(ClinicalRule("Finding state outside {-1,0,1}", _bad_state))
    return rules


def build_schema(df: pd.DataFrame, spec: RoleSpec) -> Schema:
    """Create (and register as spec.name) a Schema from a role assignment. `df` must be the prepared frame
    (prepare_frame). Ranges used by EHRGen-DP are TAKEN FROM THE DATA unless the column is a 0/1 flag; they are
    therefore not protected - supply public ranges in schema.py for a formal guarantee."""
    num = [c for c in spec.numeric_cols if c in df.columns]
    intlike, int_clip, spacing, fixed, public, ranges = set(), {}, {}, {}, {}, {}
    for c in num:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if x.empty:
            continue
        lo, hi = float(x.min()), float(x.max())
        ranges[c] = (lo, hi)
        if (x % 1 == 0).all():
            intlike.add(c)
            int_clip[c] = (lo, hi)
        pad = 0.1 * (hi - lo) if hi > lo else 1.0
        if hi - lo <= 1 and set(x.unique()) <= {0, 1}:
            fixed[c] = (0, 1)
        else:
            public[c] = ((lo - pad) if lo < 0 else max(0.0, lo - pad), hi + pad)
        if lo >= 0 and hi > 50 * (float(x.median()) + 1):
            spacing[c] = "log"
    plot_num = sorted(num, key=lambda c: -pd.to_numeric(df[c], errors="coerce").std())[:4]
    fcols = [c for c in spec.finding_cols if c in df.columns]
    cats = [c for c in spec.categorical_cols if c in df.columns]
    ctx = spec.ctx_col if spec.ctx_col in cats else (cats[0] if cats else "")
    los = spec.los_col if spec.los_col in num else (num[0] if num else "")
    sc = Schema(
        name=spec.name, default_data="", id_cols=list(dict.fromkeys(spec.id_cols)), numeric_cols=num,
        label_col=spec.label_col, categorical_cols=cats, sensitive_cols=[c for c in spec.sensitive_cols if c in cats],
        los_col=los, ctx_col=ctx, int_clip=int_clip, leq_pairs=[], intlike=intlike, spacing=spacing,
        fixed_bounds=fixed, public_range=public, plot_numeric=plot_num, collapse="mentioned" if fcols else "positive",
        finding_cols=fcols or None, derived={},
        rule_factory=lambda f, CR, r=ranges, l=spec.label_col: _custom_rules(f, CR, r, l), los_unit="units",
        subject_col=spec.subject_col)
    REGISTRY[spec.name] = sc
    return sc
