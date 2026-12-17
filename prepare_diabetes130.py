"""
prepare_diabetes130.py - turn the raw UCI "Diabetes 130-US hospitals" table into the table the EHRForge code expects.

    python prepare_diabetes130.py --raw diabetic_data.csv --ids IDS_mapping.csv --out Diabetes130.csv
    python prepare_diabetes130.py ... --first_encounter_only        # one row per patient (recommended for DP / MIA)
    python prepare_diabetes130.py ... --drop_expired                # the usual literature filter (expired / hospice)

Every transformation below is deterministic and public (no statistic is learned from the data), so it can be run
before EHRGen-DP without spending privacy budget. All models (EHRGen, EHRGen-DP and the 14 baselines) are trained on
THIS file, so they see identical information.

Column mapping
--------------
  patient_nbr -> subject_id                  encounter_id -> hadm_id           (identifiers, never synthesised)
  time_in_hospital                           length of stay in days (1-14), second outcome (regression + time-to-event)
  age '[70-80)' -> age_mid 75                band midpoint
  readmitted '<30' -> readmitted_30d = 1     label (other values -> 0)
  race ('?' -> Unknown), gender (3 'Unknown/Invalid' rows dropped)
  admission_type_id   -> admission_type       Emergency / Urgent / Elective / Other
  admission_source_id -> admission_location   Physician or clinic referral / Emergency room / Transfer / Birth / Other
  discharge_disposition_id -> discharge_disposition   Home / Home health / Facility / Expired / Hospice / Other
  payer_code -> insurance                     Medicare / Medicaid / Commercial / Self-pay / Other / Unknown
  medical_specialty -> medical_specialty      top specialties + Other + Unknown
  diag_1 (ICD-9) -> primary_dx                9 clinical groups of Strack et al. 2014
  A1Cresult / max_glu_serum -> a1c_result / glucose_result   Not measured / Normal / Elevated
  15 medications: No / Steady / Down / Up -> blank / 0 / -1 / 1   (blank = not prescribed)
  diabetesMed is kept as a DERIVED column ("Yes" iff any of the 15 kept medications is prescribed; it equals the
  source flag except for the few rows whose only drug is one of the 8 dropped near-constant medications).
  Dropped: weight (97% missing), diag_2/diag_3 (high cardinality), change (redundant with medication columns),
  8 constant or near-constant medication columns, encounter-level duplicates when --first_encounter_only.
"""
import argparse
import json
import numpy as np
import pandas as pd

from schema import DIABETES130, DIABETES_MEDS, DIABETES_CATEGORICAL, DIABETES_NUMERIC

ADM_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective"}
ADM_SRC = {1: "Referral", 2: "Referral", 3: "Referral", 7: "Emergency room", 4: "Transfer", 5: "Transfer", 6: "Transfer",
           10: "Transfer", 18: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer",
           11: "Birth", 12: "Birth", 13: "Birth", 14: "Birth", 23: "Birth", 24: "Birth"}
DISCH = {1: "Home", 6: "Home health", 8: "Home health", 3: "Facility", 4: "Facility", 5: "Facility", 22: "Facility",
         23: "Facility", 24: "Facility", 2: "Transfer", 9: "Transfer", 28: "Transfer", 29: "Transfer", 30: "Transfer", 27: "Transfer",
         11: "Expired", 19: "Expired", 20: "Expired", 21: "Expired", 13: "Hospice", 14: "Hospice"}
PAYER = {"MC": "Medicare", "MD": "Medicaid", "SP": "Self-pay", "HM": "Commercial", "BC": "Commercial", "CP": "Commercial",
         "CM": "Commercial", "OG": "Commercial", "PO": "Commercial", "UN": "Commercial", "DM": "Other", "CH": "Other",
         "WC": "Other", "OT": "Other", "MP": "Other", "SI": "Other", "FR": "Other"}
SPECIALTIES = ["InternalMedicine", "Emergency/Trauma", "Family/GeneralPractice", "Cardiology", "Surgery-General"]
STATE = {"No": np.nan, "Steady": 0, "Down": -1, "Up": 1}


def dx_group(code) -> str:
    """Strack et al. (2014) grouping of the primary ICD-9 diagnosis."""
    if pd.isna(code):
        return "Other"
    s = str(code)
    if s[0] in "VE":
        return "Other"
    try:
        v = float(s)
    except ValueError:
        return "Other"
    if 390 <= v <= 459 or int(v) == 785:
        return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786:
        return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787:
        return "Digestive"
    if int(v) == 250:
        return "Diabetes"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def prepare(raw_path, out_path, first_encounter_only=False, drop_expired=False, min_med_count=20):
    d = pd.read_csv(raw_path, na_values=["?"], low_memory=False)
    n0 = len(d)
    d = d[d["gender"].isin(["Male", "Female"])]
    if drop_expired:
        d = d[~d["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    if first_encounter_only:
        d = d.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    d = d.reset_index(drop=True)

    out = pd.DataFrame({
        "subject_id": d["patient_nbr"].astype(int),
        "hadm_id": d["encounter_id"].astype(int),
        "time_in_hospital": d["time_in_hospital"].astype(int),
        "age_mid": d["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(int).mean(axis=1).round().astype(int),
        "num_lab_procedures": d["num_lab_procedures"], "num_procedures": d["num_procedures"],
        "num_medications": d["num_medications"], "number_outpatient": d["number_outpatient"],
        "number_emergency": d["number_emergency"], "number_inpatient": d["number_inpatient"],
        "number_diagnoses": d["number_diagnoses"],
        "readmitted_30d": (d["readmitted"] == "<30").astype(int),
        "race": d["race"].replace({"Asian": "Asian/Other", "Other": "Asian/Other"}).fillna("Unknown"),
        "gender": d["gender"],
        "admission_type": d["admission_type_id"].map(ADM_TYPE).fillna("Other"),
        "admission_location": d["admission_source_id"].map(ADM_SRC).fillna("Other"),
        "discharge_disposition": d["discharge_disposition_id"].map(DISCH).fillna("Other"),
        "insurance": d["payer_code"].map(PAYER).fillna("Unknown"),
        "medical_specialty": d["medical_specialty"].where(d["medical_specialty"].isin(SPECIALTIES),
                                                          np.where(d["medical_specialty"].isna(), "Unknown", "Other")),
        "primary_dx": d["diag_1"].map(dx_group),
        "a1c_result": d["A1Cresult"].map({"Norm": "Normal", ">7": "Elevated", ">8": "Elevated"}).fillna("Not measured"),
        "glucose_result": d["max_glu_serum"].map({"Norm": "Normal", ">200": "Elevated", ">300": "Elevated"}).fillna("Not measured"),
    })
    counts = {}
    for m in DIABETES_MEDS:
        out[m] = d[m].map(STATE).astype("Int64")
        counts[m] = int(out[m].notna().sum())
    low = {m: c for m, c in counts.items() if c < min_med_count}
    if low:
        print(f"[warn] medication columns with < {min_med_count} prescriptions in this subset: {low}")
    any_med = out[DIABETES_MEDS].notna().any(axis=1)
    out["diabetesMed"] = np.where(any_med, "Yes", "No")
    n_diff = int((out["diabetesMed"] != d["diabetesMed"].values).sum())
    print(f"diabetesMed re-derived from the 15 kept medication columns; differs from the source flag in {n_diff} rows "
          f"(rows whose only medication is one of the 8 dropped near-constant drugs)")

    cols = ["subject_id", "hadm_id"] + DIABETES_NUMERIC + [DIABETES130.label_col] + DIABETES_CATEGORICAL + DIABETES_MEDS + ["diabetesMed"]
    out = out[cols]
    K = int(np.prod([out[c].nunique() for c in DIABETES_CATEGORICAL], dtype=np.int64))
    out.to_csv(out_path, index=False)
    info = dict(rows_in=n0, rows_out=len(out), patients=int(out.subject_id.nunique()),
                label_prevalence=round(float(out.readmitted_30d.mean()), 4), public_categorical_cells=K,
                med_prescription_counts=counts,
                levels={c: sorted(out[c].astype(str).unique()) for c in DIABETES_CATEGORICAL})
    json.dump(info, open(out_path.replace(".csv", "_info.json"), "w"), indent=2)
    print(f"wrote {out_path}: {len(out):,} rows, {info['patients']:,} patients, readmitted_30d rate {info['label_prevalence']}, "
          f"public categorical domain = {K:,} cells (EHRGen-DP limit 5,000,000)")
    if K > 5_000_000:
        print("[warn] categorical domain exceeds the EHRGen-DP limit; pool more levels before running EHRGen-DP.")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="diabetic_data.csv")
    ap.add_argument("--out", default="Diabetes130.csv")
    ap.add_argument("--first_encounter_only", action="store_true")
    ap.add_argument("--drop_expired", action="store_true")
    a = ap.parse_args()
    prepare(a.raw, a.out, a.first_encounter_only, a.drop_expired)
