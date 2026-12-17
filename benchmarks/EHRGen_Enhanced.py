"""
EHRGen_Enhanced.py - EHRGen v2.1 plus the pieces needed for a defensible journal evaluation.

This file is a THIN layer over EHRGen.py (it imports the v2.1 model instead of copying it, so the two cannot
drift apart). Place it next to EHRGen.py, EHRGen_DP.py and utils.py.

WHAT IS ADDED (each item is switchable and meant to be reported as an ablation arm, not assumed to help)
-------------------------------------------------------------------------------------------------------
1. Held-out protocol.      `split_real()` reproduces the 70/30 stratified split used by Evaluate_EHR.py
                           (test_size=0.30, random_state=42, stratify=has_chronic_issue). The generator is fitted on
                           the 70% part ONLY, so the evaluator's 30% "test" part is genuinely unseen by it.
2. Numeric-tuple guard.    Optional (`guard_numeric_tuples=True`): rows whose full rounded numeric tuple equals a real
                           numeric tuple are redrawn (hash-based, cheap). v2.1 only guards FULL-row copies.
3. Group label calibration Optional (`group_calibrate=True`, EXPERIMENTAL): per-level logit shifts on the label
                           probability so that synthetic label rates match real rates within race / gender /
                           insurance levels (iterative proportional fitting on the generated feature distribution).
                           This targets subgroup label RATES only; it is not claimed to fix equalised-odds or AUC gaps.
4. Subgroup audit.         `subgroup_report()` writes real-vs-synthetic label rates per subgroup level.
5. Reproducible run log.   The fit report records split sizes, seeds, profile, arm switches and data hashes.

WHAT WAS REMOVED FROM THE PREVIOUS "ENHANCED" DRAFT AND WHY
-----------------------------------------------------------
* "Seed 47 as optimal baseline": choosing a seed by looking at evaluation metrics against the real data is selection
  on the test result. Report mean +/- CI over fixed seeds instead (see run_rigour.py / aggregate_results.py).
* `_enhanced_los_modeling`: it compared the synthetic table with itself (num_raw vs its own rounded copy), so the
  "tail correction" was noise, and shifting values after sampling made the label/finding models see inconsistent
  inputs. ContextCopula already gives exact per-context marginals.
* `_apply_fairness_adjustment`: it re-drew labels at random (unseeded np.random) to match the GLOBAL label rate,
  which destroys the label's dependence on features and does nothing for subgroup fairness.
* `_row_hash_enhanced`: scaling columns by a pass-dependent factor made later passes hash differently from the real-row
  hashes, so real copies stopped being detected after the first pass.
* The copy guard inside `sample()` (it re-entered `sample()` recursively and held the REAL table inside the model object,
  which would be pickled with it). The guard now runs once, in `generate_enhanced`, on hashes only.
* `epsilon` with a fallback to the independent-block mechanism: that is not epsilon-DP. If EHRGen_DP.py is missing the
  call now raises.
* Placeholder `_enhanced_finding_calibration` and the "enhanced" profile tuned on evaluation results.

PRIVACY NOTE
------------
Everything here except `epsilon is not None` (which dispatches to EHRGen_DP.generate_dp) is NON-private. The copy
guards are hygiene, not a guarantee; report privacy_audit() next to DCR / near-duplicate metrics.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (shared modules)
import argparse
import hashlib
import json
import os
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.model_selection import train_test_split

import EHRGen as E
from EHRGen import (BINARY_COLS, CATEGORICAL_COLS, DISEASE_VALUE_ORDER, ID_COLS, LABEL_COL, NUMERIC_COLS, PROFILES,
                    TASK_COLS, apply_constraints, check_discrete_integrity, ehrgen_clinical_rules,
                    infer_disease_cols, privacy_audit)
from utils import evaluate_clinical_validity
from schema import S, add_derived

warnings.filterwarnings("ignore")

REAL_DATA_PATH = S.default_data
SPLIT_SEED = 42            # must equal `random_state` in Evaluate_EHR.py
TEST_SIZE = 0.30           # must equal the test_size in Evaluate_EHR.py::evaluate_one
GROUP_COLS = tuple(S.sensitive_cols)


# =====================================================================================
# 1. Held-out split (identical call to Evaluate_EHR.py::evaluate_one)
# =====================================================================================
def split_real(df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SPLIT_SEED, label: str = LABEL_COL):
    """Stratified train/test split with the SAME arguments the evaluator uses, so that fitting on `train` makes the
    evaluator's real_test part unseen by the generator. Returns (train, test) keeping the original row index."""
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=df[label])


def _df_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()[:16]


# =====================================================================================
# 3. Group label calibration (experimental)
# =====================================================================================
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _label_prob(models, feats, cat_df, num_df) -> np.ndarray:
    """P(label=1 | cats, numerics) from the fitted v2.1 label model (same arithmetic as E.sample_label_models)."""
    m = models[LABEL_COL]
    n = len(cat_df)
    if "const" in m:
        return np.full(n, m["const"])
    Xg = E._gbm_matrix(feats, cat_df, num_df)
    Xo = feats.onehot(cat_df)
    raw = m["hgb"].predict_proba(Xg)[:, 1]
    return m["cal"].predict_proba(np.column_stack([E._logit(raw), Xo]))[:, 1]


def _fit_group_shifts(z: np.ndarray, cat_df: pd.DataFrame, real: pd.DataFrame, group_cols: Sequence[str],
                      sweeps: int = 3) -> Dict[str, Dict[str, float]]:
    """Per-level logit offsets so that mean(sigmoid(z + offsets)) matches the real label rate inside every level of
    every group column (coordinate-wise iterative proportional fitting)."""
    shifts: Dict[str, Dict[str, float]] = {c: {} for c in group_cols if c in cat_df.columns and c in real.columns}
    zz = z.copy()
    real_rate = {c: real.groupby(real[c].astype(str))[LABEL_COL].mean() for c in shifts}
    for _ in range(sweeps):
        for c in shifts:
            lv = cat_df[c].astype(str).values
            for level, rate in real_rate[c].items():
                idx = np.where(lv == level)[0]
                if len(idx) < 30 or not (0.0 < rate < 1.0):
                    continue
                f = lambda d: _sigmoid(zz[idx] + d).mean() - rate
                if f(-8.0) < 0 < f(8.0):
                    d = brentq(f, -8.0, 8.0, xtol=1e-5)
                    zz[idx] += d
                    shifts[c][level] = shifts[c].get(level, 0.0) + d
    return shifts


class EHRGenEnhancedModel(E.EHRGenModel):
    """EHRGenModel with an optional group-calibrated label draw. With group_calibrate=False it is exactly v2.1."""

    def __init__(self, *args, group_calibrate: bool = False, group_cols: Sequence[str] = GROUP_COLS, **kw):
        super().__init__(*args, **kw)
        self.group_calibrate, self.group_cols = group_calibrate, tuple(group_cols)
        self.group_shifts: Dict[str, Dict[str, float]] = {}

    def fit(self, df, disease_cols, rng):
        super().fit(df, disease_cols, rng)
        if self.group_calibrate and self.use_context:
            n_pilot = int(min(len(df), 40000))
            cat_df = self.cat.sample(n_pilot, rng)
            num_c = apply_constraints(self.copula.sample(cat_df, rng))
            z = _logit(_label_prob(self.labels, self.feats, cat_df, num_c))
            self.group_shifts = _fit_group_shifts(z, cat_df, df, self.group_cols)
            self.diagnostics["group_label_shifts"] = {c: {k: round(v, 4) for k, v in d.items()}
                                                     for c, d in self.group_shifts.items()}
            self._log(f"[fit-enhanced] group label calibration over {list(self.group_shifts)}")
        return self

    def _draw_label(self, cat_df, num_c, rng) -> pd.DataFrame:
        if not (self.group_calibrate and self.group_shifts):
            return E.sample_label_models(self.labels, self.feats, cat_df, num_c, rng)
        p = _label_prob(self.labels, self.feats, cat_df, num_c)
        z = _logit(p)
        for c, d in self.group_shifts.items():
            z = z + cat_df[c].astype(str).map(d).fillna(0.0).values
        return pd.DataFrame({LABEL_COL: (rng.random(len(cat_df)) < _sigmoid(z)).astype(int)})

    def sample(self, n, rng):
        if not (self.use_context and self.group_calibrate and self.group_shifts):
            return super().sample(n, rng)       # identical to v2.1
        cat_df = self.cat.sample(n, rng)
        num_raw = self.copula.sample(cat_df, rng)
        num_c = apply_constraints(num_raw)
        task_df = self._draw_label(cat_df, num_c, rng)
        Xf = E._finding_matrix(self.feats, task_df, cat_df, num_c)
        disease_df = E.sample_diseases_context(n, task_df[LABEL_COL].values, self.disease_cols, self.findings, Xf, rng)
        return pd.concat([num_raw, task_df, disease_df, cat_df], axis=1)[self.columns].copy()


# =====================================================================================
# 2. Numeric-tuple guard
# =====================================================================================
def _numeric_hash(df: pd.DataFrame, decimals: int = 3) -> np.ndarray:
    cols = [c for c in NUMERIC_COLS if c in df.columns]
    t = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype("float64").round(decimals)
    return pd.util.hash_pandas_object(t, index=False).values


def _guard_numeric_tuples(out, real, model, rng, disease_value_sets, rounds: int = 5, decimals: int = 3,
                          verbose: bool = True):
    """Redraw rows whose rounded numeric tuple equals a real numeric tuple. Hash-based and non-private."""
    real_h = np.unique(_numeric_hash(real, decimals))
    for r in range(rounds):
        bad = np.isin(_numeric_hash(out, decimals), real_h)
        k = int(bad.sum())
        if verbose and r == 0:
            print(f"[guard] numeric tuples equal to a real tuple: {k} ({k / max(len(out), 1):.4%})")
        if k == 0:
            break
        fresh = apply_constraints(model.sample(k, rng), binary_cols=BINARY_COLS, disease_value_sets=disease_value_sets)
        out = pd.concat([out[~bad], fresh], ignore_index=True)
    return out


# =====================================================================================
# 4. Subgroup audit
# =====================================================================================
def subgroup_report(real: pd.DataFrame, synth: pd.DataFrame, group_cols: Sequence[str] = GROUP_COLS) -> dict:
    rep = {}
    for c in group_cols:
        if c in real.columns and c in synth.columns:
            r = real.groupby(real[c].astype(str))[LABEL_COL].mean()
            s = synth.groupby(synth[c].astype(str))[LABEL_COL].mean()
            levels = sorted(set(r.index) | set(s.index))
            rep[c] = {lv: {"real_rate": float(r.get(lv, np.nan)), "synth_rate": float(s.get(lv, np.nan)),
                           "abs_gap": float(abs(r.get(lv, np.nan) - s.get(lv, np.nan)))} for lv in levels}
            rep[c]["_max_abs_gap"] = float(np.nanmax([v["abs_gap"] for k, v in rep[c].items()]))
    return rep


# =====================================================================================
# Public API
# =====================================================================================
def generate_enhanced(
    df: pd.DataFrame,
    seed: int = 42,
    epsilon: Optional[float] = None,
    keep_missing: bool = True,
    profile: str = "balanced",
    use_context: bool = True,
    n_rows: Optional[int] = None,
    repair_copies: bool = True,
    dedupe_synthetic: bool = True,
    dup_decimals: int = 3,
    guard_numeric_tuples: bool = False,
    group_calibrate: bool = False,
    verbose: bool = True,
    return_model: bool = False,
    **dp_kwargs,
):
    """Fit on `df` (pass the 70% TRAIN part for a held-out protocol) and sample. Returns the same tuple as
    EHRGen.generate: (synthetic_df, pre_clinical_report, post_clinical_report[, model])."""
    if epsilon is not None:
        # Formal DP only through EHRGen_DP.py. No silent fallback to a non-DP mechanism.
        from EHRGen_DP import generate_dp
        return generate_dp(df, epsilon=epsilon, seed=seed, keep_missing=keep_missing, n_rows=n_rows,
                           dedupe_synthetic=dedupe_synthetic, verbose=verbose, return_model=return_model, **dp_kwargs)

    rng = np.random.default_rng(seed)
    df = df.copy().drop(columns=[c for c in ID_COLS if c in df.columns])
    n_rows = int(n_rows or len(df))

    disease_cols = infer_disease_cols(df)
    base = set(NUMERIC_COLS + CATEGORICAL_COLS + TASK_COLS + ID_COLS + S.derived_cols)
    extras = [c for c in df.columns if c not in base and c not in disease_cols]
    df = df.drop(columns=[c for c in S.derived_cols if c in df.columns])   # derived: re-computed after sampling
    if extras:
        print(f"[schema] dropping non-finding extra column(s): {extras}")
        df = df.drop(columns=extras)
    for c in NUMERIC_COLS + TASK_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype(str).fillna("UNKNOWN")

    disease_value_sets: Dict[str, List[int]] = {}
    for c in disease_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        s = s.mask(s.notna() & ~s.isin(DISEASE_VALUE_ORDER))
        df[c] = s
        disease_value_sets[c] = [v for v in DISEASE_VALUE_ORDER if (s == v).any()] or [0]

    model = EHRGenEnhancedModel(epsilon=None, use_context=use_context, profile=profile, seed=seed, verbose=verbose,
                                group_calibrate=group_calibrate)
    model.fit(df, disease_cols, rng)
    rules = ehrgen_clinical_rules(disease_cols)
    model.diagnostics["clinical_real"] = evaluate_clinical_validity(df, rules)

    out = model.sample(n_rows, rng)
    pre_report = evaluate_clinical_validity(out, rules)
    out = apply_constraints(out, binary_cols=BINARY_COLS, disease_value_sets=disease_value_sets)
    if repair_copies:
        out = E._repair_exact_copies(out, df, model, rng, disease_value_sets, verbose=verbose,
                                     dedupe_synthetic=dedupe_synthetic, decimals=dup_decimals)
    if guard_numeric_tuples:
        out = _guard_numeric_tuples(out, df, model, rng, disease_value_sets, decimals=dup_decimals, verbose=verbose)
    out = add_derived(out, disease_cols)
    post_report = evaluate_clinical_validity(out, rules)

    if not keep_missing and disease_cols:
        out[disease_cols] = out[disease_cols].fillna(0).astype(int)
    return (out, pre_report, post_report, model) if return_model else (out, pre_report, post_report)


def main_enhanced(data_path: str, out_dir: str, seed: int = 42, n_files: int = 1, profile: str = "balanced",
                  use_context: bool = True, epsilon: Optional[float] = None, fit_on: str = "train",
                  guard_numeric_tuples: bool = False, group_calibrate: bool = False, tag: str = "ehrgen",
                  split_dir: Optional[str] = None, verbose: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    full = pd.read_csv(data_path)
    train, test = split_real(full)
    if split_dir:
        os.makedirs(split_dir, exist_ok=True)
        train.to_csv(os.path.join(split_dir, "real_train.csv"), index=False)
        test.to_csv(os.path.join(split_dir, "real_test.csv"), index=False)
    fit_df = train if fit_on == "train" else full
    meta = {"fit_on": fit_on, "n_full": len(full), "n_train": len(train), "n_test": len(test),
            "split_seed": SPLIT_SEED, "test_size": TEST_SIZE, "train_hash": _df_hash(train), "test_hash": _df_hash(test)}
    if fit_on == "all":
        print("[warn] fitting on ALL rows: the evaluator's 30% test part is then NOT held out from the generator.")

    for i in range(n_files):
        s = seed + i
        t0 = time.time()
        out, pre, post, model = generate_enhanced(fit_df, seed=s, epsilon=epsilon, profile=profile,
                                                  use_context=use_context, guard_numeric_tuples=guard_numeric_tuples,
                                                  group_calibrate=group_calibrate, verbose=verbose, return_model=True)
        path = os.path.join(out_dir, f"{tag}_s{s}.csv")
        out.to_csv(path, index=False)
        audit = privacy_audit(fit_df, out, decimals=3)
        report = {"tag": tag, "seed": s, "epsilon": epsilon, "profile": profile, "use_context": use_context,
                  "guard_numeric_tuples": guard_numeric_tuples, "group_calibrate": group_calibrate, "split": meta,
                  "seconds": round(time.time() - t0, 1), "privacy_audit": audit,
                  "clinical_post": post, "subgroup": subgroup_report(fit_df, out),
                  "diagnostics": getattr(model, "diagnostics", {})}
        with open(os.path.join(out_dir, f"{tag}_s{s}_report.json"), "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"[{tag} seed {s}] wrote {len(out)} rows -> {path} ({report['seconds']}s) | audit {audit}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EHRGen Enhanced (v2.1 + held-out protocol + optional guards)")
    ap.add_argument("--data", default=REAL_DATA_PATH)
    ap.add_argument("--out_dir", default="generated_rigor")
    ap.add_argument("--tag", default="ehrgen", help="file-name prefix; files are <tag>_s<seed>.csv")
    ap.add_argument("--profile", default="balanced", choices=sorted(PROFILES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_files", type=int, default=1)
    ap.add_argument("--epsilon", type=float, default=None, help="dispatch to EHRGen_DP.py (formal epsilon-DP)")
    ap.add_argument("--legacy", action="store_true", help="v1 independent-block model (ablation arm)")
    ap.add_argument("--fit_on", choices=["train", "all"], default="train")
    ap.add_argument("--guard_numeric_tuples", action="store_true")
    ap.add_argument("--group_calibrate", action="store_true")
    ap.add_argument("--split_dir", default=None, help="also write real_train.csv / real_test.csv here")
    a = ap.parse_args()
    main_enhanced(a.data, a.out_dir, seed=a.seed, n_files=a.n_files, profile=a.profile, use_context=not a.legacy,
                  epsilon=a.epsilon, fit_on=a.fit_on, guard_numeric_tuples=a.guard_numeric_tuples,
                  group_calibrate=a.group_calibrate, tag=a.tag, split_dir=a.split_dir)
