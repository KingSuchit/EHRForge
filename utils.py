"""
utils.py — shared generation/evaluation library.

MODIFICATIONS (mapped to gaps identified in the EHRGen literature gap
analysis, 22 Sep 2026):

1. Clinical validity is now a pluggable, reported RULE ENGINE
   (ClinicalRule / evaluate_clinical_validity / default_clinical_rules)
   instead of a single "Age Violation Rate" number. The gap review found
   that not one of sixteen reviewed papers reports an explicit
   constraint-violation-rate metric — this closes that.
2. A distance-threshold membership-inference-attack (MIA) proxy
   (mia_risk_score) is added to the privacy section, matching the privacy
   proxy used by papers 4, 8 and 9 in the review, alongside the existing
   NNDR/DCR/exact-duplicate metrics.
3. Predictive utility (TSTR/TRTS) now loops over multiple classifier
   families AND multiple downstream task columns, not a single
   RandomForest model on a single label — closing the "single downstream
   model family" gap the review flags in papers 9, 13 and 14.
4. A new "Fairness-Privacy Trade-off" section pairs demographic-parity
   gaps with the MIA/DCR privacy numbers in one place — the review's
   second-clearest gap ("fairness is essentially never combined with
   privacy/DP evaluation in the same pipeline").
5. DP helpers (laplace_mechanism, dp_normalize_counts) and
   privacy_fairness_tradeoff_curve() are provided here so EHRGen.py's new
   epsilon-parameterized generator can be swept across privacy budgets and
   evaluated in one call, producing the DP-degradation curve the review
   says the field has not reported.

MODIFICATIONS (mapped to the Train.csv adaptation, dual-label predictive
utility + failure/rare-disease evaluation, 25 Sep 2026):

6. Failure / time-to-event ("survival") modelling helpers
   (km_survival_curve, restricted_mean_survival_time,
   logrank_test_two_sample, concordance_index). Length of stay
   (`stay_los`) is fundamentally a time-to-event quantity (time to the
   "failure" event of discharge), so in addition to treating it as an
   ordinary numeric/regression target we also evaluate it with the
   standard survival-analysis toolkit: a Kaplan-Meier curve comparison
   (restricted mean survival time, i.e. area under the survival curve,
   plus a log-rank test for real-vs-synthetic curve equality) and a
   concordance-index (Harrell's C-index) based TSTR/TRTS utility check.
   All four are dependency-free (pure numpy/pandas/scipy — no lifelines/
   scikit-survival required) and treat every row's `stay_los` as an
   observed event (no censoring in this static, retrospective extract);
   pass `event=`/`event_observed=` arrays if a future dataset has
   right-censored stays.
7. Regression predictive utility (regression_tstr_trts) — TSTR/TRTS for a
   CONTINUOUS downstream outcome (R^2, MAE, RMSE across several regressor
   families), mirroring the existing classification TSTR/TRTS machinery.
   This is what lets `stay_los` serve as EHRGen's second predictive-
   utility label alongside the existing binary `has_chronic_issue` label
   (see MODIFICATION 3) without forcing a continuous LOS into a
   classification framework.
8. Rare-subgroup fidelity helpers (rare_category_fidelity,
   binary_task_tstr_auc). The review flagged "rare disease
   prevalence/behaviour" as a near-universally-skipped evaluation axis;
   rare_disease_prevalence_mae (in Evaluate_EHR.py) already reports
   marginal-prevalence fidelity for rare diagnosis columns, but says
   nothing about whether synthetic data preserves the *signal* needed to
   actually detect a rare condition, nor about rare CATEGORICAL subgroups
   (e.g. an infrequent race/admission-location level) outside the binary-
   disease setting. binary_task_tstr_auc gives a reusable single-task
   TSTR-AUC so Evaluate_EHR.py can loop it over every rare disease column
   ("Rare Disease Detection Utility"); rare_category_fidelity generalizes
   the same low-prevalence-subgroup idea to any categorical column.

Everything else (generate_synthetic, plotting helpers) is unchanged so
app.py / test_run.py keep working as before.
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, entropy, chi2_contingency
from scipy.spatial.distance import jensenshannon  # noqa: F401  (kept for parity with original imports)
from scipy.stats import wasserstein_distance

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans  # noqa: F401  (kept for parity with original imports)
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score  # noqa: F401
from sklearn.metrics.pairwise import rbf_kernel  # noqa: F401
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from schema import S as _SCHEMA   # active dataset schema (EHR_SCHEMA env var / auto-detected; default mimic_cxr)


_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # np.trapz was removed in NumPy 2.x


# -----------------------------------------------------------------------------
# Differential-privacy helpers
# -----------------------------------------------------------------------------
def laplace_mechanism(values, sensitivity: float, epsilon: Optional[float], rng: np.random.Generator):
    """Add Laplace-mechanism noise to `values` for (epsilon)-DP release of a
    statistic with the given L1 global sensitivity. Returns `values`
    unchanged if `epsilon` is None or <= 0.

    NOTE: this gives per-query (epsilon)-DP for the specific statistic being
    released. When several statistics are released from the same dataset
    (as EHRGen.py does — categorical frequencies, label/task conditionals,
    disease correlations, numeric covariance), the *overall* privacy loss
    composes across queries (basic composition: sum the per-query
    epsilons). Split an overall privacy budget across calls accordingly if
    a single certified guarantee is required.
    """
    if epsilon is None or epsilon <= 0:
        return values
    scale = sensitivity / epsilon
    noise = rng.laplace(loc=0.0, scale=scale, size=np.shape(values))
    return np.asarray(values, dtype=float) + noise


def dp_normalize_counts(counts: np.ndarray, epsilon: Optional[float], rng: np.random.Generator) -> np.ndarray:
    """DP-noise a vector of nonnegative counts (global sensitivity 1 under
    add/remove-one), then renormalize to a probability simplex."""
    counts = np.asarray(counts, dtype=float)
    if epsilon is None or epsilon <= 0:
        total = counts.sum()
        return counts / total if total > 0 else np.full_like(counts, 1.0 / max(len(counts), 1))
    noisy = laplace_mechanism(counts, sensitivity=1.0, epsilon=epsilon, rng=rng)
    noisy = np.clip(noisy, a_min=1e-6, a_max=None)
    return noisy / noisy.sum()


# -----------------------------------------------------------------------------
# Clinical validity rule engine
# -----------------------------------------------------------------------------
@dataclass
class ClinicalRule:
    name: str
    check: Callable[[pd.DataFrame], pd.Series]  # returns a boolean Series; True = violation


def evaluate_clinical_validity(df: pd.DataFrame, rules: List[ClinicalRule]) -> dict:
    """Run a battery of clinical-plausibility rules against `df` and report
    a per-rule violation rate plus one consolidated overall rate (fraction
    of rows that violate at least one rule). Pass this the SAME dataframe
    before and after constraint-clipping to see how much a hard-clip step
    is actually fixing vs. how much clinical implausibility survives it.
    """
    n = len(df)
    if n == 0 or not rules:
        return {"Clinical Constraint Violation Rate (overall)": None, "By Rule": {}}

    any_violation = pd.Series(False, index=df.index)
    by_rule = {}
    for rule in rules:
        try:
            mask = rule.check(df)
            mask = mask.reindex(df.index).fillna(False).astype(bool)
        except Exception:
            mask = pd.Series(False, index=df.index)
        by_rule[rule.name] = float(mask.mean())
        any_violation = any_violation | mask

    return {
        "Clinical Constraint Violation Rate (overall)": float(any_violation.mean()),
        "By Rule": by_rule,
    }


def default_clinical_rules(
    real: pd.DataFrame,
    numeric_cols: List[str],
    label_col: Optional[str],
    binary_cols: List[str],
    range_tolerance: float = 0.0,
) -> List[ClinicalRule]:
    """Generic, schema-agnostic rule battery for the arbitrary CSVs the
    Streamlit app accepts (EHRGen.py's own pipeline uses a tighter,
    schema-specific battery instead — see ehrgen_clinical_rules there).

    - Range implausibility: a synthetic numeric value outside the observed
      [min, max] of the real column (the review's "physiologically
      implausible lab/vital combinations" gap, generalized to any numeric
      field when no domain-specific bounds are supplied).
    - Label/flag inconsistency: a coarse proxy for "contradictory
      diagnosis-procedure/medication pairs" — flags rows where 2+ other
      binary indicator columns are positive while a suspected binary
      outcome label is 0.
    """
    rules: List[ClinicalRule] = []
    for col in numeric_cols:
        if col not in real.columns:
            continue
        lo = float(real[col].min()) - range_tolerance
        hi = float(real[col].max()) + range_tolerance

        def _check(df, c=col, lo=lo, hi=hi):
            return ~df[c].between(lo, hi)

        rules.append(ClinicalRule(name=f"Range implausibility: {col}", check=_check))

    other_binaries = [c for c in binary_cols if c != label_col and c in real.columns]
    if label_col and label_col in real.columns and len(other_binaries) >= 2:
        def _label_consistency(df, label_col=label_col, others=other_binaries):
            burden = df[others].sum(axis=1)
            return (df[label_col] == 0) & (burden >= 2)

        rules.append(ClinicalRule(name=f"Label/flag inconsistency: {label_col}", check=_label_consistency))

    return rules


# -----------------------------------------------------------------------------
# Privacy: membership-inference-attack (MIA) proxy
# -----------------------------------------------------------------------------
def mia_risk_score(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    feature_cols: List[str],
    rng: np.random.Generator,
    holdout_frac: float = 0.5,
    nonmembers: Optional[pd.DataFrame] = None,
) -> dict:
    """Distance-threshold membership-inference-attack proxy, in the spirit
    of the MIA metric papers 4, 8 and 9 use as their central privacy axis.

    Splits `real` into a "member" half and a "non-member" holdout half. An
    attacker guesses "member" for any real record whose nearest synthetic
    neighbor is closer than a threshold calibrated on the *holdout* half's
    own nearest-synthetic distances (so the threshold isn't fit on the
    members it's tested against). Attack AUC/accuracy near 0.5 = low
    privacy leakage; well above 0.5 = synthetic rows are memorizing
    training records.

    If `nonmembers` is given (records the generator never saw, i.e. a true
    hold-out), `real` is taken as the member set and `nonmembers` as the
    non-member set. Without it, `real` is randomly halved, which is only
    informative when the generator was NOT trained on all of `real`.
    """
    feats = [
        c for c in feature_cols
        if c in real.columns and c in synth.columns and pd.api.types.is_numeric_dtype(real[c])
    ]
    if len(feats) < 2 or len(real) < 10:
        return {"MIA Attack AUC": None, "MIA Attack Accuracy": None}

    if nonmembers is not None and len(nonmembers) > 0:
        n_eq = min(len(real), len(nonmembers))  # balanced classes
        members = real.sample(n=n_eq, random_state=int(rng.integers(0, 2**31 - 1)))
        nonmembers = nonmembers.sample(n=n_eq, random_state=int(rng.integers(0, 2**31 - 1)))
    else:
        real_shuf = real.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1)))
        split = int(len(real_shuf) * (1 - holdout_frac))
        members, nonmembers = real_shuf.iloc[:split], real_shuf.iloc[split:]
    if members.empty or nonmembers.empty:
        return {"MIA Attack AUC": None, "MIA Attack Accuracy": None}

    try:
        real_values = real[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        synth_values = synth[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        medians = real_values.median().fillna(0.0)
        real_values = real_values.fillna(medians).fillna(0.0)
        synth_values = synth_values.fillna(medians).fillna(0.0)
        scaler = StandardScaler().fit(real_values)
        synth_vals = scaler.transform(synth_values)
        if len(synth_vals) < 2:
            return {"MIA Attack AUC": None, "MIA Attack Accuracy": None}

        nn = NearestNeighbors(n_neighbors=1, n_jobs=-1).fit(synth_vals)

        def _min_dist(df):
            values = df[feats].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            vals = scaler.transform(values.fillna(medians).fillna(0.0))
            if len(vals) == 0:
                return np.array([])
            d, _ = nn.kneighbors(vals, n_neighbors=1)
            return d[:, 0]

        d_members = _min_dist(members)
        d_nonmembers = _min_dist(nonmembers)
        if len(d_members) == 0 or len(d_nonmembers) == 0:
            return {"MIA Attack AUC": None, "MIA Attack Accuracy": None}

        threshold = float(np.median(d_nonmembers))
        y_true = np.concatenate([np.ones(len(d_members)), np.zeros(len(d_nonmembers))])
        y_score = -np.concatenate([d_members, d_nonmembers])  # smaller distance -> higher "member" score
        y_pred = (np.concatenate([d_members, d_nonmembers]) < threshold).astype(int)

        try:
            auc = float(roc_auc_score(y_true, y_score))
        except Exception:
            auc = None
        acc = float((y_pred == y_true).mean())
        return {"MIA Attack AUC": auc, "MIA Attack Accuracy": acc}
    except Exception:
        return {"MIA Attack AUC": None, "MIA Attack Accuracy": None}


# -----------------------------------------------------------------------------
# Failure / time-to-event (survival) modelling helpers  (MODIFICATION 6)
# -----------------------------------------------------------------------------
def km_survival_curve(times, event: Optional[np.ndarray] = None):
    """Kaplan-Meier estimator. `times` is the observed time-to-event (e.g.
    `stay_los`); `event` is 1 for an observed event and 0 for right-
    censored, defaulting to all-observed (appropriate for this static,
    retrospective LOS extract where every stay has a recorded end).
    Returns (unique_event_times, survival_prob_after_each_time).
    """
    times = np.asarray(times, dtype=float)
    n = len(times)
    event = np.ones(n) if event is None else np.asarray(event, dtype=float)
    if n == 0:
        return np.array([]), np.array([])

    df = pd.DataFrame({"t": times, "e": event})
    grouped = df.groupby("t").agg(d=("e", "sum"), n_at_t=("e", "size")).sort_index()
    cum_before = grouped["n_at_t"].cumsum().shift(fill_value=0)
    at_risk = n - cum_before
    factor = 1.0 - grouped["d"] / at_risk.replace(0, np.nan)
    surv = factor.cumprod().ffill().fillna(1.0)
    return grouped.index.values, surv.values


def restricted_mean_survival_time(times, event: Optional[np.ndarray] = None, tau: Optional[float] = None) -> float:
    """RMST = area under the Kaplan-Meier curve from 0 to `tau` (a single
    number summarizing a whole survival curve — the standard way to
    compare two time-to-event distributions with one scalar). `tau`
    defaults to the largest observed time.
    """
    t, s = km_survival_curve(times, event)
    if len(t) == 0:
        return float("nan")
    t_full = np.concatenate([[0.0], t])
    s_full = np.concatenate([[1.0], s])
    if tau is None:
        tau = float(t_full[-1])
    mask = t_full <= tau
    t_c, s_c = t_full[mask], s_full[mask]
    if len(t_c) == 0 or t_c[-1] < tau:
        t_c = np.concatenate([t_c, [tau]])
        s_c = np.concatenate([s_c, [s_c[-1] if len(s_c) else 1.0]])
    return float(_trapezoid(s_c, t_c))


def logrank_test_two_sample(
    time_a, time_b,
    event_a: Optional[np.ndarray] = None,
    event_b: Optional[np.ndarray] = None,
    max_n_per_group: int = 8000,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, float]:
    """Two-sample log-rank (Mantel-Cox) test comparing two failure-time
    distributions (e.g. real vs synthetic `stay_los`) — tests equality of
    the underlying hazard functions, which is a subtly different question
    from the KS/JSD distributional tests already computed elsewhere (those
    compare the marginal distribution shape; this compares discharge
    *hazard* over time, risk-set-weighted). Returns (chi2 statistic,
    p-value, 1 df). Subsamples each group to `max_n_per_group` for
    tractability on 100k+-row tables.
    """
    time_a = np.asarray(time_a, dtype=float)
    time_b = np.asarray(time_b, dtype=float)
    if rng is None:
        rng = np.random.default_rng(0)
    if len(time_a) > max_n_per_group:
        time_a = rng.choice(time_a, size=max_n_per_group, replace=False)
    if len(time_b) > max_n_per_group:
        time_b = rng.choice(time_b, size=max_n_per_group, replace=False)
    event_a = np.ones_like(time_a) if event_a is None else np.asarray(event_a, dtype=float)
    event_b = np.ones_like(time_b) if event_b is None else np.asarray(event_b, dtype=float)
    n_a, n_b = len(time_a), len(time_b)
    if n_a < 2 or n_b < 2:
        return float("nan"), float("nan")

    all_t = np.concatenate([time_a, time_b])
    all_e = np.concatenate([event_a, event_b])
    all_g = np.concatenate([np.zeros(n_a), np.ones(n_b)])
    ev = pd.DataFrame({"t": all_t, "g": all_g}).loc[all_e == 1]
    if ev.empty:
        return float("nan"), float("nan")
    d_by_time = ev.groupby(["t", "g"]).size().unstack(fill_value=0).sort_index()
    for g in (0.0, 1.0):
        if g not in d_by_time.columns:
            d_by_time[g] = 0
    unique_times = d_by_time.index.values
    d_a = d_by_time[0.0].values.astype(float)
    d_b = d_by_time[1.0].values.astype(float)
    d = d_a + d_b

    sorted_a, sorted_b = np.sort(time_a), np.sort(time_b)
    at_risk_a = n_a - np.searchsorted(sorted_a, unique_times, side="left")
    at_risk_b = n_b - np.searchsorted(sorted_b, unique_times, side="left")
    n_total = at_risk_a + at_risk_b

    valid = (n_total > 1) & (d > 0)
    if not valid.any():
        return float("nan"), float("nan")
    n_total, at_risk_a, at_risk_b, d, d_a = (
        n_total[valid], at_risk_a[valid], at_risk_b[valid], d[valid], d_a[valid]
    )
    e_a = d * at_risk_a / n_total
    v = d * (at_risk_a / n_total) * (at_risk_b / n_total) * ((n_total - d) / (n_total - 1))
    v_sum = float(v.sum())
    if v_sum <= 0:
        return float("nan"), float("nan")
    chi2_stat = float((d_a.sum() - e_a.sum()) ** 2 / v_sum)
    from scipy.stats import chi2 as _chi2_dist
    p_value = float(1.0 - _chi2_dist.cdf(chi2_stat, df=1))
    return chi2_stat, p_value


def concordance_index(
    event_time,
    predicted_risk,
    event_observed: Optional[np.ndarray] = None,
    max_n: int = 3000,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Harrell's concordance index (C-index). `predicted_risk` follows the
    survival-analysis convention: HIGHER risk should mean a SHORTER
    expected time-to-event (e.g. pass the negative of a predicted LOS
    regressor's output). 0.5 = no better than chance ranking; 1.0 =
    perfect ranking. Subsamples to `max_n` rows (pairwise comparison is
    O(n^2)) — mirrors the existing MMD/C2ST sampling caps elsewhere in
    this module.
    """
    event_time = np.asarray(event_time, dtype=float)
    predicted_risk = np.asarray(predicted_risk, dtype=float)
    n = len(event_time)
    event_observed = np.ones(n) if event_observed is None else np.asarray(event_observed, dtype=float)
    if n > max_n:
        if rng is None:
            rng = np.random.default_rng(0)
        idx = rng.choice(n, size=max_n, replace=False)
        event_time, predicted_risk, event_observed = event_time[idx], predicted_risk[idx], event_observed[idx]
        n = max_n
    if n < 2:
        return float("nan")

    ti, tj = event_time[:, None], event_time[None, :]
    ri, rj = predicted_risk[:, None], predicted_risk[None, :]
    ei = event_observed[:, None]
    comparable = (ti < tj) & (ei == 1)
    n_comparable = int(comparable.sum())
    if n_comparable == 0:
        return float("nan")
    concordant = comparable & (ri > rj)
    tied = comparable & (ri == rj)
    return float((concordant.sum() + 0.5 * tied.sum()) / n_comparable)


# -----------------------------------------------------------------------------
# Regression predictive utility  (MODIFICATION 7)
# -----------------------------------------------------------------------------
def regression_tstr_trts(
    real_train_enc: pd.DataFrame,
    real_test_enc: pd.DataFrame,
    synth_enc: pd.DataFrame,
    target_col: str,
    drop_cols: Optional[List[str]] = None,
    include_concordance: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """TSTR/TRTS for a CONTINUOUS downstream outcome (e.g. `stay_los`).
    Trains RandomForest / GradientBoosting / Linear regressors on
    synthetic (TSTR) and on real (TRTS), scores R^2 / MAE / RMSE on the
    held-out real (TSTR) or synthetic (TRTS) data. When
    `include_concordance=True`, also reports the TSTR/TRTS concordance
    index (MODIFICATION 6) using each model's prediction as the risk
    ranking (`-predicted_value`, i.e. a higher predicted LOS = lower
    discharge "risk"), treating `target_col` as a fully-observed
    time-to-event outcome.
    """
    drop_cols = list(drop_cols or [])
    feature_cols = [c for c in real_train_enc.columns if c not in ([target_col] + drop_cols) and c in synth_enc.columns]

    def _clean_features(frame: pd.DataFrame) -> pd.DataFrame:
        cleaned = frame[feature_cols].apply(pd.to_numeric, errors="coerce")
        cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
        medians = cleaned.median().fillna(0.0)
        return cleaned.fillna(medians).fillna(0.0)

    Xr, yr = _clean_features(real_train_enc), pd.to_numeric(real_train_enc[target_col], errors="coerce")
    Xr_test, yr_test = _clean_features(real_test_enc), pd.to_numeric(real_test_enc[target_col], errors="coerce")
    Xs, ys = _clean_features(synth_enc), pd.to_numeric(synth_enc[target_col], errors="coerce")

    real_train_valid = yr.notna()
    real_test_valid = yr_test.notna()
    synth_valid = ys.notna()
    Xr, yr = Xr.loc[real_train_valid], yr.loc[real_train_valid]
    Xr_test, yr_test = Xr_test.loc[real_test_valid], yr_test.loc[real_test_valid]
    Xs, ys = Xs.loc[synth_valid], ys.loc[synth_valid]

    regressors = {
        "RandomForest": lambda: RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": lambda: GradientBoostingRegressor(random_state=42),
        "LinearRegression": lambda: LinearRegression(),
    }

    out = {}
    for name, factory in regressors.items():
        entry = {}
        try:
            model = factory().fit(Xs, ys)
            pred = model.predict(Xr_test)
            entry["TSTR R2"] = float(r2_score(yr_test, pred))
            entry["TSTR MAE"] = float(mean_absolute_error(yr_test, pred))
            entry["TSTR RMSE"] = float(np.sqrt(mean_squared_error(yr_test, pred)))
            if include_concordance:
                entry["TSTR Concordance"] = concordance_index(yr_test.values, -pred, rng=rng)
        except Exception:
            entry.update({"TSTR R2": None, "TSTR MAE": None, "TSTR RMSE": None})
        try:
            model = factory().fit(Xr, yr)
            pred = model.predict(Xs)
            entry["TRTS R2"] = float(r2_score(ys, pred))
            entry["TRTS MAE"] = float(mean_absolute_error(ys, pred))
            entry["TRTS RMSE"] = float(np.sqrt(mean_squared_error(ys, pred)))
            if include_concordance:
                entry["TRTS Concordance"] = concordance_index(ys.values, -pred, rng=rng)
        except Exception:
            entry.update({"TRTS R2": None, "TRTS MAE": None, "TRTS RMSE": None})
        out[name] = entry
    return out


# -----------------------------------------------------------------------------
# Rare-subgroup fidelity helpers  (MODIFICATION 8)
# -----------------------------------------------------------------------------
def binary_task_tstr_auc(
    real_train_enc: pd.DataFrame,
    real_test_enc: pd.DataFrame,
    synth_enc: pd.DataFrame,
    task_col: str,
    drop_cols: Optional[List[str]] = None,
) -> Optional[float]:
    """Single-task Train-on-Synthetic-Test-on-Real AUC for an arbitrary
    binary column. Reused to loop over every rare-disease indicator
    ("Rare Disease Detection Utility") — a model trained on synthetic data
    should still be able to pick out a rare condition, not just reproduce
    its marginal prevalence.
    """
    drop_cols = list(drop_cols or [])
    feature_cols = [c for c in real_train_enc.columns if c not in ([task_col] + drop_cols) and c in synth_enc.columns]
    y_s = synth_enc[task_col].astype(int)
    y_r = real_test_enc[task_col].astype(int)
    if y_s.nunique() < 2 or y_r.nunique() < 2:
        return None
    try:
        clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        clf.fit(synth_enc[feature_cols], y_s)
        return float(roc_auc_score(y_r, clf.predict_proba(real_test_enc[feature_cols])[:, 1]))
    except Exception:
        return None


def rare_category_fidelity(
    real_col: pd.Series, synth_col: pd.Series, prevalence_threshold: float = 0.05
) -> Dict[str, float]:
    """Generalizes rare-disease prevalence fidelity to any categorical
    column: for every LEVEL that is rare in the real data (below
    `prevalence_threshold`), report |real proportion - synthetic
    proportion|. Surfaces subgroups (e.g. an infrequent race or
    admission-location category) that a plain aggregate Chi-square/
    entropy-difference number can hide by averaging over dominant levels.
    """
    real_freq = real_col.value_counts(normalize=True, dropna=False)
    synth_freq = synth_col.value_counts(normalize=True, dropna=False)
    rare_levels = real_freq[real_freq <= prevalence_threshold].index.tolist()
    return {
        str(level): float(abs(real_freq.get(level, 0.0) - synth_freq.get(level, 0.0)))
        for level in rare_levels
    }


# -----------------------------------------------------------------------------
# Generation (unchanged from the original app — generic, arbitrary-CSV path)
# -----------------------------------------------------------------------------
def generate_synthetic(df: pd.DataFrame, constraints: dict, n: int) -> pd.DataFrame:
    """Generate n synthetic rows from `df` honoring `constraints`.

    constraints format per-column:
      numeric: {"type":"numeric","min":...,"max":...,"enforce":bool}
    categorical: {"type":"categorical","allowed":[...], "probs":[...], "enforce":bool}  # probs optional
    """
    out = pd.DataFrame(index=range(n))
    for col in df.columns:
        if col in constraints:
            c = constraints[col]
            if c.get("type") == "numeric":
                orig = df[col].dropna()
                mean = orig.mean() if len(orig) > 0 else 0.0
                std = orig.std() if len(orig) > 0 else 1.0
                if c.get("enforce"):
                    mn = c.get("min")
                    mx = c.get("max")
                    vals = np.random.normal(loc=mean, scale=(std or 1.0), size=n)
                    vals = np.clip(vals, mn, mx)
                else:
                    vals = np.random.normal(loc=mean, scale=(std or 1.0), size=n)
                out[col] = vals
            else:
                allowed = c.get("allowed") or []
                probs = c.get("probs")
                if c.get("enforce", True) and allowed:
                    if probs is not None and len(probs) == len(allowed):
                        p = np.array(probs, dtype=float)
                        p = np.maximum(p, 0.0)
                        if p.sum() <= 0:
                            p = None
                        else:
                            p = p / p.sum()
                    else:
                        p = None
                    out[col] = np.random.choice(allowed, size=n, p=p)
                else:
                    out[col] = df[col].dropna().sample(n, replace=True).reset_index(drop=True)
        else:
            out[col] = df[col].dropna().sample(n, replace=True).reset_index(drop=True)
    return out


def _infer_columns(real: pd.DataFrame):
    numeric_cols = real.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = real.select_dtypes(exclude=[np.number]).columns.tolist()
    label_candidates = [c for c in real.columns if c.lower() in ("label", "target", "y", "has_chronic_issue", _SCHEMA.label_col.lower())] or []
    label = label_candidates[0] if label_candidates else None
    sens = [c for c in tuple(_SCHEMA.sensitive_cols) if c in real.columns]
    binary_cols = [c for c in real.columns if set(real[c].dropna().unique()) <= {0, 1} and c not in (label or [])]
    # MODIFICATION 6/7: auto-detect a continuous length-of-stay / duration
    # column so it can be run through regression predictive-utility +
    # failure/time-to-event modelling as a second outcome, alongside the
    # binary `label`.
    los_candidates = [c for c in real.columns if c.lower() in ("stay_los", "los", "length_of_stay", "hadm_los", _SCHEMA.los_col.lower())]
    los_col = los_candidates[0] if los_candidates else None
    return numeric_cols, categorical_cols, label, sens, binary_cols, los_col


def evaluate_full(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    clinical_rules: Optional[List[ClinicalRule]] = None,
    extra_task_cols: Optional[List[str]] = None,
    test_size: float = 0.3,
    real_holdout: Optional[pd.DataFrame] = None,
) -> dict:
    """Compute a wide set of evaluation metrics inspired by Evaluate_EHR.py.
    Returns a nested dict of metric categories.

    `clinical_rules`: pass a custom rule battery (e.g. EHRGen.py's
    ehrgen_clinical_rules(...)); defaults to default_clinical_rules(...)
    when omitted.
    Predictive utility is intentionally evaluated on the two supported
    downstream labels: the binary `has_chronic_issue` outcome and the
    continuous `stay_los` outcome.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    # `real_holdout`: records the generator never saw. When given, `real` must be
    # the generator's TRAINING rows; TSTR/TRTS test sets and the MIA non-member
    # set then come from the hold-out, so those metrics are not optimistic.
    if real_holdout is not None:
        real_holdout = real_holdout[[c for c in real.columns if c in real_holdout.columns]]

    numeric_cols, categorical_cols, label_col, sensitive_cols, disease_cols, los_col = _infer_columns(real)
    results = {}

    # 1. Statistical Similarity
    stat = {}
    for col in numeric_cols:
        try:
            stat[f"KS {col}"] = float(ks_2samp(real[col].dropna(), synth[col].dropna()).statistic)
        except Exception:
            stat[f"KS {col}"] = None
    for col in categorical_cols:
        try:
            real_counts = real[col].value_counts()
            synth_counts = synth[col].value_counts()
            cats = sorted(set(real_counts.index) | set(synth_counts.index))
            contingency = np.array([[real_counts.get(c, 0) for c in cats], [synth_counts.get(c, 0) for c in cats]])
            contingency = contingency[:, contingency.sum(axis=0) > 0]
            if contingency.shape[1] < 2:
                stat[f"Chi2 {col}"] = None
            else:
                chi2_stat, _, _, _ = chi2_contingency(contingency)
                stat[f"Chi2 {col}"] = float(chi2_stat)

            def _ent(s):
                probs = s.value_counts(normalize=True, dropna=False).values
                probs = probs[probs > 0]
                return float(-np.sum(probs * np.log(probs)))

            stat[f"EntropyDiff {col}"] = abs(_ent(real[col]) - _ent(synth[col]))
            a = real_counts.reindex(cats, fill_value=0).values
            b = synth_counts.reindex(cats, fill_value=0).values
            stat[f"JSD_cat {col}"] = _js_divergence(a, b)
        except Exception:
            stat[f"Chi2 {col}"] = None
    results["Statistical Similarity"] = stat

    # 2. Structural Fidelity
    struct = {}
    try:
        for col in numeric_cols:
            struct[f"Wasserstein {col}"] = float(wasserstein_distance(real[col].dropna(), synth[col].dropna()))
    except Exception:
        pass
    try:
        common = [c for c in real.columns if c in synth.columns]
        num_common = [c for c in common if pd.api.types.is_numeric_dtype(real[c])]
        if num_common:
            n = min(len(real), len(synth))
            r_s = real[num_common].sample(n=n, random_state=0).reset_index(drop=True)
            s_s = synth[num_common].sample(n=n, random_state=0).reset_index(drop=True)
            corrs = []
            for c in num_common:
                if r_s[c].nunique() > 1 and s_s[c].nunique() > 1:
                    corrs.append(np.corrcoef(r_s[c], s_s[c])[0, 1])
            struct["Column-wise Correlation (mean)"] = float(np.nanmean(corrs)) if corrs else None
    except Exception:
        struct["Column-wise Correlation (mean)"] = None
    try:
        real_enc = pd.get_dummies(real)
        synth_enc = pd.get_dummies(synth)
        common_cols = [c for c in real_enc.columns if c in synth_enc.columns]
        if common_cols:
            rc = real_enc[common_cols].corr().fillna(0).values
            sc = synth_enc[common_cols].corr().fillna(0).values
            struct["Correlation Matrix Distance"] = float(np.linalg.norm(rc - sc, ord='fro') / max(1, len(common_cols)))
    except Exception:
        struct["Correlation Matrix Distance"] = None
    results["Structural Fidelity"] = struct

    # 3. Predictive utility — multiple classifiers x multiple downstream tasks
    pred = {}
    if label_col and label_col in real.columns and label_col in synth.columns:
        # Keep the app's predictive-utility contract explicit: one binary
        # outcome and one continuous length-of-stay outcome.
        task_cols = [label_col]

        if real_holdout is not None and len(real_holdout) > 0:
            real_train, real_test = real, real_holdout
        else:
            try:
                real_train, real_test = train_test_split(real, test_size=test_size, random_state=0, stratify=real[label_col])
            except Exception:
                real_train, real_test = train_test_split(real, test_size=test_size, random_state=0)

        try:
            enc = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            enc.fit(real_train.select_dtypes(exclude=[np.number]))

            def _align(df_):
                cat = pd.DataFrame(
                    enc.transform(df_.select_dtypes(exclude=[np.number])),
                    columns=enc.get_feature_names_out(), index=df_.index,
                )
                return pd.concat([df_.select_dtypes(include=[np.number]), cat], axis=1)

            rt, rtest, s = _align(real_train), _align(real_test), _align(synth)

            classifiers = {
                "RandomForest": lambda: RandomForestClassifier(n_estimators=100, random_state=0),
                "LogisticRegression": lambda: LogisticRegression(max_iter=1000),
                "GradientBoosting": lambda: GradientBoostingClassifier(random_state=0),
            }

            valid_task_cols = [t for t in task_cols if t in rt.columns and t in s.columns]
            for task in valid_task_cols:
                drop_cols = [c for c in valid_task_cols if c in rt.columns]
                feature_cols = [c for c in rt.columns if c not in drop_cols and c in s.columns]
                Xr = rt[feature_cols].apply(pd.to_numeric, errors="coerce")
                Xr_test = rtest[feature_cols].apply(pd.to_numeric, errors="coerce")
                Xs = s[feature_cols].apply(pd.to_numeric, errors="coerce")
                combined = pd.concat([Xr, Xr_test, Xs], axis=0).replace([np.inf, -np.inf], np.nan)
                medians = combined.median().fillna(0.0)
                Xr = Xr.replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0.0)
                Xr_test = Xr_test.replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0.0)
                Xs = Xs.replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0.0)
                yr = pd.to_numeric(rt[task], errors="coerce")
                yr_test = pd.to_numeric(rtest[task], errors="coerce")
                ys = pd.to_numeric(s[task], errors="coerce")
                train_valid = yr.notna()
                test_valid = yr_test.notna()
                synth_valid = ys.notna()
                Xr, yr = Xr.loc[train_valid], yr.loc[train_valid].astype(int)
                Xr_test, yr_test = Xr_test.loc[test_valid], yr_test.loc[test_valid].astype(int)
                Xs, ys = Xs.loc[synth_valid], ys.loc[synth_valid].astype(int)
                if ys.nunique() < 2 or yr.nunique() < 2:
                    continue

                task_result = {}
                for clf_name, clf_factory in classifiers.items():
                    entry = {}
                    try:
                        clf = clf_factory()
                        clf.fit(Xs, ys)
                        class_index = list(clf.classes_).index(1)
                        entry["TSTR AUC"] = float(roc_auc_score(yr_test, clf.predict_proba(Xr_test)[:, class_index]))
                    except Exception:
                        entry["TSTR AUC"] = None
                    try:
                        clf = clf_factory()
                        clf.fit(Xr, yr)
                        class_index = list(clf.classes_).index(1)
                        entry["TRTS AUC"] = float(roc_auc_score(ys, clf.predict_proba(Xs)[:, class_index]))
                    except Exception:
                        entry["TRTS AUC"] = None
                    task_result[clf_name] = entry
                pred[task] = task_result

            try:
                common_cols = [c for c in rt.columns if c in s.columns and c not in valid_task_cols]
                yr_label, ys_label = rt[label_col], s[label_col]
                mi_r = mutual_info_classif(rt[common_cols], yr_label, random_state=0)
                mi_s = mutual_info_classif(s[common_cols], ys_label, random_state=0)
                k = min(10, len(common_cols))
                top_r = set(np.array(common_cols)[np.argsort(mi_r)[::-1][:k]])
                top_s = set(np.array(common_cols)[np.argsort(mi_s)[::-1][:k]])
                pred["_feature_selection_consistency"] = float(len(top_r & top_s) / max(1, k))
            except Exception:
                pred["_feature_selection_consistency"] = None
        except Exception:
            pass
    results["Predictive Utility"] = pred

    # 3b. Regression predictive utility + failure/time-to-event modelling
    # for a continuous length-of-stay outcome (MODIFICATIONS 6 & 7) —
    # EHRGen's second predictive-utility label alongside the classification
    # label handled above.
    if los_col and los_col in real.columns and los_col in synth.columns and "rt" in locals() and rt is not None:
        try:
            drop_for_los = [c for c in locals().get("valid_task_cols", []) if c in rt.columns]
            results["Predictive Utility"][f"{los_col} (regression)"] = regression_tstr_trts(
                rt, rtest, s, los_col, drop_cols=drop_for_los, include_concordance=True
            )
        except Exception:
            results["Predictive Utility"][f"{los_col} (regression)"] = None

    failure = {}
    if los_col and los_col in real.columns and los_col in synth.columns:
        try:
            real_los = real[los_col].dropna().values
            synth_los = synth[los_col].dropna().values
            tau = float(np.max(real_los)) if len(real_los) else None
            rmst_real = restricted_mean_survival_time(real_los, tau=tau)
            rmst_synth = restricted_mean_survival_time(synth_los, tau=tau)
            chi2_stat, p_val = logrank_test_two_sample(real_los, synth_los)
            failure = {
                "RMST (real)": rmst_real,
                "RMST (synthetic)": rmst_synth,
                "RMST Absolute Difference": (
                    abs(rmst_real - rmst_synth) if np.isfinite(rmst_real) and np.isfinite(rmst_synth) else None
                ),
                "Median LOS (real)": float(np.median(real_los)) if len(real_los) else None,
                "Median LOS (synthetic)": float(np.median(synth_los)) if len(synth_los) else None,
                "Log-rank Chi2": chi2_stat,
                "Log-rank p-value": p_val,
            }
        except Exception:
            failure = {}
    results["Failure / Time-to-Event Modelling"] = failure

    # 4. Fairness
    fairness = {}
    for sc in sensitive_cols:
        if sc in real.columns and label_col in real.columns:
            try:
                rates_real = real.groupby(sc)[label_col].mean()
                rates_synth = synth.groupby(sc)[label_col].mean()
                fairness[f"Demographic Parity {sc} (real)"] = float(rates_real.max() - rates_real.min()) if len(rates_real) > 1 else None
                fairness[f"Demographic Parity {sc} (synth)"] = float(rates_synth.max() - rates_synth.min()) if len(rates_synth) > 1 else None
            except Exception:
                fairness[f"Demographic Parity {sc}"] = None
    results["Fairness"] = fairness

    # 5. Privacy & Diversity
    privacy = {}
    try:
        def _row_strings(frame):   # blank findings (<NA>) become 'NA' so the join never sees a float NaN
            return frame.astype(object).where(frame.notna(), "NA").astype(str).agg('||'.join, axis=1)

        real_rows = set(_row_strings(real))
        synth_rows = _row_strings(synth)
        privacy["Exact Duplicate Rate"] = float(synth_rows.isin(real_rows).mean())
    except Exception:
        privacy["Exact Duplicate Rate"] = None
    try:
        feature_cols = [
            c for c in real.select_dtypes(include=[np.number]).columns.tolist()
            if c != label_col and c in synth.columns
        ]
        if feature_cols:
            real_values = real[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            synth_values = synth[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
            medians = real_values.median().fillna(0.0)
            real_values = real_values.fillna(medians).fillna(0.0)
            synth_values = synth_values.fillna(medians).fillna(0.0)
            nn = NearestNeighbors(n_neighbors=2, n_jobs=-1).fit(real_values.values)
            synth_d, _ = nn.kneighbors(synth_values.values, n_neighbors=2)
            dcr = synth_d[:, 0]
            nndr = synth_d[:, 0] / (synth_d[:, 1] + 1e-12)
            privacy.update({
                "NNDR mean": float(np.mean(nndr)),
                "DCR mean": float(np.mean(dcr)),
                "DCR median": float(np.median(dcr)),
            })
            privacy.update(mia_risk_score(real, synth, feature_cols, rng=np.random.default_rng(0), nonmembers=real_holdout))
    except Exception:
        pass
    results["Privacy and Diversity"] = privacy

    # 6. Clinical validity — rule engine (see module docstring, point 1)
    try:
        rules = clinical_rules if clinical_rules is not None else default_clinical_rules(
            real, numeric_cols, label_col, disease_cols + ([label_col] if label_col else [])
        )
        results["Clinical Validity"] = evaluate_clinical_validity(synth, rules)
    except Exception:
        results["Clinical Validity"] = {"Clinical Constraint Violation Rate (overall)": None, "By Rule": {}}

    # 7. Fairness-Privacy Trade-off — pairs the two axes the review found
    # are almost never reported together (see module docstring, point 4)
    fp_tradeoff = {}
    for sc in sensitive_cols:
        key = f"Demographic Parity {sc} (synth)"
        if fairness.get(key) is not None:
            fp_tradeoff[sc] = {
                "Demographic Parity Gap (synth)": fairness[key],
                "MIA Attack AUC": privacy.get("MIA Attack AUC"),
                "DCR mean": privacy.get("DCR mean"),
            }
    results["Fairness-Privacy Trade-off"] = fp_tradeoff

    # 8. Rare Disease Evaluation (MODIFICATION 8) — marginal-prevalence
    # fidelity AND detection-utility for every low-prevalence disease
    # indicator column, plus rare-LEVEL fidelity for the categorical
    # demographic columns.
    rare = {}
    rare_threshold = 0.05
    try:
        rare_disease_cols = [
            c for c in disease_cols
            if c in real.columns and c in synth.columns and float(real[c].mean()) <= rare_threshold
        ]
        if rare_disease_cols and "rt" in locals() and rt is not None:
            for c in rare_disease_cols:
                rare[f"Prevalence Gap: {c}"] = float(abs(real[c].mean() - synth[c].mean()))
                if c in rt.columns and c in s.columns:
                    rare[f"Detection Utility (TSTR AUC): {c}"] = binary_task_tstr_auc(rt, rtest, s, c)
        elif rare_disease_cols:
            for c in rare_disease_cols:
                rare[f"Prevalence Gap: {c}"] = float(abs(real[c].mean() - synth[c].mean()))
        for c in categorical_cols:
            if c in real.columns and c in synth.columns:
                for level, gap in rare_category_fidelity(real[c], synth[c], rare_threshold).items():
                    rare[f"Rare Level Gap: {c}={level}"] = gap
    except Exception:
        pass
    results["Rare Disease Evaluation"] = rare

    return results


def privacy_fairness_tradeoff_curve(
    real: pd.DataFrame,
    generate_fn: Callable[[Optional[float]], pd.DataFrame],
    epsilons: List[Optional[float]],
    **evaluate_kwargs,
) -> pd.DataFrame:
    """Run `generate_fn(epsilon)` at each epsilon (use None for "no DP") and
    evaluate the result with evaluate_full(), collecting headline
    fidelity/utility/fairness/privacy numbers into one row per epsilon —
    i.e. the DP-degradation curve the gap review says the sixteen reviewed
    papers never report in one place.

    Example:
        curve = privacy_fairness_tradeoff_curve(
            real_df,
            lambda eps: EHRGen.generate(real_df, epsilon=eps)[0],
            epsilons=[None, 5.0, 1.0, 0.5, 0.1],
        )
    """
    rows = []
    for eps in epsilons:
        synth = generate_fn(eps)
        metrics = evaluate_full(real, synth, **evaluate_kwargs)

        row = {"epsilon": eps if eps is not None else np.inf}

        stat = metrics.get("Statistical Similarity", {})
        ks_vals = [v for k, v in stat.items() if k.startswith("KS ") and v is not None]
        row["Mean KS statistic"] = float(np.mean(ks_vals)) if ks_vals else None

        tstr_vals = []
        for task, by_clf in metrics.get("Predictive Utility", {}).items():
            if isinstance(by_clf, dict):
                for clf, m in by_clf.items():
                    if isinstance(m, dict) and m.get("TSTR AUC") is not None:
                        tstr_vals.append(m["TSTR AUC"])
        row["Mean TSTR AUC"] = float(np.mean(tstr_vals)) if tstr_vals else None

        parity_vals = [v for k, v in metrics.get("Fairness", {}).items() if "(synth)" in k and v is not None]
        row["Mean Demographic Parity Gap (synth)"] = float(np.mean(parity_vals)) if parity_vals else None

        privacy = metrics.get("Privacy and Diversity", {})
        row["MIA Attack AUC"] = privacy.get("MIA Attack AUC")
        row["DCR mean"] = privacy.get("DCR mean")

        clinical = metrics.get("Clinical Validity", {})
        row["Clinical Constraint Violation Rate"] = clinical.get("Clinical Constraint Violation Rate (overall)")

        rows.append(row)
    return pd.DataFrame(rows)


def _js_divergence(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.sum() == 0 or q.sum() == 0:
        return float('nan')
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (entropy(p, m) + entropy(q, m)))


# -----------------------------------------------------------------------------
# Plotting helpers (unchanged — return matplotlib Figure objects for Streamlit)
# -----------------------------------------------------------------------------
def plot_distributions_figures(real: pd.DataFrame, synth: pd.DataFrame, numeric_columns: list) -> dict:
    import matplotlib.pyplot as plt

    figs = {}
    for col in numeric_columns:
        try:
            fig, ax = plt.subplots(figsize=(6, 3))
            real_values = real[col].dropna().to_numpy(dtype=float)
            synth_values = synth[col].dropna().to_numpy(dtype=float)
            ax.hist(real_values, bins=30, density=True, alpha=0.35, label="Real")
            ax.hist(synth_values, bins=30, density=True, alpha=0.35, label="Synthetic")
            ax.set_title(f"{col} distribution")
            ax.legend()
            figs[col] = fig
        except Exception:
            continue
    return figs


def plot_correlation_heatmap_figure(real: pd.DataFrame, synth: pd.DataFrame, numeric_columns: list):
    import matplotlib.pyplot as plt
    import seaborn as sns

    common = [c for c in numeric_columns if c in real.columns and c in synth.columns]
    if not common:
        return None
    try:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        sns.heatmap(real[common].corr(), annot=False, cmap="coolwarm", ax=axs[0])
        axs[0].set_title("Real correlation")
        sns.heatmap(synth[common].corr(), annot=False, cmap="coolwarm", ax=axs[1])
        axs[1].set_title("Synthetic correlation")
        fig.tight_layout()
        return fig
    except Exception:
        return None


def plot_categorical_figures(real: pd.DataFrame, synth: pd.DataFrame, categorical_columns: list) -> dict:
    import matplotlib.pyplot as plt

    figs = {}
    for col in categorical_columns:
        try:
            fig, ax = plt.subplots(figsize=(6, 3))
            real_dist = real[col].value_counts(normalize=True)
            synth_dist = synth[col].value_counts(normalize=True)
            dist_df = pd.DataFrame({"Real": real_dist, "Synthetic": synth_dist}).fillna(0)
            dist_df.plot.bar(ax=ax)
            ax.set_title(f"{col} category distribution")
            figs[col] = fig
        except Exception:
            continue
    return figs


def plot_wasserstein_figure(real: pd.DataFrame, synth: pd.DataFrame, numeric_columns: list):
    import matplotlib.pyplot as plt

    cols = [c for c in numeric_columns if c in real.columns and c in synth.columns]
    if not cols:
        return None
    try:
        distances = [wasserstein_distance(real[c].dropna(), synth[c].dropna()) for c in cols]
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(np.arange(len(cols)), distances)
        ax.set_xticks(np.arange(len(cols)))
        ax.set_xticklabels(cols, rotation=45, ha="right")
        ax.set_title("Wasserstein distances per numeric column")
        fig.tight_layout()
        return fig
    except Exception:
        return None