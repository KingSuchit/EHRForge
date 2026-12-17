"""
Comprehensive evaluation suite for synthetic EHR generation (EHRGen).

Computes every metric described in the paper's "Evaluation Metrics" subsection,
across eight categories:
    1. Statistical Similarity   -> KS Test, Chi-Square Test, Entropy Difference,
                                   Jensen-Shannon Divergence
    2. Structural Fidelity      -> Dimension-wise Distribution (Wasserstein),
                                   Column-wise Correlation, Latent Cluster Analysis,
                                   Medical Concept Abundance (Manhattan Distance),
                                   Correlation Matrix Distance, C2ST, MMD
    3. Predictive Utility       -> TSTR, TRTS, Feature Selection Consistency
                                   (has_chronic_issue, classification) AND
                                   TSTR/TRTS R2/MAE/RMSE (stay_los, regression)
                                   -- EHRGen's two predictive-utility labels.
    4. Failure / Time-to-Event  -> Restricted Mean Survival Time (RMST),
       Modelling                  Log-rank test, TSTR/TRTS Concordance Index
                                   (C-index) -- stay_los treated as a
                                   time-to-discharge ("failure") outcome.
    5. Fairness Evaluation      -> Demographic Parity, Demographic Parity
                                   Preservation Error, Subgroup TSTR Utility,
                                   Equalized Odds Difference
    6. Privacy and Diversity    -> NNDR, Membership Inference Score,
                                   Exact Duplicate Rate, DCR, Near-Duplicate Rate
    7. Clinical Validity        -> Clinical Constraint Violation Rate
    8. Rare Disease Evaluation  -> Rare Disease Prevalence MAE/Gap, Rare
                                   Disease Detection Utility (TSTR AUC),
                                   Rare (Categorical) Level Fidelity

Metric names in this script are kept IDENTICAL (verbatim strings) to the
subsection/table headers in the LaTeX manuscript, so results can be dropped
straight into the results tables without a renaming pass.

This version merges in the diagnostic plotting routines from the earlier
Evaluate_EHR.py script (numeric-distribution KDEs, correlation heatmaps,
categorical bar charts, Wasserstein-distance bar charts, and a new
Kaplan-Meier survival-curve overlay for stay_los), so a single run now
produces both the full metrics tables (long + wide CSV) AND a per-file set
of PNG plots under `plots/`.

MODIFICATIONS (Train.csv adaptation + dual-label predictive utility +
failure/rare-disease evaluation, 25 Sep 2026):
  - Retargeted at Train.csv (adds stay_los, drops the subject_id/hadm_id/
    stay_id/study_id identifier columns from the evaluated schema).
  - Categories 3 and 4 are new: `stay_los` (length of stay) is EHRGen's
    second predictive-utility label, evaluated as both a regression target
    (R2/MAE/RMSE) and a time-to-event/"failure" outcome (RMST, log-rank,
    concordance index), alongside the existing binary `has_chronic_issue`
    classification label.
  - Category 8 is new/expanded: the old single "Rare Disease Prevalence
    MAE" number is kept, plus a per-disease prevalence gap, a per-rare-
    disease TSTR detection-AUC (does synthetic data still let a model pick
    out a rare condition, not just match its marginal rate?), and rare-
    LEVEL fidelity for the demographic categorical columns.
  - `load_and_filter` now collapses the CheXpert-style finding columns'
    NaN (not mentioned) / -1 (uncertain) values to 0 (not-present) so real
    and synthetic tables are compared on the same binary encoding that
    EHRGen.py's generator is fit on and always outputs (previously the raw
    4-level real column vs. the 2-level synthetic column would have been
    compared directly, which -- for a dataset with this NaN/-1 encoding --
    inflates every disease-column similarity/abundance metric).
  - Reuses the new failure-modelling/regression-utility/rare-subgroup
    helpers added to utils.py rather than re-implementing them here.

MODIFICATION (28 Sep 2026): EHRGen.py now generates the 14 finding columns
as whole-number values in {-1, 0, 1} PLUS blank ("not mentioned"), matching
Train.csv, instead of collapsing them to 0/1. All pre-existing metrics are
left exactly as before (they still compare the collapsed 0/1 encoding, so
numbers stay comparable with earlier runs). Added on top, computed on the
UNcollapsed findings: "Finding State Fidelity (Manhattan, NaN/-1/0/1)",
"Finding Mention Rate Gap", and a "Finding Value Violation Rate" (values
outside {-1,0,1} or non-whole numbers) under Clinical Validity.

Expected folder structure
--------------------------
    real_data_path   = "Train.csv"
    generated_folder  = "generated"
    generated/*.csv   (one or more synthetic datasets to benchmark)

Output
------
    synthetic_data_full_evaluation.csv   -- long/tidy format:
        columns = ["Synthetic File", "Category", "Metric", "Detail", "Value"]
    synthetic_data_full_evaluation_wide.csv -- wide format (one row per file)

Notes on Differential Privacy
------------------------------
Formal (epsilon, delta) DP guarantees CANNOT be recovered from generated CSVs
alone -- they must be reported by the DP mechanism itself (e.g., EHRGen-DP,
DP-CTGAN, PATE-GAN) at generation time. This script instead reports the
empirical privacy-risk metrics (NNDR, DCR, Membership Inference Score, Exact
Duplicate Rate, Near-Duplicate Rate) that approximate privacy leakage from the
released data.
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
import os
import warnings
from glob import glob
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless-safe backend for figure generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import jensenshannon
from scipy.stats import chi2_contingency, ks_2samp, pearsonr, wasserstein_distance
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import S, collapse_series   # dataset schema (EHR_SCHEMA env var; default mimic_cxr)
from utils import (
    binary_task_tstr_auc,
    concordance_index,
    km_survival_curve,
    logrank_test_two_sample,
    rare_category_fidelity,
    regression_tstr_trts,
    restricted_mean_survival_time,
)

warnings.filterwarnings("ignore")

# =============================================================================
# Configuration -- edit these for your dataset
# =============================================================================

generated_folder = "generated"
real_data_path = S.default_data
output_path_long = "synthetic_data_full_evaluation_value.csv"
output_path_wide = "synthetic_data_full_evaluation_wide_value.csv"
plots_dir = "plots_new"
random_state = 42
N_CLUSTERS = 5
TOP_K_FEATURES = 10
RARE_DISEASE_PREVALENCE_THRESHOLD = 0.05

# Numeric columns used for the diagnostic plots (KDE / correlation heatmap /
# Wasserstein bar chart). Kept separate from `selected_columns` /
# `categorical_columns` below since plotting only needs the continuous fields.
# stay_los is plotted separately (log-scaled KDE + its own KM survival-curve
# overlay) since it is right-skewed and on a very different scale.
numeric_plot_columns = list(S.plot_numeric)

os.makedirs(plots_dir, exist_ok=True)

# Train.csv columns NOT evaluated: subject_id/hadm_id/stay_id/study_id are
# row/patient/study identifiers, not clinical attributes -- EHRGen.py never
# synthesizes them (see its ID_COLS), so they are excluded here too.
if S.name == "mimic_cxr":
    selected_columns = [
        "stay_los", "anchor_age", "anchor_year", "icd_code_count", "lab_count", "has_chronic_issue", "abnormal_lab_flags",
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
        "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
        "Pneumothorax", "Support Devices", "race", "admission_type", "admission_location", "insurance",
        "marital_status", "gender",
    ]
    disease_columns = [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
        "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
        "Pneumothorax", "Support Devices",
    ]
else:  # every other schema: numerics, label, categoricals (incl. derived), then findings
    disease_columns = list(S.finding_cols)
    selected_columns = list(S.numeric_cols) + [S.label_col] + list(S.categorical_cols) + list(S.derived_cols) + disease_columns

categorical_columns = list(S.categorical_cols) + ([c for c in S.derived_cols] if S.name != "mimic_cxr" else [])
label_column = S.label_col
# Second predictive-utility label: a continuous length-of-stay outcome, evaluated separately (regression +
# failure/time-to-event) since it doesn't fit the binary classification framework `label_column` uses.
secondary_label_column = S.los_col
sensitive_columns = list(S.sensitive_cols)


# =============================================================================
# Small container for tidy results
# =============================================================================

class ResultCollector:
    """Accumulates (Category, Metric, Detail, Value) rows for one synthetic file."""

    def __init__(self, synthetic_name: str):
        self.synthetic_name = synthetic_name
        self.rows: List[Dict] = []

    def add(self, category: str, metric: str, value, detail: str = ""):
        self.rows.append(
            {
                "Synthetic File": self.synthetic_name,
                "Category": category,
                "Metric": metric,
                "Detail": detail,
                "Value": value,
            }
        )

    def add_many(self, category: str, metric: str, mapping: Dict[str, float]):
        for detail, value in mapping.items():
            self.add(category, metric, value, detail=detail)


# =============================================================================
# Preprocessing helpers
# =============================================================================

FINDING_STATES = [None, -1, 0, 1]  # None = blank / "not mentioned"


def collapse_findings(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse NaN (not mentioned) and -1 (uncertain) to 0 so every existing
    metric compares real and synthetic on the same binary 0/1 encoding
    (unchanged behaviour of the original load_and_filter)."""
    df = df.copy()
    for c in disease_columns:
        if c in df.columns:
            df[c] = collapse_series(df[c], S.collapse)
    return df


def load_and_filter(path: str, collapse: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in selected_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")
    df = df[selected_columns].copy()

    # Train.csv's chest-X-ray finding columns carry NaN (not mentioned) /
    # -1 (uncertain) / 0 (negative) / 1 (positive), and EHRGen.py now
    # generates all four states. collapse=True (default) keeps the original
    # behaviour for the existing metrics; collapse=False returns the raw
    # findings for the state-level metrics below.
    return collapse_findings(df) if collapse else df


# -- finding-state metrics (computed on UNcollapsed findings) -----------------
def finding_state_fidelity(real_full: pd.DataFrame, synth_full: pd.DataFrame) -> Dict[str, float]:
    """L1 (Manhattan) distance between the 4-state distributions
    {not mentioned, -1, 0, 1} of every finding column. Range [0, 2]; lower is
    better. Unlike the collapsed Medical Concept Abundance metric this sees
    the uncertain and not-mentioned states."""

    def dist(s: pd.Series) -> np.ndarray:
        v = pd.to_numeric(s, errors="coerce")
        n = max(len(v), 1)
        return np.array([v.isna().sum() / n] + [(v == k).sum() / n for k in FINDING_STATES[1:]])

    return {c: float(np.abs(dist(real_full[c]) - dist(synth_full[c])).sum()) for c in disease_columns}


def finding_mention_rate_gap(real_full: pd.DataFrame, synth_full: pd.DataFrame) -> Dict[str, float]:
    """|P(mentioned)_real - P(mentioned)_synthetic| per finding column."""
    return {c: float(abs(real_full[c].notna().mean() - synth_full[c].notna().mean())) for c in disease_columns}


def finding_value_violation_rate(synth_full: pd.DataFrame) -> float:
    """Share of rows with any finding that is present but not a whole number
    in {-1, 0, 1} (e.g. 0.5, 2, 1.0000001)."""
    x = synth_full[disease_columns].apply(pd.to_numeric, errors="coerce")
    bad = x.notna() & ~x.isin([-1, 0, 1])
    return float(bad.any(axis=1).mean())


def encode_align(
    real_train: pd.DataFrame, real_test: pd.DataFrame, synthetic: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(real_train[categorical_columns])
    encoded_cols = encoder.get_feature_names_out(categorical_columns)

    def transform(df: pd.DataFrame) -> pd.DataFrame:
        cat = pd.DataFrame(encoder.transform(df[categorical_columns]), columns=encoded_cols, index=df.index)
        out = pd.concat([df.drop(columns=categorical_columns), cat], axis=1)
        return out.reset_index(drop=True)

    return transform(real_train), transform(real_test), transform(synthetic)


def standardize_numeric(
    real_train: pd.DataFrame, real_test: pd.DataFrame, synthetic: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    numeric_cols = real_train.select_dtypes(include=[np.number]).columns.tolist()
    if label_column in numeric_cols:
        numeric_cols.remove(label_column)

    scaler = StandardScaler()
    real_train = real_train.copy()
    real_test = real_test.copy()
    synthetic = synthetic.copy()
    real_train[numeric_cols] = scaler.fit_transform(real_train[numeric_cols])
    real_test[numeric_cols] = scaler.transform(real_test[numeric_cols])
    synthetic[numeric_cols] = scaler.transform(synthetic[numeric_cols])
    return real_train, real_test, synthetic, numeric_cols


def features_and_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    return df.drop(columns=[label_column]), df[label_column].astype(int)


# =============================================================================
# 1. Statistical Similarity: KS Test, Chi-Square Test, Entropy Difference
# =============================================================================

def ks_test_all(real_raw: pd.DataFrame, synth_raw: pd.DataFrame, numeric_columns: List[str]) -> Dict[str, float]:
    """Kolmogorov-Smirnov D statistic per numeric column. Lower D = higher similarity."""
    out = {}
    for col in numeric_columns:
        stat, _ = ks_2samp(real_raw[col].dropna(), synth_raw[col].dropna())
        out[col] = float(stat)
    return out


def chi_square_test_all(real_raw: pd.DataFrame, synth_raw: pd.DataFrame) -> Dict[str, float]:
    """Chi-square statistic per categorical column. Lower value = closer distributional match;
    higher value = greater divergence between real and synthetic category distributions."""
    out = {}
    for col in categorical_columns:
        real_counts = real_raw[col].value_counts()
        synth_counts = synth_raw[col].value_counts()
        categories = sorted(set(real_counts.index) | set(synth_counts.index))
        contingency = np.array(
            [[real_counts.get(c, 0) for c in categories], [synth_counts.get(c, 0) for c in categories]]
        )
        # Drop categories with zero total count in both rows (degenerate columns)
        contingency = contingency[:, contingency.sum(axis=0) > 0]
        if contingency.shape[1] < 2:
            out[col] = np.nan
            continue
        chi2_stat, _, _, _ = chi2_contingency(contingency)
        out[col] = float(chi2_stat)
    return out


def entropy_difference_all(real_raw: pd.DataFrame, synth_raw: pd.DataFrame) -> Dict[str, float]:
    """|H(real) - H(synthetic)| per categorical column. Lower = better."""

    def entropy(series: pd.Series) -> float:
        probs = series.value_counts(normalize=True, dropna=False).values
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log(probs)))

    out = {}
    for col in categorical_columns:
        out[col] = abs(entropy(real_raw[col]) - entropy(synth_raw[col]))
    return out


def jsd_test_all(real_raw: pd.DataFrame, synth_raw: pd.DataFrame, numeric_columns: List[str], n_bins: int = 50) -> Dict[str, float]:
    """Jensen-Shannon Divergence per numeric column.

    FIX: the previous version called `jensenshannon(real_vals, synth_vals)`
    directly on the raw, unbinned value vectors. scipy's `jensenshannon`
    treats its two inputs AS probability distributions over their index
    positions -- it does not estimate a distribution from samples first.
    Two independently-sampled vectors have no meaningful row-to-row
    correspondence, so that call was really measuring "does row i of real
    equal row i of synthetic", not distributional similarity -- it produced
    JSD ~ 0.7-0.85 even for columns the KS test (correctly) found nearly
    identical. This version bins the POOLED real+synthetic values into a
    shared histogram, converts each side to a probability vector over
    those bins, and computes JSD between the two empirical distributions
    (bounded in [0, 1], log base 2; lower = more similar) -- the standard,
    correct way to apply JSD to continuous/count data.
    """
    out = {}
    for col in numeric_columns:
        real_vals = real_raw[col].dropna().astype(float).values
        synth_vals = synth_raw[col].dropna().astype(float).values
        if len(real_vals) == 0 or len(synth_vals) == 0:
            out[col] = np.nan
            continue
        combined = np.concatenate([real_vals, synth_vals])
        if np.isclose(combined.min(), combined.max()):
            out[col] = 0.0
            continue
        bin_edges = np.histogram_bin_edges(combined, bins=n_bins)
        p, _ = np.histogram(real_vals, bins=bin_edges)
        q, _ = np.histogram(synth_vals, bins=bin_edges)
        p, q = p.astype(float), q.astype(float)
        if p.sum() == 0 or q.sum() == 0:
            out[col] = np.nan
            continue
        out[col] = float(jensenshannon(p / p.sum(), q / q.sum(), base=2))
    return out


# =============================================================================
# 2. Structural Fidelity
# =============================================================================

def dimension_wise_wasserstein(real_raw: pd.DataFrame, synth_raw: pd.DataFrame, numeric_columns: List[str]) -> Dict[str, float]:
    from scipy.stats import wasserstein_distance

    return {col: float(wasserstein_distance(real_raw[col], synth_raw[col])) for col in numeric_columns}


def column_wise_correlation(real_enc: pd.DataFrame, synth_enc: pd.DataFrame, numeric_columns: List[str]) -> float:
    n = min(len(real_enc), len(synth_enc))
    real_sample = real_enc.sample(n=n, random_state=random_state).reset_index(drop=True)
    synth_sample = synth_enc.sample(n=n, random_state=random_state).reset_index(drop=True)
    correlations = [
        pearsonr(real_sample[col], synth_sample[col])[0]
        for col in numeric_columns
        if real_sample[col].nunique() > 1 and synth_sample[col].nunique() > 1
    ]
    return float(np.mean(correlations)) if correlations else np.nan


def medical_concept_abundance_manhattan(
    real_raw: pd.DataFrame, synth_raw: pd.DataFrame, columns: Optional[List[str]] = None
) -> Dict[str, float]:
    """L1 (Manhattan) distance between normalized category frequencies, per
    column. Defaults to the demographic `categorical_columns`; pass
    `disease_columns` to get the metric's literal namesake -- per-finding
    abundance fidelity for the actual medical concepts (CXR findings) in
    this schema, which the previous version never computed."""

    def l1(real_series: pd.Series, synth_series: pd.Series) -> float:
        p = real_series.value_counts(normalize=True, dropna=False)
        q = synth_series.value_counts(normalize=True, dropna=False)
        categories = set(p.index) | set(q.index)
        return float(sum(abs(p.get(c, 0.0) - q.get(c, 0.0)) for c in categories))

    cols = columns if columns is not None else categorical_columns
    return {col: l1(real_raw[col], synth_raw[col]) for col in cols}


def correlation_matrix_distance(real_encoded: pd.DataFrame, synth_encoded: pd.DataFrame) -> float:
    common_cols = [c for c in real_encoded.columns if c in synth_encoded.columns and c != label_column]
    real_corr = real_encoded[common_cols].corr().fillna(0.0).values
    synth_corr = synth_encoded[common_cols].corr().fillna(0.0).values
    return float(np.linalg.norm(real_corr - synth_corr, ord="fro") / max(1, len(common_cols)))


def latent_cluster_mismatch(real_encoded: pd.DataFrame, synth_encoded: pd.DataFrame, n_clusters: int = N_CLUSTERS) -> float:
    min_samples = min(len(real_encoded), len(synth_encoded), 5000)
    real_sample = real_encoded.sample(n=min_samples, random_state=random_state).drop(columns=[label_column])
    synth_sample = synth_encoded.sample(n=min_samples, random_state=random_state).drop(columns=[label_column])
    scaler = StandardScaler()
    real_scaled = scaler.fit_transform(real_sample)
    synth_scaled = scaler.transform(synth_sample)
    kmeans_real = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit(real_scaled)
    kmeans_synth = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit(synth_scaled)
    return float(np.mean(kmeans_real.labels_ != kmeans_synth.labels_))


def c2st_auc(real_encoded: pd.DataFrame, synth_encoded: pd.DataFrame) -> float:
    """Classifier Two-Sample Test. AUC near 0.5 = statistically indistinguishable."""
    n = min(len(real_encoded), len(synth_encoded), 10000)
    real_sample = real_encoded.sample(n=n, random_state=random_state).drop(columns=[label_column])
    synth_sample = synth_encoded.sample(n=n, random_state=random_state).drop(columns=[label_column])
    X = pd.concat([real_sample, synth_sample], axis=0).reset_index(drop=True)
    y = np.array([1] * n + [0] * n)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=random_state, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    return float(roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1]))


def mmd_rbf(real_encoded: pd.DataFrame, synth_encoded: pd.DataFrame, gamma: float = None) -> float:
    n = min(len(real_encoded), len(synth_encoded), 2000)
    X = real_encoded.sample(n=n, random_state=random_state).drop(columns=[label_column]).values
    Y = synth_encoded.sample(n=n, random_state=random_state).drop(columns=[label_column]).values
    if gamma is None:
        gamma = 1.0 / max(1, X.shape[1])
    Kxx = rbf_kernel(X, X, gamma=gamma)
    Kyy = rbf_kernel(Y, Y, gamma=gamma)
    Kxy = rbf_kernel(X, Y, gamma=gamma)
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


# =============================================================================
# 3. Predictive Utility: TSTR, TRTS, Feature Selection Consistency
# =============================================================================

def tstr_auc(real_test_encoded: pd.DataFrame, synth_encoded: pd.DataFrame) -> float:
    X_s, y_s = features_and_labels(synth_encoded)
    X_r, y_r = features_and_labels(real_test_encoded)
    if y_s.nunique() < 2 or y_r.nunique() < 2:
        return np.nan
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    clf.fit(X_s, y_s)
    return float(roc_auc_score(y_r, clf.predict_proba(X_r)[:, 1]))


def trts_auc(real_train_encoded: pd.DataFrame, synth_encoded: pd.DataFrame) -> float:
    X_r, y_r = features_and_labels(real_train_encoded)
    X_s, y_s = features_and_labels(synth_encoded)
    if y_r.nunique() < 2 or y_s.nunique() < 2:
        return np.nan
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    clf.fit(X_r, y_r)
    return float(roc_auc_score(y_s, clf.predict_proba(X_s)[:, 1]))


def feature_selection_consistency(
    real_train_encoded: pd.DataFrame, synth_encoded: pd.DataFrame, top_k: int = TOP_K_FEATURES
) -> float:
    """Overlap proportion of top-k mutual-information features between real and synthetic data."""
    X_r, y_r = features_and_labels(real_train_encoded)
    X_s, y_s = features_and_labels(synth_encoded)
    common_cols = [c for c in X_r.columns if c in X_s.columns]
    X_r, X_s = X_r[common_cols], X_s[common_cols]

    mi_real = mutual_info_classif(X_r, y_r, random_state=random_state)
    mi_synth = mutual_info_classif(X_s, y_s, random_state=random_state)

    k = min(top_k, len(common_cols))
    top_real = set(np.array(common_cols)[np.argsort(mi_real)[::-1][:k]])
    top_synth = set(np.array(common_cols)[np.argsort(mi_synth)[::-1][:k]])
    return float(len(top_real & top_synth) / k)


# =============================================================================
# 4. Fairness Evaluation
# =============================================================================

def demographic_parity_gap(raw_df: pd.DataFrame, sensitive_col: str) -> float:
    rates = raw_df.groupby(sensitive_col)[label_column].mean()
    return float(rates.max() - rates.min()) if len(rates) > 1 else np.nan


def subgroup_tstr_utility(
    real_test_raw: pd.DataFrame, real_test_encoded: pd.DataFrame, synth_encoded: pd.DataFrame, sensitive_col: str
) -> Tuple[float, float]:
    X_s, y_s = features_and_labels(synth_encoded)
    if y_s.nunique() < 2:
        return np.nan, np.nan
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    clf.fit(X_s, y_s)

    aucs = []
    for group, idx in real_test_raw.groupby(sensitive_col).groups.items():
        group_idx = list(idx)
        y_g = real_test_encoded.loc[group_idx, label_column].astype(int)
        if y_g.nunique() < 2 or len(y_g) < 20:
            continue
        X_g = real_test_encoded.loc[group_idx].drop(columns=[label_column])
        aucs.append(roc_auc_score(y_g, clf.predict_proba(X_g)[:, 1]))
    if not aucs:
        return np.nan, np.nan
    return float(np.min(aucs)), float(np.max(aucs) - np.min(aucs))


def equalized_odds_from_synthetic_model(
    real_test_raw: pd.DataFrame, real_test_encoded: pd.DataFrame, synth_encoded: pd.DataFrame, sensitive_col: str
) -> Tuple[float, float]:
    X_s, y_s = features_and_labels(synth_encoded)
    if y_s.nunique() < 2:
        return np.nan, np.nan
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    clf.fit(X_s, y_s)
    y_prob = clf.predict_proba(real_test_encoded.drop(columns=[label_column]))[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    y_true = real_test_encoded[label_column].astype(int).values

    tprs, fprs = [], []
    for group, idx in real_test_raw.groupby(sensitive_col).groups.items():
        group_idx = np.array(list(idx))
        if len(group_idx) < 20:
            continue
        yt, yp = y_true[group_idx], y_pred[group_idx]
        if len(np.unique(yt)) < 2:
            continue
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        tprs.append(tp / (tp + fn + 1e-12))
        fprs.append(fp / (fp + tn + 1e-12))
    if not tprs:
        return np.nan, np.nan
    eo_opp = float(np.max(tprs) - np.min(tprs))
    eo_odds = float(max(eo_opp, np.max(fprs) - np.min(fprs)))
    return eo_opp, eo_odds


# =============================================================================
# 5. Privacy and Diversity
# =============================================================================

def exact_duplicate_rate(real_raw: pd.DataFrame, synth_raw: pd.DataFrame) -> float:
    real_rows = set(real_raw.astype(str).agg("||".join, axis=1))
    synth_rows = synth_raw.astype(str).agg("||".join, axis=1)
    return float(synth_rows.isin(real_rows).mean())


def nearest_neighbor_privacy(
    real_train_encoded: pd.DataFrame, real_test_encoded: pd.DataFrame, synth_encoded: pd.DataFrame
) -> Dict[str, float]:
    feature_cols = [c for c in real_train_encoded.columns if c != label_column]
    train_X = real_train_encoded[feature_cols].values
    test_X = real_test_encoded[feature_cols].values
    synth_X = synth_encoded[feature_cols].values

    nn2 = NearestNeighbors(n_neighbors=2, metric="euclidean", n_jobs=-1).fit(train_X)
    synth_dists, _ = nn2.kneighbors(synth_X, n_neighbors=2)
    test_dists, _ = nn2.kneighbors(test_X, n_neighbors=2)

    dcr_synth = synth_dists[:, 0]
    dcr_test = test_dists[:, 0]
    nndr = synth_dists[:, 0] / (synth_dists[:, 1] + 1e-12)

    threshold_1pct = np.percentile(dcr_test, 1)
    threshold_5pct = np.percentile(dcr_test, 5)

    return {
        "NNDR mean": float(np.mean(nndr)),
        "NNDR median": float(np.median(nndr)),
        "DCR mean": float(np.mean(dcr_synth)),
        "DCR median": float(np.median(dcr_synth)),
        "DCR 5th percentile": float(np.percentile(dcr_synth, 5)),
        "Near-Duplicate Rate (1st pct threshold)": float(np.mean(dcr_synth <= threshold_1pct)),
        "Near-Duplicate Rate (5th pct threshold)": float(np.mean(dcr_synth <= threshold_5pct)),
    }


def membership_inference_attack(
    real_train_encoded: pd.DataFrame, real_test_encoded: pd.DataFrame, synth_encoded: pd.DataFrame
) -> Dict[str, float]:
    feature_cols = [c for c in real_train_encoded.columns if c != label_column]
    train = real_train_encoded[feature_cols]
    test = real_test_encoded[feature_cols]
    n = min(len(train), len(test))
    train = train.sample(n=n, random_state=random_state)
    test = test.sample(n=n, random_state=random_state)

    X = pd.concat([train, test], axis=0).reset_index(drop=True)
    y = np.array([1] * n + [0] * n)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=random_state, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    attack_auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])

    synth_scores = clf.predict_proba(synth_encoded[feature_cols])[:, 1]
    train_scores = clf.predict_proba(train)[:, 1]
    test_scores = clf.predict_proba(test)[:, 1]
    return {
        "Attack Classifier AUC": float(attack_auc),
        "Synthetic Mean Score": float(np.mean(synth_scores)),
        "Train Mean Score": float(np.mean(train_scores)),
        "Test Mean Score": float(np.mean(test_scores)),
        "Synthetic-Train Gap": float(abs(np.mean(synth_scores) - np.mean(train_scores))),
        "Synthetic-Test Gap": float(abs(np.mean(synth_scores) - np.mean(test_scores))),
    }


# =============================================================================
# 6. Clinical Validity
# =============================================================================

def clinical_validity(raw_df: pd.DataFrame) -> Dict[str, float]:
    if S.name != "mimic_cxr":       # schema-defined rule battery (see schema.py); needs UNcollapsed findings
        from utils import ClinicalRule, evaluate_clinical_validity
        rep = evaluate_clinical_validity(raw_df, S.rule_factory(disease_columns, ClinicalRule))
        out = {f"{k} Violation Rate": v for k, v in rep["By Rule"].items()}
        out["Overall Violation Rate"] = rep["Clinical Constraint Violation Rate (overall)"]
        return out
    age_bad = ~raw_df["anchor_age"].between(0, 120)
    lab_bad = raw_df["abnormal_lab_flags"] > raw_df["lab_count"]
    binary_cols = disease_columns + [label_column]
    binary_bad = pd.Series(False, index=raw_df.index)
    for col in binary_cols:
        binary_bad |= ~raw_df[col].dropna().isin([0, 1]).reindex(raw_df.index, fill_value=False)
    any_bad = age_bad | lab_bad | binary_bad
    return {
        "Age Violation Rate": float(age_bad.mean()),
        "Lab Flag Violation Rate": float(lab_bad.mean()),
        "Binary Indicator Violation Rate": float(binary_bad.mean()),
        "Overall Violation Rate": float(any_bad.mean()),
    }


def rare_disease_prevalence_mae(
    real_raw: pd.DataFrame, synth_raw: pd.DataFrame, prevalence_threshold: float = RARE_DISEASE_PREVALENCE_THRESHOLD
) -> float:
    real_prev = real_raw[disease_columns].mean()
    synth_prev = synth_raw[disease_columns].mean()
    rare_cols = real_prev[real_prev <= prevalence_threshold].index.tolist()
    if not rare_cols:
        return np.nan
    return float(np.mean(np.abs(real_prev[rare_cols] - synth_prev[rare_cols])))


def rare_disease_columns(real_raw: pd.DataFrame, prevalence_threshold: float = RARE_DISEASE_PREVALENCE_THRESHOLD) -> List[str]:
    """Disease columns whose REAL prevalence is at or below the rare-disease
    threshold -- the set both `rare_disease_prevalence_mae` and the new
    per-disease Rare Disease Evaluation block operate on."""
    real_prev = real_raw[disease_columns].mean()
    return real_prev[real_prev <= prevalence_threshold].index.tolist()


def with_raw_target(enc_df: pd.DataFrame, raw_df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Swap a standardized/encoded column back to its RAW value from the
    matching raw dataframe. `standardize_numeric` z-scores every numeric
    column it sees (all continuous features AND the 0/1 disease flags AND
    stay_los), which is fine for model INPUTS but wrong for a REGRESSION OR
    CLASSIFICATION TARGET -- MAE/RMSE need real days, and a binary AUC
    target needs real 0/1, not a z-score. Used before treating `stay_los`
    or a disease column as an outcome rather than a feature."""
    out = enc_df.copy()
    out[col] = raw_df[col].values
    return out


# =============================================================================
# Diagnostic plots (merged in from Evaluate_EHR.py)
# =============================================================================
# These reproduce the four figure types from the original lightweight script:
#   - KDE overlay per numeric column (real vs synthetic)
#   - Side-by-side Pearson correlation heatmaps
#   - Bar chart of category frequencies per categorical column
#   - Bar chart of per-column Wasserstein distances
# All are computed on standardized numeric columns (fit on real data) so that
# distributions from different files remain visually comparable.

def _standardize_for_plotting(
    real_raw: pd.DataFrame, synth_raw: pd.DataFrame, numeric_columns: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    scaler = StandardScaler()
    real_scaled = real_raw.copy()
    synth_scaled = synth_raw.copy()
    real_scaled[numeric_columns] = scaler.fit_transform(real_raw[numeric_columns])
    synth_scaled[numeric_columns] = scaler.transform(synth_raw[numeric_columns])
    return real_scaled, synth_scaled


def plot_distributions(real: pd.DataFrame, synthetic: pd.DataFrame, filename: str, numeric_columns: List[str]) -> None:
    for col in numeric_columns:
        plt.figure(figsize=(6, 4))
        sns.kdeplot(real[col], label="Real", fill=True)
        sns.kdeplot(synthetic[col], label="Synthetic", fill=True)
        plt.title(f"{col} Distribution - {filename}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"distribution_{col}_{filename}.png"))
        plt.close()


def plot_correlation_heatmaps(real: pd.DataFrame, synthetic: pd.DataFrame, filename: str, numeric_columns: List[str]) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(real[numeric_columns].corr(), annot=True, cmap="coolwarm", ax=axs[0])
    axs[0].set_title("Real Correlation")
    sns.heatmap(synthetic[numeric_columns].corr(), annot=True, cmap="coolwarm", ax=axs[1])
    axs[1].set_title("Synthetic Correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f"correlation_{filename}.png"))
    plt.close()


def plot_categorical_distributions(real: pd.DataFrame, synthetic: pd.DataFrame, filename: str) -> None:
    for col in categorical_columns:
        plt.figure(figsize=(8, 4))
        real_dist = real[col].value_counts(normalize=True)
        synth_dist = synthetic[col].value_counts(normalize=True)
        dist_df = pd.DataFrame({"Real": real_dist, "Synthetic": synth_dist}).fillna(0)
        dist_df.plot.bar(alpha=0.7)
        plt.title(f"{col} Category Distribution - {filename}")
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"category_{col}_{filename}.png"))
        plt.close()


def plot_wasserstein_bar(real: pd.DataFrame, synthetic: pd.DataFrame, filename: str, numeric_columns: List[str]) -> None:
    distances = [wasserstein_distance(real[c], synthetic[c]) for c in numeric_columns]
    plt.figure(figsize=(8, 4))
    sns.barplot(x=numeric_columns, y=distances)
    plt.title(f"Wasserstein Distances - {filename}")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f"wasserstein_{filename}.png"))
    plt.close()


def plot_km_survival_curve(real_raw: pd.DataFrame, synth_raw: pd.DataFrame, filename: str, col: str = secondary_label_column) -> None:
    """Kaplan-Meier overlay for `stay_los` (real vs synthetic) -- the visual
    complement to the new Failure / Time-to-Event Modelling metrics
    (RMST, log-rank test). Treats every row as an observed discharge
    event (no censoring in this static extract)."""
    t_real, s_real = km_survival_curve(real_raw[col].dropna().values)
    t_synth, s_synth = km_survival_curve(synth_raw[col].dropna().values)
    plt.figure(figsize=(8, 5))
    plt.step(t_real, s_real, where="post", label="Real")
    plt.step(t_synth, s_synth, where="post", label="Synthetic")
    plt.xlabel(f"{col} ({S.los_unit})")
    plt.ylabel("Survival probability (fraction not yet discharged)")
    plt.title(f"Kaplan-Meier: {col} - {filename}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f"km_survival_{col}_{filename}.png"))
    plt.close()


def generate_diagnostic_plots(real_raw: pd.DataFrame, synth_raw: pd.DataFrame, filename: str) -> None:
    """Runs the full original Evaluate_EHR.py plot suite for one synthetic file."""
    real_scaled, synth_scaled = _standardize_for_plotting(real_raw, synth_raw, numeric_plot_columns)
    plot_distributions(real_scaled, synth_scaled, filename, numeric_plot_columns)
    plot_correlation_heatmaps(real_scaled, synth_scaled, filename, numeric_plot_columns)
    plot_categorical_distributions(real_raw, synth_raw, filename)
    plot_wasserstein_bar(real_raw, synth_raw, filename, numeric_plot_columns)
    plot_km_survival_curve(real_raw, synth_raw, filename)


# =============================================================================
# Main per-file evaluator
# =============================================================================

def evaluate_one(
    real_raw: pd.DataFrame,
    synth_raw: pd.DataFrame,
    synthetic_name: str,
    real_full: Optional[pd.DataFrame] = None,
    synth_full: Optional[pd.DataFrame] = None,
) -> List[Dict]:
    real_train_raw, real_test_raw = train_test_split(
        real_raw, test_size=0.30, random_state=random_state, stratify=real_raw[label_column]
    )
    real_train_raw = real_train_raw.reset_index(drop=True)
    real_test_raw = real_test_raw.reset_index(drop=True)
    synth_raw = synth_raw.reset_index(drop=True)

    real_train_enc, real_test_enc, synth_enc = encode_align(real_train_raw, real_test_raw, synth_raw)
    real_train_enc, real_test_enc, synth_enc, numeric_cols = standardize_numeric(real_train_enc, real_test_enc, synth_enc)
    raw_numeric = [c for c in real_raw.select_dtypes(include=[np.number]).columns.tolist() if c != label_column]

    R = ResultCollector(synthetic_name)

    # 1. Statistical Similarity
    R.add_many("Statistical Similarity", "Kolmogorov-Smirnov (KS) Test", ks_test_all(real_train_raw, synth_raw, raw_numeric))
    R.add_many("Statistical Similarity", "Chi-Square Test", chi_square_test_all(real_train_raw, synth_raw))
    R.add_many("Statistical Similarity", "Entropy Difference", entropy_difference_all(real_train_raw, synth_raw))
    R.add_many("Statistical Similarity", "Jensen-Shannon Divergence", jsd_test_all(real_train_raw, synth_raw, raw_numeric))

    # 2. Structural Fidelity
    R.add_many("Structural Fidelity", "Dimension-wise Distribution (Wasserstein)", dimension_wise_wasserstein(real_train_raw, synth_raw, raw_numeric))
    R.add("Structural Fidelity", "Column-wise Correlation (Pearson, mean)", column_wise_correlation(real_train_enc, synth_enc, numeric_cols))
    R.add("Structural Fidelity", "Latent Cluster Analysis (mismatch rate)", latent_cluster_mismatch(real_train_enc, synth_enc))
    R.add_many("Structural Fidelity", "Medical Concept Abundance (Manhattan Distance)", medical_concept_abundance_manhattan(real_train_raw, synth_raw, categorical_columns))
    R.add_many("Structural Fidelity", "Medical Concept Abundance (Manhattan Distance)", medical_concept_abundance_manhattan(real_train_raw, synth_raw, disease_columns))
    if real_full is not None and synth_full is not None:
        R.add_many("Structural Fidelity", "Finding State Fidelity (Manhattan, NaN/-1/0/1)", finding_state_fidelity(real_full, synth_full))
        R.add_many("Structural Fidelity", "Finding Mention Rate Gap", finding_mention_rate_gap(real_full, synth_full))
    R.add("Structural Fidelity", "Correlation Matrix Distance", correlation_matrix_distance(real_train_enc, synth_enc))
    R.add("Structural Fidelity", "Classifier Two-Sample Test (C2ST)", c2st_auc(real_train_enc, synth_enc))
    R.add("Structural Fidelity", "Maximum Mean Discrepancy (MMD)", mmd_rbf(real_train_enc, synth_enc))

    # 3. Predictive Utility -- label 1: has_chronic_issue (classification)
    R.add("Predictive Utility", "Train-on-Synthetic-Test-on-Real (TSTR)", tstr_auc(real_test_enc, synth_enc), detail=label_column)
    R.add("Predictive Utility", "Train-on-Real-Test-on-Synthetic (TRTS)", trts_auc(real_train_enc, synth_enc), detail=label_column)
    R.add("Predictive Utility", "Feature Selection Consistency", feature_selection_consistency(real_train_enc, synth_enc), detail=label_column)

    # 3b. Predictive Utility -- label 2: stay_los (regression). standardize_numeric
    # z-scored stay_los along with every other numeric column, which is fine
    # for a model INPUT but wrong for a regression TARGET (MAE/RMSE need real
    # days), so the raw column is swapped back in via with_raw_target before
    # fitting. include_concordance=True also gets us the TSTR/TRTS Concordance
    # Index reused below in Failure / Time-to-Event Modelling.
    real_train_los = with_raw_target(real_train_enc, real_train_raw, secondary_label_column)
    real_test_los = with_raw_target(real_test_enc, real_test_raw, secondary_label_column)
    synth_los = with_raw_target(synth_enc, synth_raw, secondary_label_column)
    los_utility = regression_tstr_trts(
        real_train_los, real_test_los, synth_los, target_col=secondary_label_column, include_concordance=True
    )
    for model_name, metrics in los_utility.items():
        for metric_name in ("TSTR R2", "TSTR MAE", "TSTR RMSE", "TRTS R2", "TRTS MAE", "TRTS RMSE"):
            R.add(
                "Predictive Utility",
                f"Length-of-Stay Regression Utility ({metric_name})",
                metrics.get(metric_name),
                detail=f"{secondary_label_column} [{model_name}]",
            )

    # 4. Failure / Time-to-Event Modelling -- stay_los as a time-to-discharge
    # ("failure") outcome: Kaplan-Meier curve fidelity (RMST, log-rank test)
    # plus the concordance-index utility already computed above.
    real_los_vals = real_train_raw[secondary_label_column].dropna().values
    synth_los_vals = synth_raw[secondary_label_column].dropna().values
    tau = float(real_los_vals.max()) if len(real_los_vals) else None
    rmst_real = restricted_mean_survival_time(real_los_vals, tau=tau)
    rmst_synth = restricted_mean_survival_time(synth_los_vals, tau=tau)
    chi2_stat, p_value = logrank_test_two_sample(real_los_vals, synth_los_vals, rng=np.random.default_rng(random_state))
    R.add("Failure / Time-to-Event Modelling", "Restricted Mean Survival Time (days)", rmst_real, detail="real")
    R.add("Failure / Time-to-Event Modelling", "Restricted Mean Survival Time (days)", rmst_synth, detail="synthetic")
    R.add(
        "Failure / Time-to-Event Modelling", "RMST Absolute Difference (days)",
        abs(rmst_real - rmst_synth) if np.isfinite(rmst_real) and np.isfinite(rmst_synth) else np.nan,
    )
    R.add("Failure / Time-to-Event Modelling", "Median Length of Stay (days)", float(np.median(real_los_vals)) if len(real_los_vals) else np.nan, detail="real")
    R.add("Failure / Time-to-Event Modelling", "Median Length of Stay (days)", float(np.median(synth_los_vals)) if len(synth_los_vals) else np.nan, detail="synthetic")
    R.add("Failure / Time-to-Event Modelling", "Log-rank Test (real vs. synthetic)", chi2_stat, detail="chi2 statistic")
    R.add("Failure / Time-to-Event Modelling", "Log-rank Test (real vs. synthetic)", p_value, detail="p-value")
    for model_name, metrics in los_utility.items():
        R.add("Failure / Time-to-Event Modelling", "Concordance Index (C-index)", metrics.get("TSTR Concordance"), detail=f"TSTR [{model_name}]")
        R.add("Failure / Time-to-Event Modelling", "Concordance Index (C-index)", metrics.get("TRTS Concordance"), detail=f"TRTS [{model_name}]")

    # 5. Fairness Evaluation
    for s in sensitive_columns:
        dp_real = demographic_parity_gap(real_train_raw, s)
        dp_synth = demographic_parity_gap(synth_raw, s)
        R.add("Fairness Evaluation", "Demographic Parity", dp_real, detail=f"{s} (real)")
        R.add("Fairness Evaluation", "Demographic Parity", dp_synth, detail=f"{s} (synthetic)")
        R.add("Fairness Evaluation", "Demographic Parity Preservation Error", abs(dp_real - dp_synth), detail=s)

        worst_auc, auc_gap = subgroup_tstr_utility(real_test_raw, real_test_enc, synth_enc, s)
        R.add("Fairness Evaluation", "Subgroup TSTR Utility (worst-group AUC)", worst_auc, detail=s)
        R.add("Fairness Evaluation", "Subgroup TSTR Utility (AUC gap)", auc_gap, detail=s)

        eo_opp, eo_odds = equalized_odds_from_synthetic_model(real_test_raw, real_test_enc, synth_enc, s)
        R.add("Fairness Evaluation", "Equal Opportunity Difference", eo_opp, detail=s)
        R.add("Fairness Evaluation", "Equalized Odds Difference", eo_odds, detail=s)

    # 6. Privacy and Diversity
    R.add("Privacy and Diversity", "Exact Duplicate Rate", exact_duplicate_rate(real_train_raw, synth_raw))
    R.add_many("Privacy and Diversity", "Nearest Neighbor / Distance Metrics", nearest_neighbor_privacy(real_train_enc, real_test_enc, synth_enc))
    R.add_many("Privacy and Diversity", "Membership Inference Score", membership_inference_attack(real_train_enc, real_test_enc, synth_enc))

    # 7. Clinical Validity
    R.add_many("Clinical Validity", "Clinical Constraint Violation Rate",
              clinical_validity(synth_full if (S.name != "mimic_cxr" and synth_full is not None) else synth_raw))
    if synth_full is not None:
        R.add("Clinical Validity", "Clinical Constraint Violation Rate", finding_value_violation_rate(synth_full), detail="Finding Value Violation Rate")

    # 8. Rare Disease Evaluation -- expanded beyond the old single aggregate
    # MAE number: per-rare-disease prevalence gap, a TSTR detection-AUC per
    # rare disease (does synthetic data still carry the SIGNAL needed to
    # pick out a rare condition, not just its marginal rate?), and rare-
    # LEVEL fidelity for the demographic categorical columns.
    R.add("Rare Disease Evaluation", "Rare Disease Prevalence MAE (aggregate)", rare_disease_prevalence_mae(real_train_raw, synth_raw))
    for c in rare_disease_columns(real_train_raw):
        gap = float(abs(real_train_raw[c].mean() - synth_raw[c].mean()))
        R.add("Rare Disease Evaluation", "Rare Disease Prevalence Gap", gap, detail=c)
        auc = binary_task_tstr_auc(
            with_raw_target(real_train_enc, real_train_raw, c),
            with_raw_target(real_test_enc, real_test_raw, c),
            with_raw_target(synth_enc, synth_raw, c),
            task_col=c,
        )
        R.add("Rare Disease Evaluation", "Rare Disease Detection Utility (TSTR AUC)", auc, detail=c)
    for c in categorical_columns:
        for level, gap in rare_category_fidelity(real_train_raw[c], synth_raw[c], RARE_DISEASE_PREVALENCE_THRESHOLD).items():
            R.add("Rare Disease Evaluation", "Rare Category Fidelity", gap, detail=f"{c}={level}")

    return R.rows


def main() -> None:
    real_full = load_and_filter(real_data_path, collapse=False)
    real_raw = collapse_findings(real_full)
    synthetic_files = sorted(glob(os.path.join(generated_folder, "*.csv")))
    if not synthetic_files:
        raise FileNotFoundError(f"No synthetic files found under {generated_folder}/*.csv")

    all_rows: List[Dict] = []
    for path in synthetic_files:
        print(f"Processing {path} ...")
        synth_full = load_and_filter(path, collapse=False)
        if len(synth_full) > len(real_raw):
            synth_full = synth_full.sample(n=len(real_raw), random_state=random_state).reset_index(drop=True)
        synth_raw = collapse_findings(synth_full)
        filename = os.path.basename(path)
        all_rows.extend(evaluate_one(real_raw, synth_raw, filename, real_full=real_full, synth_full=synth_full))

        try:
            generate_diagnostic_plots(real_raw, synth_raw, filename)
            print(f"  Saved diagnostic plots to {plots_dir}/ for {filename}")
        except Exception as e:
            print(f"  Warning: plot generation failed for {filename}: {e}")

    long_df = pd.DataFrame(all_rows, columns=["Synthetic File", "Category", "Metric", "Detail", "Value"])
    category_order = [
        "Statistical Similarity",
        "Structural Fidelity",
        "Predictive Utility",
        "Failure / Time-to-Event Modelling",
        "Fairness Evaluation",
        "Privacy and Diversity",
        "Clinical Validity",
        "Rare Disease Evaluation",
    ]
    long_df["Category"] = pd.Categorical(long_df["Category"], categories=category_order, ordered=True)
    long_df = long_df.sort_values(["Synthetic File", "Category", "Metric", "Detail"]).reset_index(drop=True)
    long_df.to_csv(output_path_long, index=False)
    print(f"\nSaved tidy/long-format metrics to {output_path_long}  ({len(long_df)} rows)")

    # Wide format: one row per synthetic file, one column per (Metric, Detail) pair
    long_df["Column"] = long_df.apply(
        lambda r: r["Metric"] if not r["Detail"] else f"{r['Metric']} [{r['Detail']}]", axis=1
    )
    wide_df = long_df.pivot_table(index="Synthetic File", columns="Column", values="Value", aggfunc="first")
    wide_df.to_csv(output_path_wide)
    print(f"Saved wide-format metrics to {output_path_wide}  ({wide_df.shape[0]} rows x {wide_df.shape[1]} cols)")


if __name__ == "__main__":
    main()