"""
EHRGen.py - structured synthetic EHR generator (final, manuscript version; = v2.1 modelling code).

MODEL
-----
A context-conditioned chain over the table
    P(categoricals) . P(numerics | categoricals) . P(label | categoricals, numerics)
                    . P(findings | label, categoricals, numerics)

 1. Categoricals     empirical joint over the categorical columns (optional rare-combination pooling).
 2. Numerics         `ContextCopula`: a multi-output regression tree on the one-hot categoricals partitions the
                     table into contexts; each context keeps its own empirical quantile functions (linearly
                     interpolated for continuous columns, order statistics for integer columns) and all contexts
                     share ONE pooled within-context Gaussian copula. Numeric values are NOT copied as whole
                     records. Restores numeric <-> categorical dependence with exact marginals.
 3. Label            gradient-boosted classifier on [categoricals, rank-Gaussian numerics], cross-fitted and
                     recalibrated by a logistic stacker that also sees the categorical one-hots (keeps subgroup
                     label rates / demographic parity while the label depends on age, counts and LOS).
 4. Findings         per-finding multinomial logistic model P(state in {blank, 0, -1, 1} | label, cats, numerics);
                     co-occurrence from a calibrated two-part latent Gaussian fitted on covariate residuals; a
                     one-off logit shift / IPF bias recalibrates the marginals to the real ones.
 5. Constraints      hard clinical clipping (`apply_constraints`), before/after clinical-validity report, and the
                     same rules evaluated on the real table as a reference (`clinical_real`).
 6. Copy guard       synthetic rows equal to a real row, or duplicating another synthetic row, are redrawn.
                     This is a hygiene step, NOT a privacy guarantee.

PRIVACY
-------
* This non-DP model has no formal guarantee. `privacy_audit()` reports verbatim numeric-tuple and full-row
  matches against the real table; report it next to DCR / near-duplicate metrics.
* Formal epsilon-DP is provided only by EHRGen_DP.py: `generate(df, epsilon=...)` dispatches there.
  The v1 independent-block mechanism (use_context=False with epsilon) is NOT an epsilon-DP claim.

PROFILES   "utility" | "balanced" (default) | "private": leaf size, model capacity, rare-category pooling.
ABLATION   use_context=False reproduces the independent-block (v1) model for the ablation table.

NOTE ON VERSIONS: later experimental variants (whole numeric-tuple resampling; boosted label calibrator with
demoted small groups; minimal-perturbation duplicate repair) are intentionally NOT part of this file. Tuple
resampling copies real stays (DCR 5th pct ~ 0, near-duplicates > 0) and the others did not improve the
evaluation, so they are excluded from the reported model.
"""
import argparse
import json
import os
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeRegressor

from utils import ClinicalRule, evaluate_clinical_validity, laplace_mechanism, dp_normalize_counts
from schema import S, add_derived, collapse_series   # dataset schema (EHR_SCHEMA env var; default mimic_cxr)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

REAL_DATA_PATH = S.default_data       # override with --data
GENERATED_DIR = "generated_false"
OUT_PATH = os.path.join(GENERATED_DIR, "synthetic_data_0001.csv")

# Row/patient/study identifiers - never fitted or sampled.
ID_COLS = list(S.id_cols)

NUMERIC_COLS = list(S.numeric_cols)
LABEL_COL = S.label_col
TASK_COLS = [LABEL_COL]
BINARY_COLS = TASK_COLS + [c for c in NUMERIC_COLS if S.fixed_bounds.get(c) == (0, 1)]  # strictly 0/1 numeric flags
CATEGORICAL_COLS = list(S.categorical_cols)

# CheXpert-style finding states: 1 positive, 0 negative, -1 uncertain, blank = not mentioned.
DISEASE_VALUE_ORDER = [0, -1, 1]
_STATE_ID = {0: 1, -1: 2, 1: 3}            # class ids for the finding models (0 = blank)
_ID_STATE = {v: k for k, v in _STATE_ID.items()}

# Fidelity / utility / privacy trade-off knobs.
#   leaf_size / max_leaves : granularity of the categorical->numeric partition (smaller = more fidelity, less smoothing)
#   hgb_depth              : capacity of the label model
#   calib_C / finding_C    : inverse L2 strength of the label calibrator / finding models
#   rare_combo_min         : categorical combinations seen fewer than this many times are pooled (independent draws)
PROFILES = {
    "utility":  dict(leaf_size=40,  max_leaves=256, hgb_depth=5, calib_C=5.0, finding_C=2.0, rare_combo_min=1),
    "balanced": dict(leaf_size=100, max_leaves=128, hgb_depth=4, calib_C=5.0, finding_C=1.0, rare_combo_min=1),
    "private":  dict(leaf_size=400, max_leaves=48,  hgb_depth=3, calib_C=1.0, finding_C=0.3, rare_combo_min=5),
}
DEFAULT_PROFILE = "balanced"
MAX_COPY_REPAIR_ROUNDS = 5


# =====================================================================================
# Column detection
# =====================================================================================
def _looks_like_finding(s: pd.Series) -> bool:
    raw_nn = int(s.notna().sum())
    if raw_nn == 0:
        return True  # entirely blank finding column -> inert (v1 behaviour)
    x = pd.to_numeric(s, errors="coerce")
    if int(x.notna().sum()) < 0.99 * raw_nn:
        return False  # text / timestamp column, not a finding
    return bool(int(x.isin([-1, 0, 1]).sum()) >= 0.99 * int(x.notna().sum()))


def infer_disease_cols(df: pd.DataFrame) -> List[str]:
    if S.finding_cols:          # schema names its findings explicitly (e.g. the diabetes medications)
        return [c for c in S.finding_cols if c in df.columns]
    base = set(NUMERIC_COLS + CATEGORICAL_COLS + TASK_COLS + ID_COLS + S.derived_cols)
    return [c for c in df.columns if c not in base and _looks_like_finding(df[c])]


# =====================================================================================
# v1 building blocks (kept: used by the independent-block / DP path and for ablation)
# =====================================================================================
def fit_gaussian_copula(df, numeric_cols, epsilon=None, rng=None):
    """Rank-Gaussian copula on the numeric block (MODIFICATION 2: DP covariance via clipped scores + Laplace)."""
    n = len(df)
    z_cols, sorted_vals = [], {}
    for col in numeric_cols:
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0).values.astype(float)
        sorted_vals[col] = np.sort(vals)
        ranks = stats.rankdata(vals, method="average")
        u = np.clip((ranks - 0.5) / n, 1e-6, 1 - 1e-6)
        z_cols.append(stats.norm.ppf(u))
    Z = np.stack(z_cols, axis=1)
    if epsilon is not None and epsilon > 0:
        if rng is None:
            raise ValueError("rng is required when epsilon is set")
        z_clip = 4.0
        Zc = np.clip(Z, -z_clip, z_clip)
        cov = np.cov(Zc, rowvar=False)
        sensitivity = (2 * z_clip) ** 2 / max(n, 1)
        noise = rng.laplace(loc=0.0, scale=sensitivity / epsilon, size=cov.shape)
        cov = cov + (noise + noise.T) / 2
    else:
        cov = np.cov(Z, rowvar=False)
    return cov, sorted_vals


def sample_gaussian_copula(n_samples, cov, sorted_vals, numeric_cols, rng):
    d = len(numeric_cols)
    z = rng.multivariate_normal(mean=np.zeros(d), cov=cov + 1e-6 * np.eye(d), size=n_samples)
    u = stats.norm.cdf(z)
    data = {}
    for j, col in enumerate(numeric_cols):
        col_sorted = sorted_vals[col]
        ranks = np.clip((u[:, j] * (len(col_sorted) - 1)).round().astype(int), 0, len(col_sorted) - 1)
        data[col] = col_sorted[ranks]
    return pd.DataFrame(data)


def fit_task_conditionals(df, categorical_cols, task_cols, epsilon=None, rng=None):
    """v1: P(task=1 | categorical combo). (Used by the independent-block path only.)"""
    result: Dict[str, dict] = {}
    grouped = df.groupby(categorical_cols)
    for task in task_cols:
        global_p = float(df[task].mean())
        cond = {}
        for key, g in grouped:
            n_g = len(g)
            p = global_p if n_g < 5 else float(g[task].mean())
            if epsilon is not None and epsilon > 0:
                if rng is None:
                    raise ValueError("rng is required when epsilon is set")
                p = float(np.clip(laplace_mechanism(p, sensitivity=1.0 / max(n_g, 1), epsilon=epsilon, rng=rng), 0.0, 1.0))
            cond[tuple(key) if isinstance(key, tuple) else (key,)] = p
        result[task] = {"cond": cond, "global_p": global_p}
    return result


def sample_tasks(cat_df, categorical_cols, task_cols, task_cond, rng):
    """Vectorised (v1 looped over rows with .iloc); consumes the RNG stream identically to v1."""
    n = len(cat_df)
    keys = list(zip(*[cat_df[c].values for c in categorical_cols]))
    out = {}
    for task in task_cols:
        cond, gp = task_cond[task]["cond"], task_cond[task]["global_p"]
        p = np.fromiter((cond.get(k, gp) for k in keys), dtype=float, count=n)
        out[task] = (rng.random(n) < p).astype(int)
    return pd.DataFrame(out)


def _discretised_corr(rho, xa, pa, xb, pb):
    """Pearson correlation of two discrete variables obtained by thresholding a bivariate normal (latent corr rho)."""
    ta = np.concatenate([[-np.inf], stats.norm.ppf(np.cumsum(pa)[:-1]), [np.inf]])
    tb = np.concatenate([[-np.inf], stats.norm.ppf(np.cumsum(pb)[:-1]), [np.inf]])
    F = np.zeros((len(ta), len(tb)))
    cov = [[1.0, rho], [rho, 1.0]]
    for i in range(1, len(ta)):
        for j in range(1, len(tb)):
            if np.isinf(ta[i]) and np.isinf(tb[j]):
                F[i, j] = 1.0
            elif np.isinf(ta[i]):
                F[i, j] = stats.norm.cdf(tb[j])
            elif np.isinf(tb[j]):
                F[i, j] = stats.norm.cdf(ta[i])
            else:
                F[i, j] = stats.multivariate_normal.cdf([ta[i], tb[j]], mean=[0.0, 0.0], cov=cov)
    cell = F[1:, 1:] - F[:-1, 1:] - F[1:, :-1] + F[:-1, :-1]
    exy = float(xa @ cell @ xb)
    ea, eb = float(xa @ pa), float(xb @ pb)
    va, vb = float(((xa - ea) ** 2) @ pa), float(((xb - eb) ** 2) @ pb)
    if va <= 0 or vb <= 0:
        return 0.0
    return (exy - ea * eb) / np.sqrt(va * vb)


def _calibrate_latent_corr(observed, marginals):
    """Tetrachoric/polychoric-style calibration: latent correlation whose thresholded version matches `observed`."""
    d = observed.shape[0]
    out = np.eye(d)
    for i in range(d):
        for j in range(i + 1, d):
            xa, pa = marginals[i]
            xb, pb = marginals[j]
            target = float(observed[i, j])
            if len(xa) < 2 or len(xb) < 2 or not np.isfinite(target) or abs(target) < 1e-9:
                continue
            f = lambda r: _discretised_corr(r, xa, pa, xb, pb) - target
            lo, hi = -0.999, 0.999
            flo, fhi = f(lo), f(hi)
            if flo * fhi > 0:
                rho = lo if abs(flo) < abs(fhi) else hi
            else:
                rho = brentq(f, lo, hi, xtol=1e-3)
            out[i, j] = out[j, i] = rho
    return out


def _dp_corr(corr, n, epsilon, rng):
    noise = rng.laplace(loc=0.0, scale=(2.0 / max(n, 1)) / epsilon, size=corr.shape)
    noise = (noise + noise.T) / 2
    np.fill_diagonal(noise, 0.0)
    out = np.clip(corr + noise, -1.0, 1.0)
    np.fill_diagonal(out, 1.0)
    return out


def _nearest_corr(corr):
    """Project to a valid (PSD, unit-diagonal) correlation matrix."""
    d = corr.shape[0]
    eigvals, eigvecs = np.linalg.eigh(corr + 1e-6 * np.eye(d))
    psd = (eigvecs * np.clip(eigvals, 1e-6, None)) @ eigvecs.T
    s = np.sqrt(np.diag(psd))
    psd = psd / np.outer(s, s)
    return (psd + psd.T) / 2


def _label_marginals(df, disease_cols, lab, label_col, use_dp=False, epsilon=None, rng=None):
    """Per-label (mention probability, observed states, state probabilities) for the finding columns."""
    sub = df[df[label_col] == lab]
    if sub.empty:
        sub = df
    vals = sub[disease_cols]
    mention_p = vals.notna().mean().values.astype(float)
    states, state_p = [], []
    for c in disease_cols:
        col = vals[c].dropna()
        if col.empty:
            col = df[c].dropna()
        counts = np.array([(col == v).sum() for v in DISEASE_VALUE_ORDER], dtype=float)
        keep = counts > 0
        if not keep.any():
            st, cnt = [0], np.array([1.0])
        else:
            st = [v for v, k in zip(DISEASE_VALUE_ORDER, keep) if k]
            cnt = counts[keep]
        p = dp_normalize_counts(cnt, epsilon=epsilon, rng=rng) if (use_dp and len(cnt) > 1) else cnt / cnt.sum()
        states.append(st)
        state_p.append(np.asarray(p, dtype=float))
    return sub, mention_p, states, state_p


def _calibrated_marginals(mention_p, states, state_p):
    code_map = {v: i for i, v in enumerate(DISEASE_VALUE_ORDER)}
    mention_marg = [
        (np.array([0.0, 1.0]), np.array([1.0 - p, p])) if 0.0 < p < 1.0 else (np.array([0.0]), np.array([1.0]))
        for p in mention_p
    ]
    value_marg = [(np.array([float(code_map[v]) for v in st]), p) for st, p in zip(states, state_p)]
    return mention_marg, value_marg


def fit_disease_correlation_model(df, disease_cols, label_col, epsilon=None, rng=None):
    """v1 per-label two-part latent-Gaussian finding model (independent of cats/numerics given label)."""
    d = len(disease_cols)
    if d == 0:
        return {0: {}, 1: {}}
    if epsilon is not None and epsilon > 0 and rng is None:
        raise ValueError("rng is required when epsilon is set")
    use_dp = epsilon is not None and epsilon > 0
    code_map = {v: i for i, v in enumerate(DISEASE_VALUE_ORDER)}
    model: Dict[int, dict] = {}
    for lab in [0, 1]:
        sub, mention_p, states, state_p = _label_marginals(df, disease_cols, lab, label_col, use_dp, epsilon, rng)
        n_sub = len(sub)
        vals = sub[disease_cols]
        mask = vals.notna().astype(float)
        if d >= 2 and n_sub >= 5:
            mention_corr = mask.corr().fillna(0.0).values.copy()
            np.fill_diagonal(mention_corr, 1.0)
            codes = vals.apply(lambda s: s.map(code_map))
            value_corr = codes.corr(min_periods=30).fillna(0.0).values.copy()
            np.fill_diagonal(value_corr, 1.0)
        else:
            mention_corr, value_corr = np.eye(d), np.eye(d)
        if use_dp:
            mention_p = np.clip(laplace_mechanism(mention_p, sensitivity=1.0 / max(n_sub, 1), epsilon=epsilon, rng=rng), 1e-3, 1 - 1e-3)
            mention_corr = _dp_corr(mention_corr, n_sub, epsilon, rng)
            value_corr = _dp_corr(value_corr, n_sub, epsilon, rng)
        mention_marg, value_marg = _calibrated_marginals(mention_p, states, state_p)
        model[lab] = {
            "mention_p": mention_p,
            "mention_corr": _calibrate_latent_corr(mention_corr, mention_marg),
            "value_corr": _calibrate_latent_corr(value_corr, value_marg),
            "states": states,
            "state_p": state_p,
        }
    return model


def sample_diseases_correlated(n_samples, labels, disease_cols, disease_corr_model, rng):
    d = len(disease_cols)
    if d == 0:
        return pd.DataFrame(index=range(n_samples))
    out = np.full((n_samples, d), np.nan)
    for lab in [0, 1]:
        idx = np.where(labels == lab)[0]
        if len(idx) == 0:
            continue
        m = disease_corr_model[lab]
        zm = rng.multivariate_normal(np.zeros(d), _nearest_corr(m["mention_corr"]), size=len(idx))
        zv = rng.multivariate_normal(np.zeros(d), _nearest_corr(m["value_corr"]), size=len(idx))
        um, uv = stats.norm.cdf(zm), stats.norm.cdf(zv)
        for j in range(d):
            st = np.asarray(m["states"][j], dtype=float)
            cum = np.cumsum(m["state_p"][j])
            cum[-1] = 1.0
            pick = np.minimum(np.searchsorted(cum, uv[:, j], side="right"), len(st) - 1)
            mentioned = um[:, j] < m["mention_p"][j]
            out[idx[mentioned], j] = st[pick[mentioned]]
    return pd.DataFrame(out, columns=disease_cols).astype("Int64")


# =====================================================================================
# Categorical joint model (empirical joint; optional rare-combination pooling; DP-aware)
# =====================================================================================
class CategoricalModel:
    """Empirical joint over the categorical columns (preserves higher-order structure).
    rare_combo_min > 1 pools combinations seen fewer times than that into independent per-column draws
    (a k-anonymity-style privacy knob; not applied under DP)."""

    def fit(self, df, epsilon=None, rng=None, rare_min=1):
        cat_df = df[CATEGORICAL_COLS].astype(str)
        vc = cat_df.value_counts()
        combos = np.array(vc.index.tolist())
        counts = vc.values.astype(float)
        self.rare_mass = 0.0
        if epsilon:
            probs = dp_normalize_counts(counts, epsilon=epsilon, rng=rng)
        else:
            if rare_min > 1 and (counts >= rare_min).any():
                keep = counts >= rare_min
                self.rare_mass = float(counts[~keep].sum() / counts.sum())
                combos, counts = combos[keep], counts[keep]
            probs = counts / counts.sum()
        self.combos, self.probs = combos, probs
        self.marginals = {c: (cat_df[c].value_counts(normalize=True).index.values,
                              cat_df[c].value_counts(normalize=True).values) for c in CATEGORICAL_COLS}
        return self

    def sample(self, n, rng):
        idx = rng.choice(len(self.combos), size=n, p=self.probs)
        sampled = self.combos[idx].copy()
        if self.rare_mass > 0:
            pooled = rng.random(n) < self.rare_mass
            k = int(pooled.sum())
            for j, c in enumerate(CATEGORICAL_COLS):
                lv, pr = self.marginals[c]
                sampled[pooled, j] = rng.choice(lv, size=k, p=pr)
        return pd.DataFrame(sampled, columns=CATEGORICAL_COLS)


# v1 entry point kept for callers that import it
def sample_categoricals(df, n_samples, rng, epsilon=None):
    return CategoricalModel().fit(df, epsilon=epsilon, rng=rng).sample(n_samples, rng)


# =====================================================================================
# v2: shared feature builder
# =====================================================================================
def _rank_gauss(values: np.ndarray, sorted_ref: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Mid-rank Gaussian score of `values` w.r.t. a reference sample (equals the v1 rank transform on the reference)."""
    n = len(sorted_ref)
    lo = np.searchsorted(sorted_ref, values, side="left")
    hi = np.searchsorted(sorted_ref, values, side="right")
    return stats.norm.ppf(np.clip(0.5 * (lo + hi) / n, eps, 1 - eps))


class _Features:
    """Encoders shared by every conditional model: categorical one-hot / ordinal codes, numeric rank-Gaussian scores."""

    def fit(self, df):
        self.levels = {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL_COLS}
        self.sorted = {c: np.sort(pd.to_numeric(df[c], errors="coerce").fillna(0).values.astype(float)) for c in NUMERIC_COLS}
        return self

    def _cat_codes(self, cat_df, c):
        return pd.Categorical(cat_df[c].astype(str), categories=self.levels[c]).codes

    def codes(self, cat_df):
        return np.column_stack([self._cat_codes(cat_df, c) for c in CATEGORICAL_COLS]).astype(float)  # -1 = unseen

    def onehot(self, cat_df):
        blocks = []
        for c in CATEGORICAL_COLS:
            k = self._cat_codes(cat_df, c)
            oh = np.zeros((len(cat_df), len(self.levels[c])), dtype=np.float32)
            ok = k >= 0
            oh[np.where(ok)[0], k[ok]] = 1.0
            blocks.append(oh)
        return np.hstack(blocks)

    def scores(self, num_df):
        return np.column_stack([
            _rank_gauss(pd.to_numeric(num_df[c], errors="coerce").fillna(0).values.astype(float), self.sorted[c])
            for c in NUMERIC_COLS
        ])


# =====================================================================================
# v2 (9): context-conditioned copula for the numeric block
# =====================================================================================
class ContextCopula:
    """P(numerics | categoricals): tree leaves over the categoricals give per-leaf empirical quantile functions,
    coupled through one pooled within-leaf Gaussian copula (the numeric<->numeric dependence that remains once
    the categorical context is fixed)."""

    def __init__(self, leaf_size, max_leaves, seed):
        self.leaf_size, self.max_leaves, self.seed = leaf_size, max_leaves, seed

    def fit(self, df, feats):
        self.feats = feats
        n, d = len(df), len(NUMERIC_COLS)
        V = np.column_stack([pd.to_numeric(df[c], errors="coerce").fillna(0).values.astype(float) for c in NUMERIC_COLS])
        self.intlike = [bool(np.allclose(V[:, j], np.round(V[:, j]))) for j in range(d)]
        Z = feats.scores(df[NUMERIC_COLS])
        X = feats.onehot(df[CATEGORICAL_COLS])
        leaf_size = int(min(self.leaf_size, max(10, n // 20)))
        self.tree = DecisionTreeRegressor(min_samples_leaf=leaf_size, max_leaf_nodes=self.max_leaves,
                                          random_state=self.seed).fit(X, Z)
        leaf = self.tree.apply(X)
        self.leaf_sorted: Dict[int, np.ndarray] = {}
        Zw = np.zeros_like(Z)
        for lf in np.unique(leaf):
            idx = np.where(leaf == lf)[0]
            S = np.sort(V[idx], axis=0)
            self.leaf_sorted[int(lf)] = S
            for j in range(d):
                Zw[idx, j] = _rank_gauss(V[idx, j], S[:, j], eps=1e-4)
        cov = np.cov(Zw, rowvar=False)
        sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        corr = cov / np.outer(sd, sd)
        dead = np.diag(cov) < 1e-9
        corr[dead, :] = 0.0
        corr[:, dead] = 0.0
        np.fill_diagonal(corr, 1.0)
        self.corr = _nearest_corr(corr)
        self.n_leaves = len(self.leaf_sorted)
        return self

    def sample(self, cat_df, rng):
        n, d = len(cat_df), len(NUMERIC_COLS)
        leaf = self.tree.apply(self.feats.onehot(cat_df))
        u = stats.norm.cdf(rng.multivariate_normal(np.zeros(d), self.corr, size=n))
        out = np.empty((n, d))
        for lf in np.unique(leaf):
            idx = np.where(leaf == lf)[0]
            S = self.leaf_sorted[int(lf)]
            m = len(S)
            pos = u[idx] * (m - 1)
            lo = np.floor(pos).astype(int)
            hi = np.minimum(lo + 1, m - 1)
            frac = pos - lo
            for j in range(d):
                if self.intlike[j]:
                    out[idx, j] = S[np.clip(np.rint(pos[:, j]).astype(int), 0, m - 1), j]
                else:  # continuous column: interpolate between order statistics (no verbatim copies)
                    out[idx, j] = S[lo[:, j], j] * (1 - frac[:, j]) + S[hi[:, j], j] * frac[:, j]
        return pd.DataFrame(out, columns=NUMERIC_COLS)


# =====================================================================================
# v2 (10): feature-aware, group-calibrated label model
# =====================================================================================
def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _gbm_matrix(feats, cat_df, num_df):
    return np.hstack([feats.codes(cat_df), feats.scores(num_df)])


def fit_label_models(df, feats, cfg, seed):
    """P(task | categoricals, numerics) for each task column. Boosted trees (cross-fitted) + a logistic stacker
    that also sees the categorical one-hots, which forces the predicted rate to match the real rate inside every
    categorical level (keeps demographic parity), then the label is drawn Bernoulli(p)."""
    Xg = _gbm_matrix(feats, df[CATEGORICAL_COLS], df[NUMERIC_COLS])
    Xo = feats.onehot(df[CATEGORICAL_COLS])
    cat_mask = [len(feats.levels[c]) <= 250 for c in CATEGORICAL_COLS] + [False] * len(NUMERIC_COLS)
    models, diag = {}, {}
    for task in TASK_COLS:
        y = df[task].values.astype(int)
        if y.min() == y.max() or min(np.bincount(y, minlength=2)) < 10:
            models[task] = {"const": float(y.mean())}
            diag[task] = {"note": "constant/degenerate label - prevalence only"}
            continue
        hgb = HistGradientBoostingClassifier(
            max_depth=cfg["hgb_depth"], learning_rate=0.06, max_iter=300, l2_regularization=1.0,
            min_samples_leaf=max(20, int(len(y) * 0.002)), early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=20, categorical_features=cat_mask, random_state=seed)
        oof = cross_val_predict(hgb, Xg, y, cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                                method="predict_proba")[:, 1]
        cal = LogisticRegression(C=cfg["calib_C"], max_iter=500).fit(np.column_stack([_logit(oof), Xo]), y)
        hgb.fit(Xg, y)
        p_cal = cal.predict_proba(np.column_stack([_logit(oof), Xo]))[:, 1]
        models[task] = {"hgb": hgb, "cal": cal}
        diag[task] = {"oof_auc": round(float(roc_auc_score(y, oof)), 4),
                      "mean_p_vs_prevalence": [round(float(p_cal.mean()), 4), round(float(y.mean()), 4)]}
    return models, diag


def sample_label_models(models, feats, cat_df, num_df, rng):
    n = len(cat_df)
    Xg = _gbm_matrix(feats, cat_df, num_df)
    Xo = feats.onehot(cat_df)
    out = {}
    for task in TASK_COLS:
        m = models[task]
        if "const" in m:
            p = np.full(n, m["const"])
        else:
            raw = m["hgb"].predict_proba(Xg)[:, 1]
            p = m["cal"].predict_proba(np.column_stack([_logit(raw), Xo]))[:, 1]
        out[task] = (rng.random(n) < p).astype(int)
    return pd.DataFrame(out)


# =====================================================================================
# v2 (11): context-aware findings
# =====================================================================================
def _finding_matrix(feats, task_df, cat_df, num_df):
    Z = np.clip(feats.scores(num_df), -3.5, 3.5)
    return np.hstack([task_df[TASK_COLS].values.astype(float), feats.onehot(cat_df).astype(float),
                      Z, (Z ** 2 - 1.0) / 1.414])


def _finding_row_probs(m, X):
    """-> (P(mentioned) (n,), P(value | mentioned) (n, S), state list in DISEASE_VALUE_ORDER order)."""
    n = len(X)
    if "const" in m:
        classes, P = [m["const"]], np.ones((n, 1))
    else:
        classes, P = list(m["lr"].classes_), m["lr"].predict_proba(X)
    p_na = P[:, classes.index(0)] if 0 in classes else np.zeros(n)
    val_idx = [i for i, k in enumerate(classes) if k != 0]
    if not val_idx:
        return np.zeros(n), np.zeros((n, 0)), []
    V = P[:, val_idx]
    V = V / np.clip(V.sum(1, keepdims=True), 1e-12, None)
    return 1.0 - p_na, V, [_ID_STATE[classes[i]] for i in val_idx]


def fit_finding_context_models(df, feats, disease_cols, cfg):
    """One multinomial logistic model per finding over {blank, 0, -1, 1}, plus per-label latent-Gaussian
    correlations calibrated on covariate residuals (avoids double-counting co-occurrence that is already
    explained by shared covariates)."""
    d = len(disease_cols)
    if d == 0:
        return {"cols": {}, "corr": {0: {}, 1: {}}}
    Xf = _finding_matrix(feats, df[TASK_COLS], df[CATEGORICAL_COLS], df[NUMERIC_COLS])
    code_map = {v: i for i, v in enumerate(DISEASE_VALUE_ORDER)}
    n = len(df)
    cols, mask_res, val_res = {}, np.full((n, d), np.nan), np.full((n, d), np.nan)
    for j, c in enumerate(disease_cols):
        s = df[c]
        state = np.where(s.isna(), 0, s.map(_STATE_ID).fillna(0)).astype(int)
        present = np.unique(state)
        if len(present) == 1:
            cols[c] = {"const": int(present[0])}
        else:
            cols[c] = {"lr": LogisticRegression(C=cfg["finding_C"], max_iter=300).fit(Xf, state)}
        mp, V, states = _finding_row_probs(cols[c], Xf)
        mask_res[:, j] = s.notna().values.astype(float) - mp
        if states:
            codev = np.array([code_map[v] for v in states], dtype=float)
            val_res[:, j] = s.map(code_map).values.astype(float) - V @ codev  # NaN where not mentioned
    corr = {}
    for lab in [0, 1]:
        sub, mention_p, states, state_p = _label_marginals(df, disease_cols, lab, LABEL_COL)
        sel = (df[LABEL_COL] == lab).values
        if sel.sum() < 30:
            sel = np.ones(n, dtype=bool)
        if d >= 2:
            mc = pd.DataFrame(mask_res[sel]).corr().fillna(0.0).values.copy()
            vc = pd.DataFrame(val_res[sel]).corr(min_periods=30).fillna(0.0).values.copy()
            np.fill_diagonal(mc, 1.0)
            np.fill_diagonal(vc, 1.0)
        else:
            mc, vc = np.eye(d), np.eye(d)
        mention_marg, value_marg = _calibrated_marginals(mention_p, states, state_p)
        corr[lab] = {
            "mention_corr": _nearest_corr(_calibrate_latent_corr(mc, mention_marg)),
            "value_corr": _nearest_corr(_calibrate_latent_corr(vc, value_marg)),
        }
    targets = {}
    for c in disease_cols:
        nn = df[c].dropna()
        targets[c] = {"mention": float(df[c].notna().mean()),
                      "values": {v: float((nn == v).mean()) for v in DISEASE_VALUE_ORDER} if len(nn) else {}}
    return {"cols": cols, "corr": corr, "targets": targets, "calib": {}}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logit_raw(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _fit_mention_shift(mp, target):
    """Logit shift delta so that mean(sigmoid(logit(mp) + delta)) == target (mean mention rate preserved)."""
    if target <= 0.0 or target >= 1.0 or mp.size == 0:
        return 0.0
    z = _logit_raw(mp)
    f = lambda dlt: _sigmoid(z + dlt).mean() - target
    return float(brentq(f, -10.0, 10.0, xtol=1e-5)) if f(-10.0) < 0 < f(10.0) else 0.0


def _fit_value_bias(V, w, target, iters=30):
    """Log-bias b so the mention-weighted mean of softmax(log V + b) equals `target` (iterative proportional fitting)."""
    S = V.shape[1]
    if S <= 1 or w.sum() <= 0:
        return np.zeros(S)
    t = np.clip(target, 1e-9, None)
    t = t / t.sum()
    logV, b = np.log(np.clip(V, 1e-12, None)), np.zeros(S)
    for _ in range(iters):
        A = np.exp(logV + b)
        A /= A.sum(1, keepdims=True)
        m = (A * w[:, None]).sum(0) / w.sum()
        b += np.log(t / np.clip(m, 1e-12, None))
    return b


def sample_diseases_context(n, labels, disease_cols, model, Xf, rng):
    d = len(disease_cols)
    if d == 0:
        return pd.DataFrame(index=range(n))
    probs = [_finding_row_probs(model["cols"][c], Xf) for c in disease_cols]
    # v2.1: marginal recalibration. Fitted once on the first full-size sample (n >= 500), then reused, so small
    # repair batches get the same constants instead of being forced to the global mean.
    targets, calib = model.get("targets"), model.setdefault("calib", {})
    if targets:
        for j, c in enumerate(disease_cols):
            mp, V, states = probs[j]
            if not states:
                continue
            if c not in calib and n >= 500:
                t = targets[c]
                dlt = _fit_mention_shift(mp, t["mention"])
                tv = np.array([t["values"].get(st, 0.0) for st in states], dtype=float)
                calib[c] = (dlt, _fit_value_bias(V, _sigmoid(_logit_raw(mp) + dlt), tv) if tv.sum() > 0 else np.zeros(len(states)))
            if c in calib:
                dlt, b = calib[c]
                mp = _sigmoid(_logit_raw(mp) + dlt)
                A = V * np.exp(b)
                V = A / np.clip(A.sum(1, keepdims=True), 1e-12, None)
                probs[j] = (mp, V, states)
    out = np.full((n, d), np.nan)
    for lab in [0, 1]:
        idx = np.where(labels == lab)[0]
        if len(idx) == 0:
            continue
        m = model["corr"][lab]
        um = stats.norm.cdf(rng.multivariate_normal(np.zeros(d), m["mention_corr"], size=len(idx)))
        uv = stats.norm.cdf(rng.multivariate_normal(np.zeros(d), m["value_corr"], size=len(idx)))
        for j in range(d):
            mp, V, states = probs[j]
            if not states:
                continue
            cum = np.cumsum(V[idx], axis=1)
            cum[:, -1] = 1.0
            pick = np.minimum((cum < uv[:, [j]]).sum(axis=1), len(states) - 1)
            mentioned = um[:, j] < mp[idx]
            out[idx[mentioned], j] = np.asarray(states, dtype=float)[pick[mentioned]]
    return pd.DataFrame(out, columns=disease_cols).astype("Int64")


# =====================================================================================
# Constraints, integrity and clinical-validity reporting
# =====================================================================================
def apply_constraints(df, binary_cols=None, disease_value_sets=None):
    df = df.copy()
    for c, (lo, hi) in S.int_clip.items():            # integer columns with public hard limits (schema-defined)
        if c in df.columns:
            df[c] = np.clip(df[c], lo, hi).round().astype(int)
    for a, b in S.leq_pairs:                          # e.g. abnormal_lab_flags <= lab_count
        if a in df.columns and b in df.columns:
            df[a] = np.minimum(df[a], df[b]).astype(int)
    if binary_cols:
        for c in binary_cols:
            if c in df.columns:
                df[c] = np.clip(df[c], 0, 1).round().astype(int)
    if disease_value_sets:
        for c, allowed in disease_value_sets.items():
            if c in df.columns:
                s = pd.to_numeric(df[c], errors="coerce").astype("float64").round()
                df[c] = s.where(s.isin(allowed)).astype("Int64")
    if S.fix is not None:                                # schema-level public hard constraints
        df = S.fix(df)
    return df


def check_discrete_integrity(df, binary_cols, disease_value_sets):
    """All counts should read 0."""
    report = {}
    for c in binary_cols:
        if c in df.columns:
            report[c] = int((~pd.to_numeric(df[c], errors="coerce").isin([0, 1])).sum())
    for c, allowed in disease_value_sets.items():
        if c in df.columns:
            s = df[c].astype("float64")
            report[c] = int((s.notna() & ~s.isin(allowed)).sum())
    return report


def ehrgen_clinical_rules(disease_cols):
    """Schema-specific clinical-validity battery (reported before AND after apply_constraints)."""
    return S.rule_factory(disease_cols, ClinicalRule)


# =====================================================================================
# The model: fit once, sample many times
# =====================================================================================
class EHRGenModel:
    def __init__(self, epsilon=None, use_context=True, profile=DEFAULT_PROFILE, seed=42, verbose=True):
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {sorted(PROFILES)}")
        self.epsilon, self.use_context, self.profile = epsilon, use_context, profile
        self.cfg, self.seed, self.verbose = PROFILES[profile], seed, verbose
        self.diagnostics: dict = {}

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def fit(self, df, disease_cols, rng):
        self.columns = df.columns.tolist()
        self.disease_cols = disease_cols
        t0 = time.time()
        if self.use_context:
            self.feats = _Features().fit(df)
            self.cat = CategoricalModel().fit(df, rare_min=self.cfg["rare_combo_min"])
            self.copula = ContextCopula(self.cfg["leaf_size"], self.cfg["max_leaves"], self.seed).fit(df, self.feats)
            self._log(f"[fit] context copula: {self.copula.n_leaves} categorical contexts ({time.time() - t0:.0f}s)")
            self.labels, label_diag = fit_label_models(df, self.feats, self.cfg, self.seed)
            self._log(f"[fit] label model: {label_diag} ({time.time() - t0:.0f}s)")
            self.findings = fit_finding_context_models(df, self.feats, disease_cols, self.cfg)
            self._log(f"[fit] finding models: {len(disease_cols)} columns ({time.time() - t0:.0f}s)")
            self.diagnostics = {"mode": "context", "profile": self.profile, "n_contexts": self.copula.n_leaves,
                                "label_model": label_diag, "profile_params": self.cfg}
        else:  # v1 independent-block model (also the DP path)
            eps = self.epsilon
            self.cov, self.sorted_vals = fit_gaussian_copula(df, NUMERIC_COLS, epsilon=eps, rng=rng)
            self.task_cond = fit_task_conditionals(df, CATEGORICAL_COLS, TASK_COLS, epsilon=eps, rng=rng)
            self.dis_model = fit_disease_correlation_model(df, disease_cols, LABEL_COL, epsilon=eps, rng=rng)
            self.cat = CategoricalModel().fit(df, epsilon=eps, rng=rng)
            self.diagnostics = {"mode": "independent-blocks (v1)", "epsilon": eps}
        return self

    def sample(self, n, rng):
        """Draw n rows (numerics returned un-rounded so the pre-correction clinical report is meaningful)."""
        if self.use_context:
            cat_df = self.cat.sample(n, rng)
            num_raw = self.copula.sample(cat_df, rng)
            num_c = apply_constraints(num_raw)  # rounded numerics = exactly what will be released
            task_df = sample_label_models(self.labels, self.feats, cat_df, num_c, rng)
            Xf = _finding_matrix(self.feats, task_df, cat_df, num_c)
            disease_df = sample_diseases_context(n, task_df[LABEL_COL].values, self.disease_cols, self.findings, Xf, rng)
        else:
            # v1 draw order (numerics, then categoricals) so epsilon=None reproduces v1 exactly
            num_raw = sample_gaussian_copula(n, self.cov, self.sorted_vals, NUMERIC_COLS, rng)
            cat_df = self.cat.sample(n, rng)
            task_df = sample_tasks(cat_df, CATEGORICAL_COLS, TASK_COLS, self.task_cond, rng)
            disease_df = sample_diseases_correlated(n, task_df[LABEL_COL].values, self.disease_cols, self.dis_model, rng)
        return pd.concat([num_raw, task_df, disease_df, cat_df], axis=1)[self.columns].copy()


# =====================================================================================
# Exact-copy repair
# =====================================================================================
def _row_hash(df: pd.DataFrame, decimals: Optional[int] = None) -> np.ndarray:
    t = pd.DataFrame(index=df.index)
    for c in df.columns:
        s_ = df[c]
        if pd.api.types.is_numeric_dtype(s_):
            x = pd.to_numeric(s_, errors="coerce").astype("float64")
            t[c] = (x.round(decimals) if decimals is not None else x).fillna(-9999.0)
        else:
            t[c] = s_.astype(str)
    return pd.util.hash_pandas_object(t, index=False).values


def _repair_exact_copies(out, real, model, rng, disease_value_sets, verbose=True,
                         dedupe_synthetic=True, decimals=3):
    """Redraw synthetic rows that (a) equal a real row at `decimals` precision, or (b) duplicate an earlier
    synthetic row (keep the first). Repeats up to MAX_COPY_REPAIR_ROUNDS times."""
    real_h = np.unique(_row_hash(real[out.columns], decimals))
    for r in range(MAX_COPY_REPAIR_ROUNDS):
        h = _row_hash(out, decimals)
        is_real = np.isin(h, real_h)
        is_dup = pd.Series(h).duplicated(keep="first").values if dedupe_synthetic else np.zeros(len(h), dtype=bool)
        bad = is_real | is_dup
        k = int(bad.sum())
        if verbose and r == 0:
            print(f"[privacy] rows equal to a real row: {int(is_real.sum())} ({is_real.mean():.4%}) | "
                  f"rows duplicated within the synthetic table: {int(is_dup.sum())} ({is_dup.mean():.4%})")
        if k == 0:
            break
        fresh = apply_constraints(model.sample(k, rng), binary_cols=BINARY_COLS, disease_value_sets=disease_value_sets)
        out = pd.concat([out[~bad], fresh], ignore_index=True)
    return out


def _collapsed_view(df: pd.DataFrame, finding_cols) -> pd.DataFrame:
    """Evaluator's encoding: finding NaN/blank and -1 collapse to 0."""
    df = df.copy()
    for c in finding_cols:
        if c in df.columns:
            df[c] = collapse_series(df[c], S.collapse)
    return df


def privacy_audit(real: pd.DataFrame, synth: pd.DataFrame, decimals: int = 3) -> dict:
    """Empirical copy checks of a released table against the real table (NOT a formal guarantee).
    numeric_tuple_match_rate : share of synthetic rows whose full numeric tuple appears verbatim in the real table
    full_row_match_rate      : share of synthetic rows equal to a real row under the collapsed finding encoding
    within_synthetic_duplicate_rate : share of synthetic rows duplicating an earlier synthetic row"""
    num = [c for c in NUMERIC_COLS if c in real.columns and c in synth.columns]
    r = real[num].apply(pd.to_numeric, errors="coerce").fillna(0).astype("float64").round(decimals)
    q = synth[num].apply(pd.to_numeric, errors="coerce").fillna(0).astype("float64").round(decimals)
    rh = np.unique(pd.util.hash_pandas_object(r, index=False).values)
    qh = pd.util.hash_pandas_object(q, index=False).values
    fcols = [c for c in infer_disease_cols(synth) if c in real.columns]
    cols = [c for c in synth.columns if c in real.columns]
    full_h = np.unique(_row_hash(_collapsed_view(real[cols], fcols), decimals))
    full_q = _row_hash(_collapsed_view(synth[cols], fcols), decimals)
    return {"numeric_tuple_match_rate": float(np.isin(qh, rh).mean()),
            "full_row_match_rate": float(np.isin(full_q, full_h).mean()),
            "within_synthetic_duplicate_rate": float(pd.Series(_row_hash(synth[cols], decimals)).duplicated().mean())}


# =====================================================================================
# Public API
# =====================================================================================
def generate(
    df: pd.DataFrame,
    seed: int = 42,
    epsilon: Optional[float] = None,
    keep_missing: bool = True,
    profile: str = DEFAULT_PROFILE,
    use_context: bool = True,
    n_rows: Optional[int] = None,
    repair_copies: bool = True,
    dedupe_synthetic: bool = True,
    dup_decimals: int = 3,
    verbose: bool = True,
    return_model: bool = False,
    **dp_kwargs,
):
    """Fit and sample a synthetic table from `df`.

    Returns (synthetic_df, pre_correction_clinical_report, post_correction_clinical_report)
    - the same 3-tuple as v1 - or (..., model) when return_model=True.
    epsilon=None -> non-DP. Setting epsilon dispatches to EHRGen_DP.generate_dp (formal epsilon-DP); extra DP options
    (ctx_cols, unit_rows, max_rows_per_subject, bounds, levels, shares, finding_ctx) are forwarded via **dp_kwargs.
    use_context=False -> v1 model (ablation baseline).
    """
    if epsilon is not None and use_context:
        # v2.1: epsilon runs the DP version of the CONTEXT-conditioned model (EHRGen_DP.py), not the v1 mechanism.
        try:
            from EHRGen_DP import generate_dp
        except ImportError:
            print("[dp] EHRGen_DP.py not found next to EHRGen.py -> falling back to the v1 independent-block mechanism (NOT a formal epsilon-DP guarantee).")
            use_context = False
        else:
            return generate_dp(df, epsilon=epsilon, seed=seed, keep_missing=keep_missing, n_rows=n_rows,
                               dedupe_synthetic=dedupe_synthetic, verbose=verbose, return_model=return_model,
                               **dp_kwargs)

    rng = np.random.default_rng(seed)
    df = df.copy().drop(columns=[c for c in ID_COLS if c in df.columns])
    n_rows = int(n_rows or len(df))

    disease_cols = infer_disease_cols(df)
    base = set(NUMERIC_COLS + CATEGORICAL_COLS + TASK_COLS + ID_COLS + S.derived_cols)
    extras = [c for c in df.columns if c not in base and c not in disease_cols]
    df = df.drop(columns=[c for c in S.derived_cols if c in df.columns])   # derived columns are re-computed, not modelled
    if extras:
        print(f"[schema] dropping non-finding extra column(s) (text/timestamps?): {extras}")
        df = df.drop(columns=extras)

    for c in NUMERIC_COLS + TASK_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype(str).fillna("UNKNOWN")

    disease_value_sets: Dict[str, List[int]] = {}
    for c in disease_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        invalid = s.notna() & ~s.isin(DISEASE_VALUE_ORDER)
        if int(invalid.sum()):
            print(f"[constraint] {c}: {int(invalid.sum())} value(s) outside {{-1,0,1}} treated as not mentioned")
            s = s.mask(invalid)
        df[c] = s
        disease_value_sets[c] = [v for v in DISEASE_VALUE_ORDER if (s == v).any()] or [0]

    model = EHRGenModel(epsilon=epsilon, use_context=use_context, profile=profile, seed=seed, verbose=verbose)
    model.fit(df, disease_cols, rng)
    # Reference: the same clinical rules evaluated on the REAL table (soft rules should be judged against this).
    model.diagnostics["clinical_real"] = evaluate_clinical_validity(df, ehrgen_clinical_rules(disease_cols))

    out = model.sample(n_rows, rng)
    rules = ehrgen_clinical_rules(disease_cols)
    pre_report = evaluate_clinical_validity(out, rules)
    out = apply_constraints(out, binary_cols=BINARY_COLS, disease_value_sets=disease_value_sets)
    post_report = evaluate_clinical_validity(out, rules)

    if repair_copies:
        out = _repair_exact_copies(out, df, model, rng, disease_value_sets, verbose=verbose,
                                   dedupe_synthetic=dedupe_synthetic, decimals=dup_decimals)
    out = add_derived(out, disease_cols)               # e.g. diabetesMed, from the FINAL medication columns
    post_report = evaluate_clinical_validity(out, rules)

    if not keep_missing and disease_cols:
        out[disease_cols] = out[disease_cols].fillna(0).astype(int)
    return (out, pre_report, post_report, model) if return_model else (out, pre_report, post_report)


def main(seed: int = 42, epsilon: Optional[float] = None, keep_missing: bool = True,
         profile: str = DEFAULT_PROFILE, use_context: bool = False, data_path: Optional[str] = None,
         out_dir: Optional[str] = None, n_files: int = 1, dedupe_synthetic: bool = True):
    out_dir = out_dir or GENERATED_DIR
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(data_path or REAL_DATA_PATH)
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])

    for i in range(n_files):
        s = seed + i
        out, pre_report, post_report, model = generate(df, seed=s, epsilon=epsilon, keep_missing=keep_missing,
                                                       profile=profile, use_context=use_context,
                                                       dedupe_synthetic=dedupe_synthetic, return_model=True)
        path = os.path.join(out_dir, f"synthetic_data_{i + 1:04d}.csv")
        out.to_csv(path, index=False)  # Int64 -> "1"/"-1", <NA> -> blank
        print(f"\nWrote {len(out)} synthetic rows ({model.diagnostics.get('mode')}) to: {path}")

        disease_cols = infer_disease_cols(out)
        value_sets = {c: [v for v in DISEASE_VALUE_ORDER if (df[c] == v).any()] or [0] for c in disease_cols}
        print("Discrete-column integrity (violations, all should be 0):")
        print(json.dumps(check_discrete_integrity(out, BINARY_COLS, value_sets), indent=2))
        print("Clinical validity - BEFORE apply_constraints():")
        print(json.dumps(pre_report, indent=2))
        print("Clinical validity - AFTER apply_constraints() + copy repair:")
        print(json.dumps(post_report, indent=2))
        if model.diagnostics.get("clinical_real") is not None:
            print("Clinical validity - same rules on the REAL table (reference):")
            print(json.dumps(model.diagnostics.get("clinical_real"), indent=2, default=str))
        audit = privacy_audit(df, out, decimals=3)
        print("Empirical copy audit (real vs synthetic):")
        print(json.dumps(audit, indent=2))
        if i == 0:
            with open(os.path.join(out_dir, "ehrgen_fit_report.json"), "w") as f:
                json.dump({"seed": s, "epsilon": epsilon, "profile": profile, "diagnostics": model.diagnostics,
                           "clinical_pre": pre_report, "clinical_post": post_report, "privacy_audit": audit},
                          f, indent=2, default=str)
    print("\nYou can now run: python Evaluate_EHR.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EHRGen v2 synthetic EHR generator")
    ap.add_argument("--data", default=REAL_DATA_PATH, help=f"training CSV (default {REAL_DATA_PATH})")
    ap.add_argument("--out_dir", default="Gen", help=f"output folder (default {GENERATED_DIR}/)")
    ap.add_argument("--profile", default=DEFAULT_PROFILE, choices=sorted(PROFILES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_files", type=int, default=1, help="independent syntheses (seed+i) for mean +/- SD reporting")
    ap.add_argument("--epsilon", type=float, default=None, help="DP budget: dispatches to EHRGen_DP.py (formal epsilon-DP)")
    ap.add_argument("--legacy", action="store_true", help="use the v1 independent-block model (ablation)")
    ap.add_argument("--no_dedupe", action="store_true", help="do not redraw within-synthetic duplicate rows")
    ap.add_argument("--fill_missing", action="store_true", help="write blank findings as 0 (fully populated table)")
    a = ap.parse_args()
    main(seed=a.seed, epsilon=a.epsilon, keep_missing=not a.fill_missing, profile=a.profile,
         use_context=not a.legacy, data_path=a.data, out_dir=a.out_dir, n_files=a.n_files,
         dedupe_synthetic=not a.no_dedupe)