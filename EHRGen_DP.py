"""
EHRGen_DP.py - differentially private EHRGen (context-conditioned chain model).

WHAT THIS IS
------------
A differentially private counterpart of EHRGen v2.x. It keeps the same chain
    P(categoricals) . P(numerics | context) . P(label | categoricals, numerics) . P(findings | label, context)
but every statistic that touches the real table is released through a calibrated Laplace mechanism
(or, for the label model, objective perturbation), the budget is split and tracked by an explicit
accountant, and everything after the release (copula sampling, label draw, finding draw, constraints,
de-duplication) is post-processing of the released statistics and costs no privacy.

Why a separate model instead of just setting `epsilon` in v2:
the v2 context models (regression tree on the categoricals, boosted label model, per-finding logistic
models, empirical quantile functions) read raw real values and are NOT differentially private; v1's
`epsilon` path noised only a few statistics and sampled numerics from the sorted REAL values.
EHRGen_DP replaces each of those with a DP analogue.

PRIVACY GUARANTEE (what to write in the manuscript)
---------------------------------------------------
Pure epsilon-DP (delta = 0) under BOUNDED neighbouring: two tables are neighbours if one record is
REPLACED by another. All L1 sensitivities below are therefore computed for replacement (2x the
add/remove value for histograms). Total epsilon is the sum of the component epsilons (basic
composition; see `PrivacyAccountant`, printed and saved in the fit report). Treated as PUBLIC (not
protected): the number of rows n (with max_rows_per_subject this is the post-capping n, an approximation under
subject-level neighbouring), the column schema, category levels, finding states, the plausible
numeric ranges, and all algorithm hyper-parameters. If your category levels are not public knowledge,
pass `levels=` explicitly from a data dictionary rather than letting them be read from the data.

Privacy unit: one ROW by default. Train.csv has one row per imaging study, so one patient can own
several rows; row-level epsilon is then NOT patient-level epsilon. Either pass
`max_rows_per_subject=k` (rows are capped to k per subject_id and noise is scaled so the guarantee is
per subject) or `unit_rows=k` (group privacy: noise is scaled for units of up to k rows).

Not covered by the guarantee: choosing hyper-parameters/profile by looking at the real data or at
metrics computed on it; the evaluation scripts themselves (they read the real data but release nothing).
Deliberately REMOVED in DP mode: v2's "redraw synthetic rows that equal a real row" repair (rejection
sampling against the real table leaks information) and the real-table reference rates; only
within-synthetic de-duplication (pure post-processing) remains.

MECHANISMS (and sensitivities, replacement neighbours)
------------------------------------------------------
 1. (optional) numeric bounds   coarse histogram over a public range, bins with noisy count below a
                                threshold are trimmed. Sens 2 per column; columns compose sequentially.
 2. categorical joint           Laplace on the full public Cartesian histogram (sens 2), noisy-threshold,
                                mass lost to thresholding is redrawn from DP one-way marginals (sens 2 per
                                column, sequential).
 3. numeric marginals           per-context DP histograms over fixed bins (sens 2 per column; contexts are
                                disjoint so they compose in PARALLEL; columns sequentially).
 4. numeric dependence          noisy second moments of context-conditional Gaussian scores, clipped at
                                +/-ZC (L1 sens 2 * ZC^2 * d(d+1)/2) -> pooled correlation -> Gaussian copula.
 5. label                       DP logistic regression by objective perturbation (Chaudhuri et al. 2011,
                                Alg. 2; ||x||<=1, logistic loss), plus a DP prevalence count (sens 2) used
                                to re-centre the intercept at sampling time.
 6. findings                    DP tables P(state | label, context) over the public states
                                {blank, 0, -1, 1} (L1 sens 2 * n_findings), and DP co-occurrence moments of
                                capped (<=K_MENTION mentions, <=K_POSITIVE positives per record) indicators
                                per label (L1 sens 2 * (K_m(K_m+1)/2 + K_p(K_p+1)/2)) -> latent-Gaussian
                                correlations via the existing tetrachoric calibration.

Compared with the non-DP v2 model the DP model drops two dependencies to keep sensitivities small:
the categorical->numeric link is through a PUBLIC context (default admission_type) instead of a learned
tree, and findings depend on label (+ context for large tables) but not on the numerics.

Typical use
-----------
    python EHRGen_DP.py --data Train.csv --epsilons 1 2 4 8 16 --n_files 3
    # writes generated_dp/eps_<e>/synthetic_data_000k.csv + dp_report.json; point Evaluate_EHR.py at each folder.

or from Python (also reachable as EHRGen.generate(df, epsilon=4.0), which dispatches here):
    out, pre, post, model = generate_dp(df, epsilon=4.0, return_model=True)
    print(model.accountant.table())
"""
import argparse
import json
import os
import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq, minimize
from scipy.special import expit

from EHRGen import (BINARY_COLS, CATEGORICAL_COLS, DISEASE_VALUE_ORDER, ID_COLS, LABEL_COL, NUMERIC_COLS,
                    TASK_COLS, _calibrate_latent_corr, _nearest_corr, _row_hash, apply_constraints,
                    check_discrete_integrity, ehrgen_clinical_rules, infer_disease_cols)
from utils import evaluate_clinical_validity
from schema import S, add_derived

warnings.filterwarnings("ignore")

GENERATED_DIR = "generated_dp"
REPLACE = 2.0            # bounded-DP (replace-one) multiplier applied to every add/remove L1 sensitivity
ZC = 2.5                 # clip for Gaussian scores entering the noisy second moments / label features
K_MENTION, K_POSITIVE = 5, 3   # per-record caps on findings entering the co-occurrence moments
N_BINS = 80
STATE_ORDER = [None] + list(DISEASE_VALUE_ORDER)       # table index: 0 blank, 1 -> 0, 2 -> -1, 3 -> 1
_STATE_IDX = {v: i + 1 for i, v in enumerate(DISEASE_VALUE_ORDER)}

# Public schema knowledge about the numeric block.
INTLIKE = set(S.intlike)
SPACING = dict(S.spacing)                                  # others linear
FIXED_BOUNDS = dict(S.fixed_bounds)                        # public clinical / schema limits (no budget spent)
PUBLIC_RANGE = dict(S.public_range)                        # wide ranges used only to find DP bounds (costs budget)

DEFAULT_SHARES = dict(bounds=0.05, cat_joint=0.17, cat_marg=0.04, num_marg=0.19, num_corr=0.10,
                      label=0.15, label_prev=0.02, find_cond=0.20, find_corr=0.08)
LABEL_REG_N = 20.0       # logistic L2 strength lambda = LABEL_REG_N / n
THRESH_BETA = 5.0        # expected number of false-positive cells per released histogram


# =====================================================================================
# Accountant + primitives
# =====================================================================================
class PrivacyAccountant:
    """Basic (sequential) composition ledger. `unit_rows` converts the row-level epsilon to the privacy unit."""

    def __init__(self, epsilon_unit: float, unit_rows: int = 1):
        self.epsilon_unit, self.unit_rows = float(epsilon_unit), int(unit_rows)
        self.eps_row = self.epsilon_unit / self.unit_rows
        self.items: List[dict] = []

    def spend(self, name: str, eps: float, mechanism: str, scale: Optional[float] = None):
        self.items.append(dict(component=name, epsilon_row=float(eps), mechanism=mechanism,
                               noise_scale=None if scale is None else float(scale)))

    @property
    def total_row(self) -> float:
        return float(sum(i["epsilon_row"] for i in self.items))

    def table(self) -> dict:
        return dict(neighbouring="replace-one (bounded DP), n public", delta=0.0,
                    epsilon_target_unit=self.epsilon_unit, unit_rows=self.unit_rows,
                    epsilon_spent_row_level=round(self.total_row, 6),
                    epsilon_spent_unit_level=round(self.total_row * self.unit_rows, 6), components=self.items)


def _lap(rng, scale, size):
    return rng.laplace(0.0, scale, size=size)


def _dp_hist(counts: np.ndarray, eps: float, rng, tau_floor: float = 2.0, sens: float = REPLACE):
    """Laplace-noised histogram, then noisy thresholding (post-processing). Returns (released, scale)."""
    scale = sens / eps
    noisy = counts.astype(float) + _lap(rng, scale, counts.shape)
    tau = scale * max(tau_floor, np.log(max(counts.size, 2) / (2.0 * THRESH_BETA)))
    return np.where(noisy > tau, noisy, 0.0), scale


def _codes(series: pd.Series, levels: Sequence[str]) -> np.ndarray:
    k = pd.Categorical(series.astype(str), categories=list(levels)).codes
    if (k < 0).any():
        raise ValueError(f"column '{series.name}' has values outside the public level list; pass `levels=` that covers them")
    return k.astype(int)


def _ravel(codes_2d: np.ndarray, sizes: Sequence[int]) -> np.ndarray:
    return np.ravel_multi_index(tuple(codes_2d.T), tuple(sizes))


def _unravel(idx: np.ndarray, sizes: Sequence[int]) -> np.ndarray:
    return np.column_stack(np.unravel_index(idx, tuple(sizes)))


# =====================================================================================
# Raw (noise-free) statistics - kept as pure functions so their sensitivities can be unit-tested
# =====================================================================================
def stat_hist(idx: np.ndarray, size: int) -> np.ndarray:
    return np.bincount(idx, minlength=size).astype(float)                      # L1 sens (replace) = 2


def stat_second_moments(Z: np.ndarray) -> np.ndarray:
    """Upper triangle (incl. diagonal) of Z^T Z with |z|<=ZC.  L1 sens (replace) = 2 * ZC^2 * d(d+1)/2."""
    d = Z.shape[1]
    M = Z.T @ Z
    return M[np.triu_indices(d)]


def stat_finding_tables(S: np.ndarray, y: np.ndarray, ctx: np.ndarray, n_ctx: int) -> np.ndarray:
    """(d, 2, n_ctx, 4) counts; every record adds 1 to one cell per finding.  L1 sens (replace) = 2 * d."""
    d = S.shape[1]
    T = np.zeros((d, 2, n_ctx, 4))
    base = (y * n_ctx + ctx) * 4
    for j in range(d):
        T[j] = np.bincount(base + S[:, j], minlength=2 * n_ctx * 4).reshape(2, n_ctx, 4)
    return T


def _cap_topk(ind: np.ndarray, k: int, rng) -> np.ndarray:
    """Keep at most k randomly chosen 1s per row (data-independent randomness)."""
    r = rng.random(ind.shape) * ind
    order = np.argsort(-r, axis=1)[:, :k]
    keep = np.zeros_like(ind, dtype=bool)
    np.put_along_axis(keep, order, True, axis=1)
    return (keep & (ind > 0)).astype(float)


def stat_cooc_moments(Mc: np.ndarray, Pc: np.ndarray, y: np.ndarray):
    """Per-label upper-triangular second moments of capped mention / positive indicators.
    L1 sens (replace) = 2 * (K_MENTION(K_MENTION+1)/2 + K_POSITIVE(K_POSITIVE+1)/2)."""
    d = Mc.shape[1]
    iu = np.triu_indices(d)
    out = {}
    for lab in (0, 1):
        sel = y == lab
        out[lab] = ((Mc[sel].T @ Mc[sel])[iu], (Pc[sel].T @ Pc[sel])[iu])
    return out


SENS_SECOND_MOMENTS = lambda d: REPLACE * ZC ** 2 * d * (d + 1) / 2
SENS_FINDING_TABLES = lambda d: REPLACE * d
SENS_COOC = REPLACE * (K_MENTION * (K_MENTION + 1) / 2 + K_POSITIVE * (K_POSITIVE + 1) / 2)


# =====================================================================================
# Numeric block: bounds, bins, per-context DP histograms, DP Gaussian copula
# =====================================================================================
def _make_edges(lo: float, hi: float, intlike: bool, B: int, spacing: str) -> np.ndarray:
    if intlike:
        lo_i, hi_i = int(np.floor(lo)), int(np.ceil(hi))
        hi_i = max(hi_i, lo_i)
        n_int = hi_i - lo_i + 1
        if n_int <= B:
            return np.arange(lo_i, hi_i + 2, dtype=float)
        t = np.expm1(np.linspace(0, np.log1p(n_int), B + 1)) if spacing == "log" else np.linspace(0, n_int, B + 1)
        t = np.unique(np.round(t))
        t[0], t[-1] = 0, n_int
        return lo_i + np.unique(t)
    width = max(hi - lo, 1e-9)
    t = np.expm1(np.linspace(0, np.log1p(width), B + 1)) if spacing == "log" else np.linspace(0, width, B + 1)
    e = lo + t
    e[-1] += 1e-9 * max(1.0, width)
    return e


def _bin_of(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def estimate_dp_bounds(V: Dict[str, np.ndarray], cols: Sequence[str], eps_each: float, rng, acct: PrivacyAccountant) -> dict:
    """DP trimming bounds: coarse histogram over the public range; keep the span of bins above the noise threshold."""
    out = {}
    for c in cols:
        lo, hi = PUBLIC_RANGE[c]
        edges = _make_edges(lo, hi, c in INTLIKE, 128, SPACING.get(c, "linear"))
        cnt = stat_hist(_bin_of(np.clip(V[c], lo, hi), edges), len(edges) - 1)
        rel, scale = _dp_hist(cnt, eps_each, rng)
        acct.spend(f"bounds[{c}]", eps_each, "Laplace histogram + threshold", scale)
        keep = np.where(rel > 0)[0]
        if keep.size == 0:
            out[c] = (float(lo), float(hi))
        else:
            lo_b, hi_b = float(edges[keep.min()]), float(edges[keep.max() + 1])
            out[c] = (lo_b, max(hi_b, lo_b + 1.0))
    return out


class DPNumericModel:
    """Per-context DP histograms + DP-correlated Gaussian copula (all post-processing after the releases)."""

    def fit(self, V: np.ndarray, ctx: np.ndarray, n_ctx: int, bounds: dict, eps_marg: float, eps_corr: float,
            rng, acct: PrivacyAccountant, n_bins: int = N_BINS):
        d = len(NUMERIC_COLS)
        self.n_ctx, self.bounds = n_ctx, bounds
        self.edges, self.P, self.cumP = [], [], []
        eps_col = eps_marg / d
        for j, c in enumerate(NUMERIC_COLS):
            lo, hi = bounds[c]
            edges = _make_edges(lo, hi, c in INTLIKE, n_bins, SPACING.get(c, "linear"))
            B = len(edges) - 1
            b = _bin_of(np.clip(V[:, j], lo, hi), edges)
            cnt = stat_hist(ctx * B + b, n_ctx * B).reshape(n_ctx, B)
            H, scale = _dp_hist(cnt, eps_col, rng)
            acct.spend(f"num_marg[{c}]", eps_col, f"Laplace histogram x {n_ctx} disjoint contexts (parallel) + threshold", scale)
            glob = H.sum(0)
            if glob.sum() <= 0:
                glob = np.ones(B)
            min_ctx = max(300.0, 6.0 * scale)
            H_eff = np.array([H[k] if H[k].sum() >= min_ctx else glob for k in range(n_ctx)])
            P = H_eff / H_eff.sum(1, keepdims=True)
            self.edges.append(edges)
            self.P.append(P)
            self.cumP.append(np.cumsum(P, axis=1))
        Z = self.scores(V, ctx)
        S = stat_second_moments(Z)
        scale = SENS_SECOND_MOMENTS(d) / eps_corr
        iu = np.triu_indices(d)
        Sn = np.zeros((d, d))
        Sn[iu] = S + _lap(rng, scale, S.shape)
        Sn = Sn + Sn.T - np.diag(np.diag(Sn))
        acct.spend("num_corr", eps_corr, "Laplace on clipped score second moments", scale)
        dg = np.sqrt(np.clip(np.diag(Sn), 1e-3, None))
        self.corr = _nearest_corr(np.clip(Sn / np.outer(dg, dg), -0.999, 0.999) + np.eye(d) * 0)
        self.n_bins = [len(e) - 1 for e in self.edges]
        return self

    def scores(self, V: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        """Context-conditional mid-CDF Gaussian scores from the RELEASED histograms, clipped to +/-ZC."""
        Z = np.empty((len(V), len(NUMERIC_COLS)))
        for j, c in enumerate(NUMERIC_COLS):
            lo, hi = self.bounds[c]
            b = _bin_of(np.clip(V[:, j], lo, hi), self.edges[j])
            mid = self.cumP[j] - 0.5 * self.P[j]
            Z[:, j] = np.clip(stats.norm.ppf(np.clip(mid[ctx, b], 1e-4, 1 - 1e-4)), -ZC, ZC)
        return Z

    def sample(self, ctx: np.ndarray, rng) -> pd.DataFrame:
        n, d = len(ctx), len(NUMERIC_COLS)
        u = stats.norm.cdf(rng.multivariate_normal(np.zeros(d), self.corr, size=n))
        out = np.empty((n, d))
        for j, c in enumerate(NUMERIC_COLS):
            e = self.edges[j]
            for k in np.unique(ctx):
                idx = np.where(ctx == k)[0]
                cum, P = self.cumP[j][k], self.P[j][k]
                b = np.minimum(np.searchsorted(cum, u[idx, j], side="right"), len(P) - 1)
                before = cum[b] - P[b]
                frac = np.clip((u[idx, j] - before) / np.clip(P[b], 1e-12, None), 0.0, 1.0 - 1e-9)
                x = e[b] + frac * (e[b + 1] - e[b])
                out[idx, j] = np.floor(x) if c in INTLIKE else x
        return pd.DataFrame(out, columns=NUMERIC_COLS)


# =====================================================================================
# Categorical block
# =====================================================================================
class DPCategorical:
    def fit(self, df: pd.DataFrame, levels: dict, n: int, eps_joint: float, eps_marg: float, rng, acct: PrivacyAccountant):
        self.levels = levels
        self.sizes = [len(levels[c]) for c in CATEGORICAL_COLS]
        K = int(np.prod(self.sizes, dtype=np.int64))
        if K > 5_000_000:
            raise ValueError(f"public categorical domain has {K:,} cells; reduce levels or pool rare categories")
        codes = np.column_stack([_codes(df[c], levels[c]) for c in CATEGORICAL_COLS])
        J, scale = _dp_hist(stat_hist(_ravel(codes, self.sizes), K), eps_joint, rng)
        acct.spend("cat_joint", eps_joint, f"Laplace histogram over {K:,} public cells + threshold", scale)
        total = J.sum()
        self.lost = float(np.clip(1.0 - total / n, 0.0, 1.0)) if total > 0 else 1.0
        self.cum = np.cumsum(J / total) if total > 0 else None
        eps_col = eps_marg / len(CATEGORICAL_COLS)
        self.marg = {}
        for j, c in enumerate(CATEGORICAL_COLS):
            h = stat_hist(codes[:, j], self.sizes[j]) + _lap(rng, REPLACE / eps_col, self.sizes[j])
            h = np.clip(h, 0, None)
            self.marg[c] = h / h.sum() if h.sum() > 0 else np.full(self.sizes[j], 1.0 / self.sizes[j])
            acct.spend(f"cat_marg[{c}]", eps_col, "Laplace histogram", REPLACE / eps_col)
        return self

    def sample(self, n: int, rng) -> pd.DataFrame:
        pooled = rng.random(n) < self.lost if self.cum is not None else np.ones(n, dtype=bool)
        codes = np.zeros((n, len(CATEGORICAL_COLS)), dtype=int)
        m = int((~pooled).sum())
        if m:
            idx = np.minimum(np.searchsorted(self.cum, rng.random(m), side="right"), len(self.cum) - 1)
            codes[~pooled] = _unravel(idx, self.sizes)
        for j, c in enumerate(CATEGORICAL_COLS):
            if pooled.any():
                codes[pooled, j] = rng.choice(self.sizes[j], size=int(pooled.sum()), p=self.marg[c])
        return pd.DataFrame({c: np.array(self.levels[c], dtype=object)[codes[:, j]] for j, c in enumerate(CATEGORICAL_COLS)})


def _ctx_index(cat_df: pd.DataFrame, cols: Sequence[str], levels: dict) -> Tuple[np.ndarray, int]:
    if not cols:
        return np.zeros(len(cat_df), dtype=int), 1
    sizes = [len(levels[c]) for c in cols]
    return _ravel(np.column_stack([_codes(cat_df[c], levels[c]) for c in cols]), sizes), int(np.prod(sizes))


# =====================================================================================
# Label: DP logistic regression (objective perturbation)
# =====================================================================================
def _label_features(cat_df: pd.DataFrame, Z: np.ndarray, levels: dict) -> np.ndarray:
    blocks = []
    for c in CATEGORICAL_COLS:
        k = _codes(cat_df[c], levels[c])
        oh = np.zeros((len(cat_df), len(levels[c])))
        oh[np.arange(len(cat_df)), k] = 1.0
        blocks.append(oh)
    X = np.hstack(blocks + [Z, np.ones((len(cat_df), 1))])
    R = np.sqrt(len(CATEGORICAL_COLS) + Z.shape[1] * ZC ** 2 + 1.0)          # public bound on ||x||
    return X / R


def dp_logistic_regression(X: np.ndarray, y01: np.ndarray, eps: float, rng, lam: float) -> np.ndarray:
    """Chaudhuri-Monteleoni-Sarwate (2011) Alg. 2 (objective perturbation), ||x||<=1, logistic loss (c = 1/4)."""
    n, d = X.shape
    c = 0.25
    eps_p = eps - np.log(1.0 + 2 * c / (n * lam) + (c / (n * lam)) ** 2)
    delta = 0.0
    if eps_p <= 0:
        delta = max(c / (n * (np.exp(eps / 4.0) - 1.0)) - lam, 0.0)
        eps_p = eps / 2.0
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    b = rng.gamma(shape=d, scale=2.0 / eps_p) * direction
    ys = 2.0 * y01 - 1.0
    reg = lam + delta

    def f(w):
        return np.mean(np.logaddexp(0.0, -ys * (X @ w))) + 0.5 * reg * (w @ w) + (b @ w) / n

    def g(w):
        return -(X.T @ (ys * expit(-ys * (X @ w)))) / n + reg * w + b / n

    return minimize(f, np.zeros(d), jac=g, method="L-BFGS-B", options=dict(maxiter=300)).x


class DPLabelModels:
    def fit(self, cat_df, Z, Y: pd.DataFrame, levels, n, eps_label, eps_prev, rng, acct):
        X = _label_features(cat_df, Z, levels)
        self.levels, self.w, self.prev, self.shift = levels, {}, {}, {}
        t = len(TASK_COLS)
        for task in TASK_COLS:
            y = Y[task].values.astype(float)
            lam = LABEL_REG_N / n
            self.w[task] = dp_logistic_regression(X, y, eps_label / t, rng, lam)
            acct.spend(f"label[{task}]", eps_label / t, "objective-perturbation logistic regression", None)
            cnt = float(y.sum()) + float(_lap(rng, REPLACE / (eps_prev / t), 1)[0])
            self.prev[task] = float(np.clip(cnt / n, 0.001, 0.999))
            acct.spend(f"label_prev[{task}]", eps_prev / t, "Laplace count", REPLACE / (eps_prev / t))
        return self

    def sample(self, cat_df, Z, rng) -> pd.DataFrame:
        X = _label_features(cat_df, Z, self.levels)
        out = {}
        for task in TASK_COLS:
            z = X @ self.w[task]
            if task not in self.shift and len(X) >= 500:      # re-centre once on the first full-size draw, then reuse
                f = lambda dlt: expit(z + dlt).mean() - self.prev[task]
                self.shift[task] = float(brentq(f, -12, 12, xtol=1e-5)) if f(-12) < 0 < f(12) else 0.0
            out[task] = (rng.random(len(X)) < expit(z + self.shift.get(task, 0.0))).astype(int)
        return pd.DataFrame(out)


# =====================================================================================
# Findings
# =====================================================================================
class DPFindings:
    def fit(self, df, disease_cols, ctx, n_ctx, n, prev, eps_tab, eps_corr, rng, acct, tau_mult: float = 1.5):
        d = len(disease_cols)
        self.cols, self.d, self.n_ctx = disease_cols, d, n_ctx
        y = df[LABEL_COL].values.astype(int)
        S = np.zeros((len(df), d), dtype=int)
        for j, c in enumerate(disease_cols):
            S[:, j] = df[c].map(_STATE_IDX).fillna(0).astype(int).values            # NaN -> 0 (blank)
        T = stat_finding_tables(S, y, ctx, n_ctx)
        scale = SENS_FINDING_TABLES(d) / eps_tab
        noisy = T + _lap(rng, scale, T.shape)
        T = np.where(noisy > tau_mult * scale, noisy, 0.0)
        acct.spend("find_cond", eps_tab, f"Laplace on {d} finding x label x context x state tables + threshold", scale)
        min_row = 3.0 * scale
        P = np.zeros_like(T)
        for j in range(d):
            for lab in (0, 1):
                pooled_ctx = T[j, lab].sum(0)
                pooled_all = T[j].sum((0, 1))
                for k in range(n_ctx):
                    row = T[j, lab, k]
                    if row.sum() < min_row:
                        row = pooled_ctx if pooled_ctx.sum() >= min_row else pooled_all
                    P[j, lab, k] = row / row.sum() if row.sum() > 0 else np.array([1.0, 0, 0, 0])
        self.P = P
        # co-occurrence structure per label from capped indicators
        Mc = _cap_topk((S > 0).astype(float), K_MENTION, rng)
        Pc = _cap_topk((S == _STATE_IDX[1]).astype(float), K_POSITIVE, rng)
        mom = stat_cooc_moments(Mc, Pc, y)
        scale_c = SENS_COOC / eps_corr
        acct.spend("find_corr", eps_corr, "Laplace on capped mention/positive co-occurrence moments", scale_c)
        iu = np.triu_indices(d)
        self.Rm, self.Rv = {}, {}
        for lab in (0, 1):
            n_y = max(n * (prev if lab == 1 else 1 - prev), 1.0)
            mats = []
            for A in mom[lab]:
                M = np.zeros((d, d))
                M[iu] = A + _lap(rng, scale_c, A.shape)
                M = M + M.T - np.diag(np.diag(M))
                p = np.clip(np.diag(M) / n_y, 1e-3, 1 - 1e-3)
                cov = M / n_y - np.outer(p, p)
                phi = np.clip(cov / np.sqrt(np.outer(p * (1 - p), p * (1 - p))), -1, 1)
                np.fill_diagonal(phi, 1.0)
                marg = [(np.array([0.0, 1.0]), np.array([1 - q, q])) for q in p]
                mats.append(_nearest_corr(_calibrate_latent_corr(phi, marg)))
            self.Rm[lab], self.Rv[lab] = mats
        return self

    def sample(self, labels: np.ndarray, ctx: np.ndarray, rng) -> pd.DataFrame:
        n, d = len(labels), self.d
        if d == 0:                         # custom schema without disease tags
            return pd.DataFrame(index=range(n))
        out = np.full((n, d), np.nan)
        vals = np.asarray(DISEASE_VALUE_ORDER, dtype=float)
        for lab in (0, 1):
            idx = np.where(labels == lab)[0]
            if len(idx) == 0:
                continue
            um = stats.norm.cdf(rng.multivariate_normal(np.zeros(d), self.Rm[lab], size=len(idx)))
            uv = stats.norm.cdf(rng.multivariate_normal(np.zeros(d), self.Rv[lab], size=len(idx)))
            for j in range(d):
                rows = self.P[j, lab][ctx[idx]]
                pm = 1.0 - rows[:, 0]
                V = rows[:, 1:]
                V = V / np.clip(V.sum(1, keepdims=True), 1e-12, None)
                cum = np.cumsum(V, axis=1)
                cum[:, -1] = 1.0
                pick = np.minimum((cum < uv[:, [j]]).sum(axis=1), 2)
                ment = um[:, j] < pm
                out[idx[ment], j] = vals[pick[ment]]
        return pd.DataFrame(out, columns=self.cols).astype("Int64")


# =====================================================================================
# The model
# =====================================================================================
class EHRGenDP:
    def __init__(self, epsilon, unit_rows=1, ctx_cols=(S.ctx_col,), shares=None, finding_ctx=None,
                 seed=42, verbose=True):
        self.epsilon, self.unit_rows, self.ctx_cols = float(epsilon), int(unit_rows), list(ctx_cols)
        self.shares = dict(DEFAULT_SHARES if shares is None else shares)
        self.finding_ctx, self.seed, self.verbose = finding_ctx, seed, verbose
        self.accountant = PrivacyAccountant(self.epsilon, self.unit_rows)
        self.diagnostics: dict = {}

    def _log(self, m):
        if self.verbose:
            print(m)

    def fit(self, df, disease_cols, levels, bounds_public, rng):
        n = len(df)
        self.columns, self.disease_cols, self.levels, self.n = df.columns.tolist(), disease_cols, levels, n
        acct, E = self.accountant, self.accountant.eps_row
        V = {c: pd.to_numeric(df[c], errors="coerce").fillna(0).values.astype(float) for c in NUMERIC_COLS}

        need = [c for c in PUBLIC_RANGE if c not in (bounds_public or {})]
        sh = dict(self.shares)
        if not need:
            sh["bounds"] = 0.0
        tot = sum(sh.values())
        eps = {k: E * v / tot for k, v in sh.items()}

        bounds = {c: tuple(map(float, b)) for c, b in FIXED_BOUNDS.items()}
        bounds.update({c: tuple(map(float, b)) for c, b in (bounds_public or {}).items()})
        if need:
            bounds.update(estimate_dp_bounds(V, need, eps["bounds"] / len(need), rng, acct))
        self.bounds = bounds
        self._log(f"[dp] numeric bounds: { {c: (round(b[0], 3), round(b[1], 3)) for c, b in bounds.items()} }")

        self.cat = DPCategorical().fit(df, levels, n, eps["cat_joint"], eps["cat_marg"], rng, acct)
        ctx, n_ctx = _ctx_index(df, self.ctx_cols, levels)
        self.n_ctx = n_ctx
        Vm = np.column_stack([V[c] for c in NUMERIC_COLS])
        self.num = DPNumericModel().fit(Vm, ctx, n_ctx, bounds, eps["num_marg"], eps["num_corr"], rng, acct)
        Z = self.num.scores(Vm, ctx)
        self.labels = DPLabelModels().fit(df[CATEGORICAL_COLS], Z, df[TASK_COLS], levels, n,
                                          eps["label"], eps["label_prev"], rng, acct)
        fctx_cols = self.ctx_cols if (self.finding_ctx is True or (self.finding_ctx is None and n >= 50_000)) else []
        self.fctx_cols = fctx_cols
        fctx, n_fctx = _ctx_index(df, fctx_cols, levels)
        self.findings = DPFindings().fit(df, disease_cols, fctx, n_fctx, n, self.labels.prev[LABEL_COL],
                                         eps["find_cond"], eps["find_corr"], rng, acct)
        self.diagnostics = dict(mode="context+DP", privacy=acct.table(), bounds=bounds, ctx_cols=self.ctx_cols,
                                finding_ctx_cols=fctx_cols, n_bins=self.num.n_bins, shares=sh)
        self._log(f"[dp] total epsilon spent (row level) = {acct.total_row:.4f}; privacy-unit epsilon = "
                  f"{acct.total_row * acct.unit_rows:.4f} (target {self.epsilon})")
        return self

    def sample(self, n, rng):
        cat_df = self.cat.sample(n, rng)
        ctx, _ = _ctx_index(cat_df, self.ctx_cols, self.levels)
        num_raw = self.num.sample(ctx, rng)
        num_c = apply_constraints(num_raw)
        Z = self.num.scores(num_c[NUMERIC_COLS].values.astype(float), ctx)
        task_df = self.labels.sample(cat_df, Z, rng)
        fctx, _ = _ctx_index(cat_df, self.fctx_cols, self.levels)
        dis = self.findings.sample(task_df[LABEL_COL].values, fctx, rng)
        return pd.concat([num_raw, task_df, dis, cat_df], axis=1)[self.columns].copy()


# =====================================================================================
# Public API
# =====================================================================================
def _dedupe_within(out, model, rng, value_sets, decimals=3, rounds=5):
    """Redraw rows duplicated within the synthetic table (post-processing; never looks at the real table)."""
    for _ in range(rounds):
        h = _row_hash(out, decimals)
        dup = pd.Series(h).duplicated(keep="first").values
        if not dup.any():
            break
        fresh = apply_constraints(model.sample(int(dup.sum()), rng), binary_cols=BINARY_COLS, disease_value_sets=value_sets)
        out = pd.concat([out[~dup], fresh], ignore_index=True)
    return out


def generate_dp(
    df: pd.DataFrame,
    epsilon: float,
    seed: int = 42,
    keep_missing: bool = True,
    n_rows: Optional[int] = None,
    bounds: Optional[dict] = None,
    levels: Optional[dict] = None,
    ctx_cols: Sequence[str] = (S.ctx_col,),
    shares: Optional[dict] = None,
    finding_ctx: Optional[bool] = None,
    unit_rows: int = 1,
    max_rows_per_subject: Optional[int] = None,
    dedupe_synthetic: bool = True,
    verbose: bool = True,
    return_model: bool = False,
    timing: Optional[dict] = None,
    progress_callback=None,
    **_ignored,
):
    """epsilon-DP synthetic table. Returns (synthetic_df, pre_correction_report, post_correction_report[, model]).

    bounds : optional {col: (lo, hi)} PUBLIC ranges for stay_los / icd_code_count / lab_count / anchor_year
             (anchor_age 0-120 and abnormal_lab_flags 0-1 are fixed clinical constraints). Columns not given are
             estimated from a DP histogram, which costs part of the budget.
    levels : optional {col: [levels]} PUBLIC category levels (default: read from the data - see the privacy note).
    """
    if epsilon is None or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a positive number")
    if len(TASK_COLS) < 1 or LABEL_COL not in TASK_COLS:
        raise ValueError("LABEL_COL must be in TASK_COLS")
    rng = np.random.default_rng(seed)
    df = df.copy()
    subj = getattr(S, "subject_col", None) or "subject_id"
    if max_rows_per_subject and subj in df.columns:
        df = df.sample(frac=1.0, random_state=seed).groupby(subj, sort=False).head(int(max_rows_per_subject)).reset_index(drop=True)
        unit_rows = int(max_rows_per_subject)
        if verbose:
            print(f"[dp] contribution bounding: <= {unit_rows} rows per {subj}; guarantee is per subject")
    elif unit_rows == 1 and "subject_id" in df.columns and verbose:
        print("[dp] NOTE: guarantee is per ROW. Several rows can belong to one subject; use max_rows_per_subject=k "
              "(or unit_rows=k) for a per-subject guarantee.")
    df = df.drop(columns=[c for c in ID_COLS if c in df.columns])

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
    for c in disease_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        df[c] = s.mask(s.notna() & ~s.isin(DISEASE_VALUE_ORDER))
    for c in TASK_COLS:
        df[c] = df[c].clip(0, 1).round().astype(int)
    if levels is None:
        levels = {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL_COLS}
        if verbose:
            print("[dp] NOTE: category levels were read from the data and are treated as PUBLIC schema; "
                  "pass levels= from a data dictionary if they are sensitive.")
    n_rows = int(n_rows or len(df))
    value_sets = {c: list(DISEASE_VALUE_ORDER) for c in disease_cols}

    model = EHRGenDP(epsilon, unit_rows=unit_rows, ctx_cols=ctx_cols, shares=shares, finding_ctx=finding_ctx,
                     seed=seed, verbose=verbose)
    t0 = time.perf_counter()
    model.fit(df, disease_cols, levels, bounds, rng)
    fit_seconds = time.perf_counter() - t0
    if timing is not None:
        timing["training_seconds"] = fit_seconds
    if progress_callback is not None:
        progress_callback(timing or {})
    if verbose:
        print(f"[dp] fit finished in {fit_seconds:.0f}s")

    sample_started = time.perf_counter()
    out = model.sample(n_rows, rng)
    sample_seconds = time.perf_counter() - sample_started
    if timing is not None:
        timing["generation_seconds"] = sample_seconds
    if progress_callback is not None:
        progress_callback(timing or {})
    rules = ehrgen_clinical_rules(disease_cols)
    pre_report = evaluate_clinical_validity(out, rules)
    out = apply_constraints(out, binary_cols=BINARY_COLS, disease_value_sets=value_sets)
    if dedupe_synthetic:
        out = _dedupe_within(out, model, rng, value_sets)
    out = add_derived(out, disease_cols)               # deterministic post-processing: costs no privacy budget
    post_report = evaluate_clinical_validity(out, rules)
    if not keep_missing and disease_cols:
        out[disease_cols] = out[disease_cols].fillna(0).astype(int)
    return (out, pre_report, post_report, model) if return_model else (out, pre_report, post_report)


def main(data_path=S.default_data, epsilons=(1.0, 4.0), out_dir=None, n_files=1, seed=42, ctx_cols=(S.ctx_col,),
         unit_rows=1, max_rows_per_subject=None, bounds=None, keep_missing=True, finding_ctx=None):
    out_dir = out_dir or GENERATED_DIR
    df = pd.read_csv(data_path)
    for eps in epsilons:
        folder = os.path.join(out_dir, f"eps_{eps:g}")
        os.makedirs(folder, exist_ok=True)
        for i in range(n_files):
            out, pre, post, model = generate_dp(df, epsilon=eps, seed=seed + i, keep_missing=keep_missing, bounds=bounds,
                                                ctx_cols=ctx_cols, unit_rows=unit_rows, finding_ctx=finding_ctx,
                                                max_rows_per_subject=max_rows_per_subject, return_model=True)
            path = os.path.join(folder, f"synthetic_data_{i + 1:04d}.csv")
            out.to_csv(path, index=False)
            print(f"[eps={eps:g}] wrote {len(out)} rows to {path}")
            if i == 0:
                disease_cols = infer_disease_cols(out)
                print("Discrete integrity (all 0):",
                      json.dumps(check_discrete_integrity(out, BINARY_COLS, {c: list(DISEASE_VALUE_ORDER) for c in disease_cols})))
                with open(os.path.join(folder, "dp_report.json"), "w") as f:
                    json.dump(dict(seed=seed, diagnostics=model.diagnostics, clinical_pre=pre, clinical_post=post),
                              f, indent=2, default=str)
    print("\nEvaluate each eps_* folder with Evaluate_EHR.py and plot metric vs epsilon (privacy-utility curve).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EHRGen-DP: differentially private synthetic EHR generator")
    ap.add_argument("--data", default=S.default_data)
    ap.add_argument("--epsilons", type=float, nargs="+", default=[1.0, 2.0, 4.0, 8.0, 16.0])
    ap.add_argument("--out_dir", default="DP")
    ap.add_argument("--n_files", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ctx_cols", nargs="*", default=[S.ctx_col])
    ap.add_argument("--unit_rows", type=int, default=1)
    ap.add_argument("--max_rows_per_subject", type=int, default=None)
    ap.add_argument("--bounds_json", default=None, help='public ranges, e.g. {"stay_los":[0,900],"lab_count":[0,400]}')
    ap.add_argument("--finding_ctx", action="store_true", default=None,
                    help="condition findings on the public context too (default: only when n >= 50,000)")
    ap.add_argument("--fill_missing", action="store_true")
    a = ap.parse_args()
    main(a.data, a.epsilons, a.out_dir, a.n_files, a.seed, a.ctx_cols, a.unit_rows, a.max_rows_per_subject,
         json.load(open(a.bounds_json)) if a.bounds_json and os.path.exists(a.bounds_json) else (json.loads(a.bounds_json) if a.bounds_json else None),
         keep_missing=not a.fill_missing, finding_ctx=a.finding_ctx)