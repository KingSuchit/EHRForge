"""
EHRForge - Synthetic EHR Studio
================================
A guided workspace for generating and validating synthetic electronic health records
with EHRGen, EHRGen-DP and a suite of published tabular baselines.

Run:  streamlit run app.py
Requires in the same folder: schema.py, EHRGen.py, EHRGen_DP.py, baselines.py, utils.py
"""
import hashlib
import importlib
import io
import json
import sys
import time
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

import schema
import utils

APP_NAME = "EHRForge"
APP_TAGLINE = "Synthetic EHR Studio - privacy-aware, clinically grounded data generation"

st.set_page_config(page_title=f"{APP_NAME} | Synthetic EHR Studio", page_icon="🧬", layout="wide")

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    :root { --brand:#0f766e; --brand-dark:#115e59; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; }
    .block-container { max-width: 1400px; padding: 1.6rem 2.6rem 4rem; }
    [data-testid="stSidebar"] { border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] .block-container { padding: 1.5rem 1.1rem; }
    [data-testid="stMetricValue"] { color: var(--brand); font-weight: 700; }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
    .hero { background: linear-gradient(120deg,#042f2e 0%,#0f766e 55%,#14b8a6 100%);
        border-radius: 18px; padding: 1.6rem 2rem; margin-bottom: 1.1rem; color: #fff; }
    .hero h1 { margin:0; font-size: 2rem; letter-spacing:-0.03em; color:#fff; }
    .hero p { margin:.4rem 0 0; color:#ccfbf1; font-size:1.02rem; }
    .pill { display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.75rem;
        font-weight:600; background:#ccfbf1; color:#115e59; margin-right:.35rem; }
    .pill.warn { background:#fef3c7; color:#92400e; }
    .pill.priv { background:#e0e7ff; color:#3730a3; }
    .muted { color: var(--muted); font-size:.92rem; }
    .banner { background:#f0fdf4; border:1px solid #bbf7d0; border-radius:12px;
        padding:.75rem 1rem; color:#166534; margin:.4rem 0 1rem; }
    [data-testid="stRadio"] > div { gap: 1rem; }
    [data-testid="stRadio"] label { padding:.3rem .8rem; border-radius:999px; border:1px solid var(--line); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="hero"><h1>🧬 {APP_NAME}</h1><p>{APP_TAGLINE}</p></div>',
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Catalogue
# -----------------------------------------------------------------------------
ID_COLUMNS = ["subject_id", "hadm_id", "stay_id", "study_id"]   # extended by the active schema's ID columns below


def _is_raw_uci(columns):
    return {"encounter_id", "patient_nbr", "readmitted", "diag_1", "admission_type_id"} <= set(columns)


@st.cache_data(show_spinner="Converting the raw Diabetes 130 file to the EHRForge model table…")
def _prepare_uci(file_bytes):
    """Raw UCI diabetic_data.csv -> model table (same as prepare_diabetes130.py; all encounters, no filtering)."""
    import os
    import tempfile
    from prepare_diabetes130 import prepare
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = os.path.join(tmp, "raw.csv"), os.path.join(tmp, "Diabetes130.csv")
        with open(src, "wb") as f:
            f.write(file_bytes)
        prepare(src, dst)
        with open(dst, "rb") as f:
            return f.read()


def _reload_modules():
    for m in ("EHRGen_DP", "EHRGen", "baselines", "utils"):
        sys.modules.pop(m, None)


def _activate_custom(spec, frame):
    """Register the user's role assignment as schema 'custom' (rebuilt whenever the assignment changes) and reload the
    modules that bind column lists at import time."""
    global utils, ID_COLUMNS
    key = hashlib.md5((spec.to_json() + str(len(frame))).encode()).hexdigest()
    if st.session_state.get("custom_key") != key or schema.S.name != "custom":
        _reload_modules()
        schema.build_schema(frame, spec)
        schema.use("custom")
        utils = importlib.import_module("utils")
        st.session_state.custom_key = key
    ID_COLUMNS = list(dict.fromkeys(["subject_id", "hadm_id", "stay_id", "study_id"] + list(schema.S.id_cols)))
    return schema.S


DATASET_TYPES = {
    "auto": "Auto-detect from the CSV header",
    "mimic_cxr": "MIMIC-IV chest X-ray (admissions + CheXpert findings)",
    "diabetes130": "Diabetes 130-US hospitals (readmission)",
    "custom": "Custom / other table (choose roles yourself)",
}


def _activate_schema(columns, force=None):
    """Pick the dataset schema (schema.py) that matches the uploaded CSV's header. The generator / evaluator modules bind
    their column lists at import time, so when the schema changes they are dropped from sys.modules and re-imported.
    Unknown tables keep the current schema (generic baselines still work; EHRGen then reports its missing columns)."""
    global utils, ID_COLUMNS
    name = force or schema.detect_schema(columns)
    if name is None and schema.S.name == "custom":         # a custom setup was removed: fall back to the default
        name = "mimic_cxr"
    st.session_state.pop("custom_key", None)
    if name and name != schema.S.name:
        _reload_modules()
        schema.use(name)
        utils = importlib.import_module("utils")
    ID_COLUMNS = list(dict.fromkeys(["subject_id", "hadm_id", "stay_id", "study_id"] + list(schema.S.id_cols)))
    return schema.S

BASELINE_LABELS = {
    "SMOTE-NC": "smote", "GAN": "gan", "WGAN": "wgan", "VAE": "vae", "CTGAN": "ctgan",
    "TVAE": "tvae", "CopulaGAN": "copulagan", "Gaussian Copula": "sdv_gc", "TabDDPM": "tabddpm",
    "ARF": "arf", "ADS-GAN": "adsgan", "PATE-GAN": "pategan", "PrivBayes": "privbayes", "GReaT": "great",
}
MODEL_INFO = {
    "EHRGen": ("Context-conditioned, schema-aware generator (recommended).", "Proposed"),
    "EHRGen-DP": ("EHRGen with formal epsilon-differential privacy.", "Proposed / DP"),
    "SMOTE-NC": ("Neighbour interpolation for mixed numeric/categorical data.", "Baseline"),
    "GAN": ("Vanilla GAN with Gumbel-softmax categoricals.", "Baseline"),
    "WGAN": ("Wasserstein GAN with gradient penalty.", "Baseline"),
    "VAE": ("Variational autoencoder over a mixed-type encoding.", "Baseline"),
    "CTGAN": ("Conditional tabular GAN (Xu et al., 2019).", "Baseline"),
    "TVAE": ("Tabular VAE (Xu et al., 2019).", "Baseline"),
    "CopulaGAN": ("GAN combined with copula-based dependency modelling.", "Baseline"),
    "Gaussian Copula": ("Fast statistical baseline (SDV).", "Baseline"),
    "TabDDPM": ("Tabular diffusion model; accurate but compute-heavy.", "Baseline"),
    "ARF": ("Adversarial random forests.", "Baseline"),
    "ADS-GAN": ("Privacy-aware GAN for clinical data.", "Baseline / Privacy"),
    "PATE-GAN": ("Differentially private GAN via teacher ensembles.", "Baseline / DP"),
    "PrivBayes": ("Differentially private Bayesian network.", "Baseline / DP"),
    "GReaT": ("LLM fine-tuned on serialised rows (GPU recommended).", "Baseline"),
}
EHRGEN_PROFILES = {
    "utility": ("Utility", "Maximises fidelity and subgroup detail."),
    "balanced": ("Balanced (recommended)", "Balances fidelity, smoothing and memorisation risk."),
    "private": ("Private", "More smoothing and stronger rare-category pooling."),
}
STEPS = ["1 · Data", "2 · Configure", "3 · Generate", "4 · Review"]

DEFAULT_CFG = dict(n_rows=None, seed=42, profile="balanced", epsilon=1.0, neighbors=5, epochs=100,
                   batch_size=256, ddpm_iter=500, cpu=True, eval_split=0.30, strict_holdout=True, constraints={},
                   great_llm="distilgpt2", great_max_length=512, max_rows_subject=0)


# -----------------------------------------------------------------------------
# State helpers
# -----------------------------------------------------------------------------
def _init_state():
    st.session_state.setdefault("cfg", dict(DEFAULT_CFG))
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("workflow_step", STEPS[0])


def _reset_for_upload(file_bytes):
    key = hashlib.md5(file_bytes).hexdigest()
    if st.session_state.get("file_key") != key:
        st.session_state.file_key = key
        for k in ("generated", "metrics", "evaluation_real", "run_info"):
            st.session_state[k] = None
        st.session_state.pop("role_spec_json", None)
        st.session_state.timing_state = {}
        st.session_state.cfg = dict(DEFAULT_CFG)
        st.session_state.history = []
        st.session_state.workflow_step = STEPS[0]


def _goto(step):
    st.session_state.workflow_step = step


def _request_generation():
    st.session_state.pending_generate = True
    st.session_state.workflow_step = STEPS[2]


@st.cache_data(show_spinner=False)
def _read_csv(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes), low_memory=False)


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)


def _render_timing(panel, t):
    """Sidebar timing panel: Training / Sampling / Evaluation / Total ('-' until known)."""
    def line(label, val, suffix=""):
        st.caption(f"{label}: **{val:.2f}s**{suffix}" if val is not None else f"{label}: **-**")

    with panel.container():
        st.divider()
        st.markdown("#### Latest run timing")
        if t.get("combined_seconds") is not None:
            line("Training", t["combined_seconds"], " (training + sampling, one library call)")
            st.caption("Sampling: **included above**")
        else:
            line("Training", t.get("training_seconds"))
            line("Sampling", t.get("generation_seconds"))
        line("Evaluation", t.get("evaluation_seconds"))
        line("Total", t.get("total_seconds"))


@contextmanager
def _track_ehrgen(timing, callback):
    """Time EHRGen's fit() and sample() (incl. copy-repair redraws) without modifying EHRGen.py."""
    import EHRGen
    cls = EHRGen.EHRGenModel
    orig_fit, orig_sample = cls.fit, cls.sample

    def fit(self, *a, **k):
        t0 = time.perf_counter()
        out = orig_fit(self, *a, **k)
        timing["training_seconds"] = time.perf_counter() - t0
        callback(timing)
        return out

    def sample(self, *a, **k):
        t0 = time.perf_counter()
        out = orig_sample(self, *a, **k)
        timing["generation_seconds"] = timing.get("generation_seconds", 0.0) + time.perf_counter() - t0
        callback(timing)
        return out

    cls.fit, cls.sample = fit, sample
    try:
        yield
    finally:
        cls.fit, cls.sample = orig_fit, orig_sample


def _ehrgen_missing(frame):
    try:
        import EHRGen
    except Exception:
        return ["(EHRGen.py not importable)"]
    required = set(EHRGen.NUMERIC_COLS + EHRGen.TASK_COLS + EHRGen.CATEGORICAL_COLS)
    return sorted(required - set(frame.columns))


# -----------------------------------------------------------------------------
# Column constraints (unchanged behaviour, tidier layout)
# -----------------------------------------------------------------------------
def _numeric_constraints(frame, columns):
    out = {}
    for c in columns:
        v = pd.to_numeric(frame[c], errors="coerce").dropna()
        if v.empty:
            continue
        lo, hi = float(v.min()), float(v.max())
        if lo == hi:
            out[c] = {"type": "numeric", "min": lo, "max": hi, "enforce": True}
            continue
        left, right = st.slider(f"{c} range", lo, hi, (lo, hi), key=f"range_{c}")
        out[c] = {"type": "numeric", "min": left, "max": right,
                  "enforce": st.checkbox(f"Enforce {c} range", True, key=f"enf_num_{c}")}
    return out


def _categorical_constraints(frame, columns):
    out = {}
    for c in columns:
        top = frame[c].value_counts(normalize=True, dropna=False).head(20)
        labels = ["<missing>" if pd.isna(x) else str(x) for x in top.index]
        chosen = st.multiselect(f"Allowed {c} values", labels, default=labels, key=f"allowed_{c}")
        allowed = [top.index[labels.index(x)] for x in chosen]
        probs = None
        if allowed:
            with st.expander(f"Sampling probabilities for {c}", expanded=False):
                cols = st.columns(min(4, len(allowed)))
                raw = []
                for i, val in enumerate(allowed):
                    d = float(top.get(val, 0)) or 1.0 / len(allowed)
                    raw.append(cols[i % len(cols)].number_input(f"P: {val}", 0.0, 1.0, d, key=f"prob_{c}_{i}"))
                arr = np.asarray(raw, dtype=float)
                if arr.sum() > 0:
                    probs = (arr / arr.sum()).tolist()
        out[c] = {"type": "categorical", "allowed": allowed, "probs": probs,
                  "resample": st.checkbox(f"Apply probabilities to {c}", True, key=f"res_{c}"),
                  "enforce": st.checkbox(f"Enforce {c} values", True, key=f"enf_cat_{c}")}
    return out


def _constraint_builder(frame, numeric_options, categorical_options):
    constraints = {}
    t_num, t_cat = st.tabs(["Numerical", "Categorical"])
    with t_num:
        pick = st.selectbox("Column", ["- none -"] + numeric_options, key="cons_num")
        if pick != "- none -":
            constraints.update(_numeric_constraints(frame, [pick]))
    with t_cat:
        pick = st.selectbox("Column", ["- none -"] + categorical_options, key="cons_cat")
        if pick != "- none -":
            constraints.update(_categorical_constraints(frame, [pick]))
    return constraints


def _apply_constraints(frame, constraints, seed):
    out, rng = frame.copy(), np.random.default_rng(seed)
    for col, rule in constraints.items():
        if not rule.get("enforce") or col not in out.columns:
            continue
        if rule["type"] == "numeric":
            out[col] = pd.to_numeric(out[col], errors="coerce").clip(lower=rule["min"], upper=rule["max"])
            continue
        allowed, probs = rule.get("allowed") or [], rule.get("probs")
        if not allowed:
            continue
        vals = out[col].to_numpy(copy=True)
        if rule.get("resample") and probs:
            out[col] = rng.choice(allowed, size=len(vals), p=probs)
            continue
        bad = ~pd.Series(vals).isin(allowed).to_numpy()
        if bad.any():
            vals[bad] = rng.choice(allowed, size=int(bad.sum()), p=probs)
            out[col] = vals
    return out


def _schema_rules(real, synth):
    """Dataset-specific clinical rules (e.g. readmission after in-hospital death) for a non-default schema, plus the
    generic range rules. Returns None for the default MIMIC schema so its behaviour is unchanged."""
    S = schema.S
    if S.name == "mimic_cxr" or S.label_col not in real.columns:
        return None
    findings = [c for c in (S.finding_cols or []) if c in synth.columns]
    rules = list(S.rule_factory(findings, utils.ClinicalRule))
    numeric = [c for c in S.numeric_cols if c in real.columns]
    rules += utils.default_clinical_rules(real, numeric, None, [])
    return rules


def _dp_levels(frame, constraints):
    import EHRGen
    levels = {c: sorted(frame[c].dropna().astype(str).unique()) for c in EHRGen.CATEGORICAL_COLS if c in frame.columns}
    for c, r in constraints.items():
        if r.get("type") == "categorical" and r.get("enforce") and r.get("allowed"):
            levels[c] = [str(v) for v in r["allowed"]]
    return levels


def _split_holdout(frame, frac, seed):
    """Stratified (on the label, when present) train/hold-out split of the real table."""
    from sklearn.model_selection import train_test_split
    label = schema.S.label_col if schema.S.label_col in frame.columns else None
    strat = frame[label] if label is not None and frame[label].nunique() > 1 else None
    subj = getattr(schema.S, "subject_col", None)
    if subj and subj in frame.columns and frame[subj].nunique() < len(frame):      # patient-disjoint split
        from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
        try:
            k = max(2, int(round(1 / frac)))
            idx = next(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(frame, strat, frame[subj]))
        except Exception:
            idx = next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed).split(frame, groups=frame[subj]))
        return frame.iloc[idx[0]].reset_index(drop=True), frame.iloc[idx[1]].reset_index(drop=True)
    try:
        tr, ho = train_test_split(frame, test_size=frac, random_state=seed, stratify=strat)
    except ValueError:
        tr, ho = train_test_split(frame, test_size=frac, random_state=seed)
    return tr.reset_index(drop=True), ho.reset_index(drop=True)


# -----------------------------------------------------------------------------
# Generation
# -----------------------------------------------------------------------------
def _generate(model, frame, cfg, timing, callback):
    n_rows, seed, constraints = int(cfg["n_rows"]), int(cfg["seed"]), cfg["constraints"]
    t0 = time.perf_counter()
    if model in BASELINE_LABELS:
        from baselines import MODELS, make_prep, m_smote, set_seed
        base = frame.drop(columns=[c for c in ID_COLUMNS if c in frame.columns])
        prep = make_prep(base, cat_threshold=20)
        args = type("BaselineArgs", (), dict(
            batch_size=int(cfg["batch_size"]), epochs=int(cfg["epochs"]),
            ddpm_iter=int(cfg["ddpm_iter"]), cpu=bool(cfg["cpu"]),
            great_llm=str(cfg.get("great_llm", "distilgpt2")),
            great_max_length=int(cfg.get("great_max_length", 512)),
        ))()
        set_seed(seed)
        dp = prep.transform(base)
        if model == "SMOTE-NC":
            gen = m_smote(dp, prep, n_rows, seed, args, k=int(cfg["neighbors"]))
        else:
            gen = MODELS[BASELINE_LABELS[model]](dp, prep, n_rows, seed, args)
        gen = _apply_constraints(prep.inverse(gen), constraints, seed)
        timing["combined_seconds"] = time.perf_counter() - t0
        callback(timing)
        return gen, base, timing
    import EHRGen
    eval_real = frame.drop(columns=[c for c in EHRGen.ID_COLS if c in frame.columns])
    if model == "EHRGen-DP":
        from EHRGen_DP import generate_dp
        gen, _, _ = generate_dp(frame, epsilon=float(cfg["epsilon"]), seed=seed, keep_missing=True, n_rows=n_rows,
                                levels=_dp_levels(frame, constraints), timing=timing, progress_callback=callback,
                                max_rows_per_subject=(int(cfg["max_rows_subject"]) if cfg.get("max_rows_subject") else None))
    else:
        with _track_ehrgen(timing, callback):
            gen, _, _ = EHRGen.generate(frame, seed=seed, keep_missing=True, n_rows=n_rows, profile=cfg["profile"])
    return _apply_constraints(gen, constraints, seed), eval_real, timing


# -----------------------------------------------------------------------------
# Metric helpers
# -----------------------------------------------------------------------------
def _flatten(metrics):
    rows = []

    def walk(cat, prefix, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(cat, f"{prefix} / {k}" if prefix else str(k), v)
        else:
            rows.append({"Category": cat, "Metric": prefix, "Value": obj})

    for cat, body in metrics.items():
        walk(cat, "", body)
    return pd.DataFrame(rows)


def _headline(metrics):
    stat = metrics.get("Statistical Similarity", {})
    ks = [v for k, v in stat.items() if k.startswith("KS ") and isinstance(v, (int, float))]
    tstr = []
    for task, by_clf in metrics.get("Predictive Utility", {}).items():
        if isinstance(by_clf, dict):
            for m in by_clf.values():
                if isinstance(m, dict) and isinstance(m.get("TSTR AUC"), (int, float)):
                    tstr.append(m["TSTR AUC"])
    fair = [v for k, v in metrics.get("Fairness", {}).items() if "(synth)" in k and isinstance(v, (int, float))]
    priv = metrics.get("Privacy and Diversity", {})
    clin = metrics.get("Clinical Validity", {}).get("Clinical Constraint Violation Rate (overall)")
    return {
        "Mean KS": float(np.mean(ks)) if ks else None,
        "Corr. matrix distance": metrics.get("Structural Fidelity", {}).get("Correlation Matrix Distance"),
        "Mean TSTR AUC": float(np.mean(tstr)) if tstr else None,
        "Mean parity gap": float(np.mean(fair)) if fair else None,
        "MIA AUC": priv.get("MIA Attack AUC"),
        "DCR mean": priv.get("DCR mean"),
        "Exact duplicates": priv.get("Exact Duplicate Rate"),
        "Clinical violations": clin,
    }


fragment = getattr(st, "fragment", lambda f: f)   # Streamlit >= 1.37: reruns only this block on widget changes
REVIEW_VIEWS = ["Synthetic sample", "Metrics", "Distributions", "Correlation", "Categories", "Wasserstein", "Run history"]


@st.cache_data(show_spinner=False)
def _profile(file_bytes):
    df = _read_csv(file_bytes)
    summary = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing %": (df.isna().mean() * 100).round(2),
                            "unique": df.nunique(dropna=True)})
    return dict(missing=float(df.isna().mean().mean()), summary=summary)


def _png(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _cached_pngs(run_id, kind, build):
    """Render a plot group once per run, keep PNG bytes; reruns just re-display them."""
    cache = st.session_state.setdefault("plot_cache", {})
    key = (run_id, kind)
    if key not in cache:
        with st.spinner(f"Rendering {kind.lower()}…"):
            out = build()
            figs = [] if out is None else (list(out.values()) if isinstance(out, dict) else [out])
            cache[key] = [_png(f) for f in figs]
    return cache[key]


def _show_pngs(pngs, per_row=2):
    if not pngs:
        st.caption("Nothing to plot for this selection.")
        return
    for i in range(0, len(pngs), per_row):
        cols = st.columns(per_row)
        for c, png in zip(cols, pngs[i:i + per_row]):
            c.image(png, width="stretch")


_POS_WORDS = {"yes", "true", "positive", "present", "pos", "y", "1", "1.0", "abnormal", "detected"}
_NEG_WORDS = {"no", "false", "negative", "absent", "neg", "n", "0", "0.0", "normal", "none"}
_UNC_WORDS = {"uncertain", "unclear", "maybe", "possible", "unknown", "-1", "-1.0"}


def _guess_state(v):
    t = str(v).strip().lower()
    if t in _POS_WORDS:
        return "1  (positive)"
    if t in _NEG_WORDS:
        return "0  (recorded, negative)"
    if t in _UNC_WORDS:
        return "-1 (uncertain)"
    return "blank (not recorded / absent)"


def _roles_table(spec):
    rows = [("Label (binary outcome, TSTR target)", spec.label_col + (f"  (positive = {spec.label_positive})" if spec.label_positive else "")),
            ("Regression / time-to-event output", spec.los_col or "-"),
            ("Disease tags (multi-state findings)", ", ".join(spec.finding_cols) or "-"),
            ("Numeric columns", ", ".join(spec.numeric_cols) or "-"),
            ("Categorical columns", ", ".join(spec.categorical_cols) or "-"),
            ("Sensitive groups (fairness)", ", ".join(spec.sensitive_cols) or "-"),
            ("Patient identifier", spec.subject_col or "-"),
            ("DP context column", spec.ctx_col or "-"),
            ("Excluded / identifier columns", ", ".join(spec.id_cols) or "-"),
            ("Extra downstream outputs kept", ", ".join(spec.extra_targets) or "-")]
    return pd.DataFrame(rows, columns=["Role", "Columns"])


def _dataset_setup(raw_df, role_spec):
    """Guided column-role assignment for any table: label, disease tags, regression output, patient id, sensitive groups."""
    cols = list(raw_df.columns)
    fk = st.session_state.get("file_key")
    base = role_spec or schema.suggest_roles(raw_df)
    if st.session_state.get("rs_init") != fk:                       # (re)initialise widget state for this file
        st.session_state.rs_init = fk
        for k, v in dict(rs_label=base.label_col or None, rs_los=base.los_col or "(none)", rs_find=base.finding_cols,
                         rs_num=base.numeric_cols, rs_cat=base.categorical_cols, rs_sens=base.sensitive_cols,
                         rs_subj=base.subject_col or "(none)", rs_ctx=base.ctx_col or "(none)",
                         rs_excl=base.id_cols, rs_extra=base.extra_targets).items():
            st.session_state[k] = v
        st.session_state.pop("rs_pos", None)
        if base.label_positive is not None:
            st.session_state["rs_pos"] = base.label_positive
    known = schema.detect_schema(cols) is not None
    with st.expander("⚙️ Dataset setup · choose the label, disease tags, outputs and column roles",
                     expanded=(role_spec is None and (not known or st.session_state.get("dataset_type") == "custom"))):
        if role_spec is not None:
            st.success("A custom setup is active: the roles below drive EHRGen, the baselines and the evaluation.")
        elif known:
            st.caption(f"The registered schema **{active_schema.name}** was detected automatically. Open this panel to "
                       "override the roles for this table; leave it as is to keep the registered schema.")
        else:
            st.caption("No registered schema matches this table. Assign the roles below (a starting guess is pre-filled); "
                       "EHRGen then runs on any table with a binary outcome.")
        up = st.file_uploader("Load a saved setup (JSON)", type=["json"], key="rs_upload")
        if up is not None and st.session_state.get("rs_loaded") != up.name + str(up.size):
            try:
                ld = schema.RoleSpec.from_json(up.getvalue().decode("utf-8"))
                st.session_state.rs_loaded = up.name + str(up.size)
                for k, v in dict(rs_label=ld.label_col, rs_los=ld.los_col or "(none)", rs_find=ld.finding_cols,
                                 rs_num=ld.numeric_cols, rs_cat=ld.categorical_cols, rs_sens=ld.sensitive_cols,
                                 rs_subj=ld.subject_col or "(none)", rs_ctx=ld.ctx_col or "(none)", rs_excl=ld.id_cols,
                                 rs_extra=ld.extra_targets, rs_pos=ld.label_positive).items():
                    st.session_state[k] = v
                st.session_state.rs_map = {str(k): v for k, v in ld.finding_map.items()}
                st.rerun()
            except Exception as e:
                st.error(f"Could not read that setup: {e}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Outcomes (downstream tasks)**")
            if st.session_state.get("rs_label") not in cols:
                st.session_state["rs_label"] = cols[0]
            label = st.selectbox("Label · binary outcome (classification target, TSTR)", cols, key="rs_label")
            lv = raw_df[label].dropna().unique().tolist()
            pos = None
            nonbin = not (set(pd.to_numeric(pd.Series(lv), errors="coerce").dropna()) <= {0, 1} and len(lv) <= 2
                          and pd.to_numeric(pd.Series(lv), errors="coerce").notna().all())
            if nonbin and len(lv) <= 50:
                opts = [str(v) for v in sorted(lv, key=str)]
                if str(st.session_state.get("rs_pos")) not in opts:           # default: the rarer class is the positive one
                    st.session_state["rs_pos"] = str(raw_df[label].astype(str).value_counts().idxmin())
                pos = st.selectbox("Positive class (counts as 1)", opts, key="rs_pos")
            los_opts = ["(none)"] + [c for c in cols if pd.api.types.is_numeric_dtype(raw_df[c])]
            los = st.selectbox("Regression / time-to-event output (e.g. length of stay)", los_opts, key="rs_los",
                               help="Used for regression utility and the survival-style metrics. Must be numeric and positive.")
            extra = st.multiselect("Extra downstream outputs to keep in the table", [c for c in cols if c != label],
                                   key="rs_extra", help="Kept as ordinary columns and listed in the saved setup.")
            st.markdown("**Disease tags**")
            find = st.multiselect("Disease / finding tag columns (multi-state: blank, 0, −1, 1)",
                                  [c for c in cols if c != label], key="rs_find",
                                  help="E.g. CheXpert findings or medication flags. Numeric −1/0/1 columns need no mapping.")
            textual = [c for c in find if not pd.api.types.is_numeric_dtype(raw_df[c])]
            fmap = {}
            if textual:
                vals = sorted({str(v).strip() for c in textual for v in raw_df[c].dropna().unique()}, key=str)[:30]
                st.caption("Map the text values of the tag columns to states:")
                saved = st.session_state.get("rs_map", {})
                mc = st.columns(3)
                for i, v in enumerate(vals):
                    keys = list(schema.FINDING_STATES)
                    dflt = saved.get(v)
                    dflt = next((k for k, s_ in schema.FINDING_STATES.items() if s_ == dflt), None) if v in saved else _guess_state(v)
                    choice = mc[i % 3].selectbox(f"“{v}”", keys, index=keys.index(dflt or "blank (not recorded / absent)"),
                                                 key=f"rs_map_{fk}_{i}")
                    fmap[v] = schema.FINDING_STATES[choice]
        with c2:
            st.markdown("**Other column roles**")
            rest = [c for c in cols if c != label]
            num = st.multiselect("Numeric columns", rest, key="rs_num")
            cat = st.multiselect("Categorical columns", rest, key="rs_cat")
            sens = st.multiselect("Sensitive groups (fairness diagnostics)", cat or rest, key="rs_sens")
            subj_opts = ["(none)"] + cols
            subj = st.selectbox("Patient identifier (patient-disjoint hold-out, per-patient DP cap)", subj_opts, key="rs_subj")
            ctx_opts = ["(none)"] + cat
            if st.session_state.get("rs_ctx") not in ctx_opts:
                st.session_state["rs_ctx"] = "(none)"
            ctx = st.selectbox("Public context column for EHRGen-DP", ctx_opts, key="rs_ctx")
            excl = st.multiselect("Excluded / identifier columns (not generated)", cols, key="rs_excl")
        spec = schema.RoleSpec(
            name="custom", label_col=label, label_positive=pos, los_col=None if los == "(none)" else los,
            finding_cols=list(find), finding_map=fmap, numeric_cols=list(num), categorical_cols=list(cat),
            sensitive_cols=list(sens), id_cols=list(excl), subject_col=None if subj == "(none)" else subj,
            ctx_col=None if ctx == "(none)" else ctx, extra_targets=list(extra))
        if spec.los_col and spec.los_col not in spec.numeric_cols and spec.los_col not in spec.id_cols:
            spec.numeric_cols = spec.numeric_cols + [spec.los_col]
        if spec.subject_col and spec.subject_col not in spec.id_cols:
            spec.id_cols = spec.id_cols + [spec.subject_col]
        for c in spec.extra_targets:                                  # extra outputs stay as ordinary columns
            if not any(c in L for L in (spec.numeric_cols, spec.categorical_cols, spec.finding_cols, spec.id_cols)):
                (spec.numeric_cols if pd.api.types.is_numeric_dtype(raw_df[c]) and raw_df[c].nunique() > 6 else spec.categorical_cols).append(c)
        err, warn = schema.validate_roles(raw_df, spec)
        for e in err:
            st.error(e)
        for w in warn:
            st.warning(w)
        if not err:
            st.dataframe(_roles_table(spec), hide_index=True, width="stretch")
        b = st.columns([1, 1, 1, 3])
        if b[0].button("Apply setup", type="primary", disabled=bool(err)):
            st.session_state.role_spec_json = spec.to_json()
            for k in ("generated", "metrics", "evaluation_real", "run_info"):
                st.session_state[k] = None
            st.rerun()
        if role_spec is not None and b[1].button("Reset to automatic"):
            st.session_state.pop("role_spec_json", None)
            st.rerun()
        b[2].download_button("⬇ Save setup (JSON)", spec.to_json().encode("utf-8"), "ehrforge_setup.json", "application/json",
                             disabled=bool(err))


@fragment
def _data_views(df, summary):
    view = st.radio("View", ["Preview", "Column summary"], horizontal=True, key="data_view", label_visibility="collapsed")
    if view == "Preview":
        cols = st.multiselect("Columns", df.columns.tolist(), default=df.columns.tolist()[:8])
        rows = st.slider("Rows", 5, min(100, max(6, len(df))), 10)
        st.dataframe(df[cols].head(rows), width="stretch", hide_index=True)
    else:
        st.dataframe(summary, width="stretch")


@fragment
def _review_views(generated, eval_real, metrics, info):
    """Only the selected view is computed; widget changes rerun just this fragment."""
    view = st.radio("View", REVIEW_VIEWS, horizontal=True, key="review_view", label_visibility="collapsed")
    run_id = info["id"]
    plot_num = eval_real.select_dtypes(include=[np.number]).columns.tolist()[:12]
    plot_cat = eval_real.select_dtypes(exclude=[np.number]).columns.tolist()[:12]
    if view == "Synthetic sample":
        cols = st.multiselect("Columns", generated.columns.tolist(), default=generated.columns.tolist()[:8], key="rev_cols")
        rows = st.slider("Rows", 5, min(100, max(6, len(generated))), 15, key="rev_rows")
        st.dataframe(generated[cols].head(rows), width="stretch", hide_index=True)
    elif view == "Metrics":
        flat = info["flat"]
        cat = st.selectbox("Category", ["All"] + flat["Category"].unique().tolist(), key="rev_cat")
        st.dataframe(flat if cat == "All" else flat[flat["Category"] == cat], width="stretch", hide_index=True)
        st.caption(f"Model {info['model_seconds']:.1f}s · evaluation {info['eval_seconds']:.1f}s")
    elif view == "Distributions":
        _show_pngs(_cached_pngs(run_id, "Distributions",
                                lambda: utils.plot_distributions_figures(eval_real, generated, plot_num)))
    elif view == "Correlation":
        _show_pngs(_cached_pngs(run_id, "Correlation",
                                lambda: utils.plot_correlation_heatmap_figure(eval_real, generated, plot_num)), per_row=1)
    elif view == "Categories":
        _show_pngs(_cached_pngs(run_id, "Categories",
                                lambda: utils.plot_categorical_figures(eval_real, generated, plot_cat)))
    elif view == "Wasserstein":
        _show_pngs(_cached_pngs(run_id, "Wasserstein",
                                lambda: utils.plot_wasserstein_figure(eval_real, generated, plot_num)), per_row=1)
    else:
        if st.session_state.history:
            hist = pd.DataFrame(st.session_state.history)
            st.dataframe(hist, width="stretch", hide_index=True)
            st.download_button("⬇ History CSV", hist.to_csv(index=False).encode("utf-8"), "run_history.csv", "text/csv")
        else:
            st.caption("Runs in this session appear here for side-by-side comparison.")


# -----------------------------------------------------------------------------
# App
# -----------------------------------------------------------------------------
_init_state()

with st.sidebar:
    st.markdown(f"### 🧬 {APP_NAME}")
    st.caption("Upload → configure → generate → review.")
    uploader = st.file_uploader("Upload EHR data (CSV)", type=["csv"])
    dataset_type = st.selectbox("Dataset type", list(DATASET_TYPES), key="dataset_type",
                                format_func=DATASET_TYPES.get,
                                help="Choose the dataset family so the right label, findings, constraints and clinical "
                                     "rules are used. 'Auto-detect' picks MIMIC-IV or Diabetes 130 from the column names.")
    if uploader is not None:
        st.success(f"Loaded **{uploader.name}**")
        st.caption("Processed in this local session only.")

if uploader is None:
    st.info("Upload a CSV from the sidebar to begin.")
    c = st.columns(4)
    for col, (t, d) in zip(c, [("1 · Data", "Profile shape, types and missingness."),
                               ("2 · Configure", "Pick a generator, size, seed, privacy and constraints."),
                               ("3 · Generate", "Train, sample and evaluate in one click."),
                               ("4 · Review", "Scorecards, plots, run history and downloads.")]):
        with col.container(border=True, height=140):
            st.markdown(f"**{t}**")
            st.caption(d)
    st.stop()

raw_bytes = uploader.getvalue()
converted = False
if _is_raw_uci(_read_csv(raw_bytes).columns):          # the original UCI diabetic_data.csv: convert it to the model table
    raw_bytes, converted = _prepare_uci(raw_bytes), True
_reset_for_upload(raw_bytes)
raw_df = _read_csv(raw_bytes)
_spec_json = st.session_state.get("role_spec_json") if dataset_type in ("auto", "custom") else None
if dataset_type in ("mimic_cxr", "diabetes130"):
    _cols_missing = [c for c in [schema.REGISTRY[dataset_type].label_col] + list(schema.REGISTRY[dataset_type].numeric_cols)
                     if c not in raw_df.columns]
    if _cols_missing:
        st.error(f"This table does not look like **{DATASET_TYPES[dataset_type]}**: missing {_cols_missing[:8]}"
                 f"{' ...' if len(_cols_missing) > 8 else ''}. Pick another dataset type, or choose Custom.")
        st.stop()
if _spec_json:                                         # user-defined column roles (Dataset setup)
    role_spec = schema.RoleSpec.from_json(_spec_json)
    real_df = schema.prepare_frame(raw_df, role_spec)
    active_schema = _activate_custom(role_spec, real_df)
else:
    role_spec = None
    real_df = raw_df
    active_schema = _activate_schema(real_df.columns, force=dataset_type if dataset_type in ("mimic_cxr", "diabetes130") else None)
cfg = st.session_state.cfg
if cfg["n_rows"] is None:
    cfg["n_rows"] = len(real_df)

num_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
id_cols = [c for c in real_df.columns if c.lower().endswith(("_id", "_key")) or c.lower() in {"id", "uuid"}]
cat_cols = [c for c in real_df.select_dtypes(exclude=[np.number]).columns if c not in id_cols]

with st.sidebar:
    st.divider()
    st.markdown("### Generator")
    model_options = ["EHRGen", "EHRGen-DP"] + list(BASELINE_LABELS)
    model = st.selectbox("Model", model_options, key="model_choice",
                         format_func=lambda v: "EHRGen + DP" if v == "EHRGen-DP" else v)
    desc, tag = MODEL_INFO[model]
    pill = "priv" if "DP" in tag or "Privacy" in tag else ""
    st.markdown(f'<span class="pill {pill}">{tag}</span>', unsafe_allow_html=True)
    st.caption(desc)
    timing_panel = st.empty()
    _render_timing(timing_panel, st.session_state.get("timing_state") or {})

st.radio("Workflow", STEPS, key="workflow_step", horizontal=True, label_visibility="collapsed")
step = st.session_state.workflow_step

# ---------------------------------------------------------------- 1 DATA
if step == STEPS[0]:
    st.subheader("Data profile")
    prof = _profile(raw_bytes)
    m = st.columns(5)
    m[0].metric("Rows", f"{len(real_df):,}")
    m[1].metric("Columns", len(real_df.columns))
    m[2].metric("Numeric", len(num_cols))
    m[3].metric("Categorical", len(cat_cols))
    m[4].metric("Missing cells", f"{prof['missing']:.1%}")

    _dataset_setup(raw_df, role_spec)
    if converted:
        st.info("Raw Diabetes 130 file detected and converted to the model table (ICD-9 grouped, medications as "
                "No/Steady/Down/Up, readmitted_30d label). For a patient-level split use `prepare_diabetes130.py "
                "--first_encounter_only` and upload that CSV instead.")
    if active_schema.name != "mimic_cxr":
        st.info(("Custom dataset setup active" if active_schema.name == "custom" else f"Dataset schema detected: **{active_schema.name}**") + f" (label `{active_schema.label_col}`, "
                f"length-of-stay `{active_schema.los_col}`). Column roles, constraints and clinical rules follow it.")
    if model.startswith("EHRGen"):
        missing = _ehrgen_missing(real_df)
        if missing and active_schema.name == "mimic_cxr":
            st.caption("No registered dataset schema matches this file's columns (registered: "
                       + ", ".join(schema.REGISTRY) + "). Baselines still work on any table; for EHRGen add a Schema in schema.py.")
        if missing:
            st.warning(f"{model} expects these columns, which are missing: {missing}")
        else:
            st.success("Schema check passed for EHRGen.")
    if id_cols:
        st.info(f"Identifier-like columns detected ({', '.join(id_cols)}). They are excluded from generation.")

    _data_views(real_df, prof["summary"])
    st.button("Continue to Configure →", type="primary", on_click=_goto, args=(STEPS[1],))

# ---------------------------------------------------------------- 2 CONFIGURE
elif step == STEPS[1]:
    st.subheader(f"Configure · {model}")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Core settings**")
            cfg["n_rows"] = st.number_input("Rows to generate", 1, 1_000_000, int(cfg["n_rows"]), step=100)
            cfg["seed"] = st.number_input("Random seed", 0, 2_147_483_647, int(cfg["seed"]))
            if model == "EHRGen":
                keys = list(EHRGEN_PROFILES)
                cfg["profile"] = st.selectbox("Profile", keys, index=keys.index(cfg["profile"]),
                                              format_func=lambda k: EHRGEN_PROFILES[k][0])
                st.caption(EHRGEN_PROFILES[cfg["profile"]][1])
            elif model == "EHRGen-DP":
                cfg["epsilon"] = st.number_input("Privacy budget ε", 0.01, 100.0, float(cfg["epsilon"]), step=0.1)
                st.caption("Smaller ε = stronger privacy, lower utility. The guarantee is per row unless you cap the rows "
                           "per patient below (needs a patient column in the dataset setup).")
                if getattr(schema.S, "subject_col", None) and schema.S.subject_col in real_df.columns:
                    cfg["max_rows_subject"] = st.number_input(
                        f"Max rows per patient ({schema.S.subject_col}); 0 = row-level guarantee", 0, 100,
                        int(cfg.get("max_rows_subject", 0)),
                        help="Caps each patient's contribution and scales the noise, so the guarantee covers a "
                             "patient (approximation: the capped row count is treated as public).")
            elif model == "SMOTE-NC":
                cfg["neighbors"] = st.slider("Nearest neighbours (k)", 2, 25, int(cfg["neighbors"]))
    with right:
        with st.container(border=True):
            st.markdown("**Evaluation & training**")
            cfg["eval_split"] = st.slider("Evaluation hold-out", 0.10, 0.50, float(cfg["eval_split"]), 0.05,
                                          help="Fraction of real rows reserved for TSTR/TRTS evaluation.")
            cfg["strict_holdout"] = st.checkbox(
                "Train the generator on the training split only", bool(cfg.get("strict_holdout", True)),
                help="Recommended. The hold-out is withheld from the generator, so TSTR and the membership-inference "
                     "test compare against records the model never saw. Turn off to train on all rows (metrics are then optimistic).")
            if model in BASELINE_LABELS:
                cfg["epochs"] = st.number_input("Epochs", 1, 10_000, int(cfg["epochs"]), step=10)
                cfg["batch_size"] = st.number_input("Batch size", 8, 4096, int(cfg["batch_size"]), step=8)
                if model == "TabDDPM":
                    cfg["ddpm_iter"] = st.number_input("Diffusion iterations", 10, 100_000, int(cfg["ddpm_iter"]), step=50)
                if model == "GReaT":
                    cfg["great_llm"] = st.selectbox(
                        "Base language model",
                        ["distilgpt2", "gpt2"],
                        index=["distilgpt2", "gpt2"].index(cfg.get("great_llm", "distilgpt2")),
                        help="distilgpt2 is lighter; gpt2 may require more memory."
                    )
                    cfg["great_max_length"] = st.slider(
                        "Maximum serialized row length", 128, 1024,
                        int(cfg.get("great_max_length", 512)), step=64,
                        help="Increase this for EHR tables with many columns; longer sequences use more memory."
                    )
                    st.caption("GReaT fine-tunes a language model on serialized table rows. A GPU is recommended.")
                cfg["cpu"] = st.checkbox("Force CPU", bool(cfg["cpu"]))
            else:
                st.caption("EHRGen models need no training hyper-parameters.")

    if st.toggle("Customize column constraints", value=bool(cfg["constraints"]),
                 help="Off by default so the (slow) per-column value counts are not computed unless needed."):
        with st.container(border=True):
            ignore = set(ID_COLUMNS)
            cfg["constraints"] = _constraint_builder(
                real_df, [c for c in num_cols if c not in ignore], [c for c in cat_cols if c not in ignore])
            if cfg["constraints"]:
                st.caption(f"{len(cfg['constraints'])} constraint(s) active.")
    else:
        cfg["constraints"] = {}

    b = st.columns([1, 1, 3])
    b[0].button("← Back", on_click=_goto, args=(STEPS[0],))
    b[1].button("✨ Generate", type="primary", on_click=_request_generation)

# ---------------------------------------------------------------- 3 GENERATE
elif step == STEPS[2]:
    st.subheader("Generate & evaluate")
    with st.container(border=True):
        s = st.columns(4)
        s[0].metric("Model", model)
        s[1].metric("Rows", f"{int(cfg['n_rows']):,}")
        s[2].metric("Seed", int(cfg["seed"]))
        s[3].metric("ε" if model == "EHRGen-DP" else "Profile",
                    f"{cfg['epsilon']:g}" if model == "EHRGen-DP" else cfg["profile"] if model == "EHRGen" else "-")
    run = st.button("✨ Generate synthetic EHR", type="primary") or st.session_state.pop("pending_generate", False)
    if run:
        try:
            total0 = time.perf_counter()
            timing = {}
            st.session_state.timing_state = timing

            def live(values):
                timing.update(values)
                _render_timing(timing_panel, timing)

            _render_timing(timing_panel, timing)
            with st.status(f"Running {model}…", expanded=True) as status:
                st.write("Training model and sampling rows…")
                t0 = time.perf_counter()
                holdout = None
                train_df = real_df
                if cfg.get("strict_holdout", True):
                    train_df, holdout = _split_holdout(real_df, float(cfg["eval_split"]), int(cfg["seed"]))
                    st.write(f"Hold-out: **{len(holdout):,}** rows withheld from training; "
                             f"generator trains on **{len(train_df):,}**.")
                generated, eval_real, timing = _generate(model, train_df, cfg, timing, live)
                model_seconds = time.perf_counter() - t0
                st.write(f"Generated **{len(generated):,}** rows in {model_seconds:.1f}s.")
                st.dataframe(generated.head(10), width="stretch", hide_index=True)
                st.write("Computing fidelity, utility, fairness and privacy metrics…")
                t1 = time.perf_counter()
                metrics = utils.evaluate_full(
                    eval_real, generated, test_size=float(cfg["eval_split"]),
                    clinical_rules=_schema_rules(eval_real, generated),
                    real_holdout=(holdout.drop(columns=[c for c in ID_COLUMNS if c in holdout.columns])
                                  if holdout is not None else None))
                metrics["Dataset Roles"] = {"schema": schema.S.name, "label": schema.S.label_col,
                                            "regression_output": schema.S.los_col, "disease_tags": list(schema.S.finding_cols or []),
                                            "sensitive_groups": list(schema.S.sensitive_cols), "patient_id": getattr(schema.S, "subject_col", None)}
                metrics["Evaluation Protocol"] = {
                    "Generator trained on": "training split only" if holdout is not None else "all rows",
                    "Hold-out rows": int(len(holdout)) if holdout is not None else 0,
                    "Train rows": int(len(train_df))}
                eval_seconds = time.perf_counter() - t1
                timing["evaluation_seconds"] = eval_seconds
                timing["total_seconds"] = time.perf_counter() - total0
                _render_timing(timing_panel, timing)
                status.update(label=f"Complete in {time.perf_counter() - total0:.1f}s", state="complete", expanded=False)
            st.session_state.generated, st.session_state.metrics = generated, metrics
            st.session_state.evaluation_real = eval_real
            st.session_state.run_info = dict(model=model, rows=len(generated), model_seconds=model_seconds,
                                             eval_seconds=eval_seconds, timing=timing,
                                             when=datetime.now().strftime("%H:%M:%S"), id=time.time_ns(),
                                             csv_bytes=generated.to_csv(index=False).encode("utf-8"),
                                             json_bytes=json.dumps(metrics, indent=2, default=str).encode("utf-8"),
                                             flat=_flatten(metrics).astype({"Value": str}))
            st.session_state.plot_cache = {}
            st.session_state.history.append({"Time": datetime.now().strftime("%H:%M:%S"), "Model": model,
                                             "Rows": len(generated), "Seed": int(cfg["seed"]),
                                             **{k: _fmt(v) for k, v in _headline(metrics).items()}})
            st.markdown('<div class="banner">Generation complete. Open <b>4 · Review</b> for results.</div>',
                        unsafe_allow_html=True)
            st.button("Review results →", type="primary", on_click=_goto, args=(STEPS[3],))
        except ImportError as e:
            if model == "GReaT" or "be_great" in str(e):
                st.error(
                    f"GReaT dependency missing: {e}. Install it in this terminal with "
                    "`python -m pip install be-great`, then restart Streamlit."
                )
            else:
                st.error(f"A required package is missing for {model}: {e}. Install it and retry.")
        except Exception as e:
            st.error(f"Generation failed: {type(e).__name__}: {e}")
    elif st.session_state.get("generated") is None:
        st.caption("Press Generate to train and evaluate. Larger tables and DP/diffusion models take longer.")

# ---------------------------------------------------------------- 4 REVIEW
else:
    generated = st.session_state.get("generated")
    metrics = st.session_state.get("metrics")
    if generated is None or metrics is None:
        st.info("No results yet. Run a generation first.")
        st.button("Go to Generate →", type="primary", on_click=_goto, args=(STEPS[2],))
        st.stop()
    eval_real = st.session_state.evaluation_real
    info = st.session_state.run_info
    head = _headline(metrics)

    st.subheader(f"Results · {info['model']}")
    k = st.columns(4)
    k[0].metric("Mean KS (↓)", _fmt(head["Mean KS"]), help="Average KS statistic over numeric columns.")
    k[1].metric("Corr. distance (↓)", _fmt(head["Corr. matrix distance"]))
    k[2].metric("Mean TSTR AUC (↑)", _fmt(head["Mean TSTR AUC"]), help="Train on synthetic, test on real.")
    k[3].metric("Clinical violations (↓)", _fmt(head["Clinical violations"]))
    k = st.columns(4)
    k[0].metric("Parity gap (synthetic)", _fmt(head["Mean parity gap"]))
    k[1].metric("MIA AUC (→0.5)", _fmt(head["MIA AUC"]), help="Membership-inference attack; 0.5 = no leakage.")
    k[2].metric("DCR mean (↑)", _fmt(head["DCR mean"]), help="Distance to closest real record.")
    k[3].metric("Exact duplicates (↓)", _fmt(head["Exact duplicates"], 4))

    d = st.columns([1, 1, 4])
    d[0].download_button("⬇ Synthetic CSV", info["csv_bytes"], "synthetic_ehr.csv", "text/csv", type="primary")
    d[1].download_button("⬇ Metrics JSON", info["json_bytes"], "metrics.json", "application/json")

    _review_views(generated, eval_real, metrics, info)