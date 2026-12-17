#!/usr/bin/env python3
"""
Evaluate_baselines.py - score every baseline's synthetic CSVs (one folder per model,
as written by comp.py / baselines.py) with the full Evaluate_EHR.py metric suite.

Expected layout (comp.py output):
    baselines_out/
        smote/synthetic_data_0001.csv
        ctgan/synthetic_data_0001.csv
        ctgan/synthetic_data_0002.csv     (only if --n_files > 1)
        tabddpm/synthetic_data_0001.csv
        ...

Why a separate script instead of pointing Evaluate_EHR.py at the folder?
  * Evaluate_EHR.py globs generated/*.csv (flat) and keys everything on the bare file name.
    Every baseline writes "synthetic_data_0001.csv", so results and plots from different
    models would overwrite / collide. Here every result is keyed by (Model, Run).
  * A failure in one model (missing columns, NaNs, ...) no longer kills the whole run,
    and results are saved after every file, so a crash keeps everything finished so far.

All metrics are computed by Evaluate_EHR.evaluate_one(), so the numbers are identical to
what an EHRGen file gets. Evaluate_EHR.py and utils.py must be in the same directory.

Outputs (in --out_dir, default baselines_eval/):
    baselines_evaluation_long.csv           Model, Run, Category, Metric, Detail, Value
    baselines_evaluation_wide.csv           one row per (Model, Run), one column per metric
    baselines_evaluation_by_model_mean.csv  one row per Model (mean over runs)  <- paper table
    baselines_evaluation_by_model_std.csv   std over runs (only if some model has >1 run)
    eval_status.json                        per-file status / timing / #NaNs imputed
    plots/<model>/*.png                     diagnostic plots (unless --no_plots)

Held-out protocol: Evaluate_EHR.evaluate_one() re-creates a stratified 70/30 split of --real (random_state=42).
Generate the baselines with `baselines.py --holdout` (and EHRGen with the same split, see run_rigour.py) so the 30%
test part was never seen by any generator; otherwise TSTR / MIA numbers are optimistic. The dataset schema is
auto-detected from the --real header (or set EHR_SCHEMA=diabetes130).

Examples
    python Evaluate_baselines.py
    python Evaluate_baselines.py --baselines_dir baselines_out --real Train.csv
    python Evaluate_baselines.py --models ctgan tvae smote --no_plots
    python Evaluate_baselines.py --ehrgen_dir generated      # also score EHRGen in the same tables
"""
import argparse
import json
import os
import time
import traceback
from glob import glob

import numpy as np
import pandas as pd

import sys

# Pick the dataset schema from --real BEFORE Evaluate_EHR is imported (it binds column lists at import time).
if "EHR_SCHEMA" not in os.environ:
    for _i, _t in enumerate(sys.argv):
        if _t == "--real" and _i + 1 < len(sys.argv) and os.path.isfile(sys.argv[_i + 1]):
            import schema as _schema
            _n = _schema.detect_schema(pd.read_csv(sys.argv[_i + 1], nrows=0).columns)
            if _n:
                _schema.use(_n)
                print(f"[schema] detected '{_n}' from {sys.argv[_i + 1]}")

import Evaluate_EHR as E   # reuses evaluate_one(), load_and_filter(), collapse_findings(), ...

CATEGORY_ORDER = [
    "Statistical Similarity", "Structural Fidelity", "Predictive Utility",
    "Failure / Time-to-Event Modelling", "Fairness Evaluation", "Privacy and Diversity",
    "Clinical Validity", "Rare Disease Evaluation",
]
LONG_COLS = ["Model", "Run", "Category", "Metric", "Detail", "Value"]


# -----------------------------------------------------------------------------
# Job discovery
# -----------------------------------------------------------------------------
def discover_jobs(baselines_dir, models=None, ehrgen_dir=None):
    """Return [(model_name, csv_path), ...] - EHRGen first (if requested), then one entry
    per CSV inside every <baselines_dir>/<model>/ sub-folder."""
    jobs = []
    if ehrgen_dir:
        jobs += [("EHRGen", p) for p in sorted(glob(os.path.join(ehrgen_dir, "*.csv")))]
    if not os.path.isdir(baselines_dir):
        raise FileNotFoundError(f"baselines folder not found: {baselines_dir}")
    for name in sorted(os.listdir(baselines_dir)):
        sub = os.path.join(baselines_dir, name)
        if not os.path.isdir(sub) or (models and name not in models):
            continue
        jobs += [(name, p) for p in sorted(glob(os.path.join(sub, "*.csv")))]
    if models:
        missing = [m for m in models if not any(j[0] == m for j in jobs)]
        if missing:
            print(f"[warn] no CSVs found for requested model(s): {missing}")
    return jobs


# -----------------------------------------------------------------------------
# Synthetic-file hygiene
# -----------------------------------------------------------------------------
def sanitize(synth_full, real_full):
    """Some baselines (GAN/VAE/GReaT/...) can emit NaNs or non-numeric junk in columns where
    the real data has none, and sklearn's RandomForest / KMeans crash on NaN. Coerce numeric
    columns, then fill any remaining NaN with the real median (numeric) / mode (categorical).
    The finding columns are left alone: NaN there is the legitimate 'not mentioned' state.
    Returns (clean_df, number_of_cells_filled)."""
    s, filled = synth_full.copy(), 0
    for c in E.selected_columns:
        if c in E.disease_columns:
            continue
        if c not in E.categorical_columns:
            s[c] = pd.to_numeric(s[c], errors="coerce")
        na = s[c].isna()
        if na.any():
            filled += int(na.sum())
            fill = real_full[c].mode(dropna=True).iloc[0] if c in E.categorical_columns \
                else real_full[c].median()
            s[c] = s[c].fillna(fill)
    return s, filled


# -----------------------------------------------------------------------------
# One file
# -----------------------------------------------------------------------------
def evaluate_file(model, path, real_full, real_raw, out_dir, make_plots):
    stem = os.path.splitext(os.path.basename(path))[0]
    synth_full = E.load_and_filter(path, collapse=False)          # raises if columns missing
    synth_full, n_filled = sanitize(synth_full, real_full)
    if len(synth_full) > len(real_raw):                           # same cap as Evaluate_EHR.main
        synth_full = synth_full.sample(n=len(real_raw), random_state=E.random_state).reset_index(drop=True)
    synth_raw = E.collapse_findings(synth_full)

    rows = E.evaluate_one(real_raw, synth_raw, f"{model}/{stem}", real_full=real_full, synth_full=synth_full)
    for r in rows:
        r["Model"], r["Run"] = model, stem

    if make_plots:
        try:
            plot_dir = os.path.join(out_dir, "plots", model)
            os.makedirs(plot_dir, exist_ok=True)
            E.plots_dir = plot_dir            # Evaluate_EHR's plot helpers read this module global
            E.generate_diagnostic_plots(real_raw, synth_raw, stem)
        except Exception as e:                # plots are optional - never lose metrics over them
            print(f"    [warn] plots failed for {model}/{stem}: {type(e).__name__}: {e}")
    return rows, n_filled


# -----------------------------------------------------------------------------
# Saving
# -----------------------------------------------------------------------------
def save_tables(rows, model_order, out_dir):
    if not rows:
        return
    df = pd.DataFrame(rows)[LONG_COLS]
    df["Category"] = pd.Categorical(df["Category"], categories=CATEGORY_ORDER, ordered=True)
    df["Model"] = pd.Categorical(df["Model"], categories=model_order, ordered=True)
    df = df.sort_values(["Model", "Run", "Category", "Metric", "Detail"]).reset_index(drop=True)
    df.to_csv(os.path.join(out_dir, "baselines_evaluation_long.csv"), index=False)

    df["Column"] = np.where(df["Detail"].astype(str) == "", df["Metric"].astype(str),
                            df["Metric"].astype(str) + " [" + df["Detail"].astype(str) + "]")
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

    wide = df.pivot_table(index=["Model", "Run"], columns="Column", values="Value",
                          aggfunc="first", dropna=False, observed=True)
    wide.to_csv(os.path.join(out_dir, "baselines_evaluation_wide.csv"))

    kw = dict(index="Model", columns="Column", values="Value", dropna=False, observed=True)
    live = [m for m in model_order if m in set(df["Model"].astype(str))]
    df.pivot_table(aggfunc="mean", **kw).reindex(live).to_csv(
        os.path.join(out_dir, "baselines_evaluation_by_model_mean.csv"))
    if (df.groupby("Model", observed=True)["Run"].nunique() > 1).any():
        df.pivot_table(aggfunc="std", **kw).reindex(live).to_csv(
            os.path.join(out_dir, "baselines_evaluation_by_model_std.csv"))


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", default=E.real_data_path, help="real Train.csv (default: %(default)s)")
    ap.add_argument("--baselines_dir", default="baselines_out", help="folder holding one sub-folder per model")
    ap.add_argument("--models", nargs="*", default=None, help="only evaluate these model folders")
    ap.add_argument("--ehrgen_dir", default=None,
                    help="optional: also score the EHRGen CSVs in this folder (reported as model 'EHRGen')")
    ap.add_argument("--out_dir", default="baselines_eval")
    ap.add_argument("--no_plots", action="store_true", help="skip diagnostic PNGs (much faster)")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    jobs = discover_jobs(a.baselines_dir, a.models, a.ehrgen_dir)
    if not jobs:
        raise FileNotFoundError(f"no synthetic CSVs found under {a.baselines_dir}/<model>/*.csv")
    model_order = list(dict.fromkeys(m for m, _ in jobs))
    print(f"{len(jobs)} file(s) across {len(model_order)} model(s): {model_order}")

    real_full = E.load_and_filter(a.real, collapse=False)
    real_raw = E.collapse_findings(real_full)

    all_rows, status = [], []
    for i, (model, path) in enumerate(jobs, 1):
        t0 = time.time()
        print(f"[{i}/{len(jobs)}] {model}: {path}")
        try:
            rows, n_filled = evaluate_file(model, path, real_full, real_raw, a.out_dir, not a.no_plots)
            all_rows.extend(rows)
            status.append(dict(model=model, file=path, status="ok", seconds=round(time.time() - t0, 1),
                               nan_cells_imputed=n_filled))
            note = f", {n_filled} NaN cells imputed" if n_filled else ""
            print(f"    done in {time.time() - t0:.0f}s ({len(rows)} metric rows{note})")
            save_tables(all_rows, model_order, a.out_dir)          # incremental save
        except Exception as e:
            traceback.print_exc()
            status.append(dict(model=model, file=path, status=f"FAILED: {type(e).__name__}: {e}"))
            print(f"    [FAIL] {type(e).__name__}: {e}  (continuing with next file)")
        with open(os.path.join(a.out_dir, "eval_status.json"), "w") as f:
            json.dump(status, f, indent=2)

    ok = sum(s["status"] == "ok" for s in status)
    print(f"\nFinished: {ok}/{len(jobs)} files evaluated. Tables + status written to {a.out_dir}/")
    failed = [s for s in status if s["status"] != "ok"]
    for s in failed:
        print(f"  FAILED {s['model']}: {s['file']} -> {s['status']}")


if __name__ == "__main__":
    main()
