"""
run_rigour.py - generates every synthetic table needed for the held-out, multi-seed, ablation and DP evaluation.
All generators are fitted on the 70% TRAIN part only (same split as Evaluate_EHR.py). Then evaluate each CSV.

  python run_rigour.py --data Train.csv   (Diabetes: set EHR_SCHEMA=diabetes130 and use --data Diabetes130.csv) --out_dir rigour --seeds 42 43 44 45 46
  python run_rigour.py --baselines all             # + 13 baselines.py baselines (+ PATE-GAN/PrivBayes at each eps)
  python run_rigour.py --quick            # 1 seed, no DP, for a sanity check
Arms (tag -> meaning):
  full        EHRGen v2.1 (balanced)          ablate_ctx  use_context=False (v1 independent blocks)
  utility / private  profiles                 guard       + numeric-tuple guard
  grpcal      + group label calibration       dp_e<eps>   EHRGen-DP at each epsilon
Then:  python run_rigour.py --aggregate rigour/metrics.csv   (metrics.csv: columns tag,seed,<metric...>)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (shared modules)
import argparse, json, os, time
import numpy as np, pandas as pd
import EHRGen_Enhanced as X
from schema import S
import baselines as comp   # baseline generators (same module the app uses)

ARMS = {"full": dict(), "ablate_ctx": dict(use_context=False), "utility": dict(profile="utility"),
        "private": dict(profile="private"), "guard": dict(guard_numeric_tuples=True),
        "grpcal": dict(group_calibrate=True)}

def run_baseline(name, tr, a, seed, eps=None):
    """Fit one baselines.py baseline on the 70% train part. Same Prep / model functions as baselines.py (no re-implementation)."""
    df = tr.drop(columns=[c for c in X.ID_COLS if c in tr.columns])
    prep = comp.make_prep(df, a.cat_threshold); dp = prep.transform(df)
    fn = comp.MODELS[name]
    if eps is not None:   # matched-epsilon DP baselines (synthcity plugins take `epsilon`; PATE-GAN is (eps,delta)-DP)
        fn = comp._synthcity({"pategan": "pategan", "privbayes": "privbayes"}[name], lambda _a: dict(epsilon=eps))
    comp.set_seed(seed)
    syn = prep.inverse(fn(dp, prep, len(df), seed, a))
    assert list(syn.columns) == list(df.columns) and len(syn) == len(df)
    return syn


def _single(out_dir, tag, model, seed, eps, epochs, batch_size, ddpm_iter, cpu, cat_threshold):
    """Child-process entry: fit ONE baseline and write its CSV (a CUDA device-side assert then dies with the child)."""
    import argparse
    a = argparse.Namespace(epochs=epochs, batch_size=batch_size, ddpm_iter=ddpm_iter, cpu=cpu, cat_threshold=cat_threshold)
    tr = pd.read_csv(f"{out_dir}/real_train.csv")
    run_baseline(model, tr, a, seed, eps).to_csv(f"{out_dir}/{tag}_s{seed_out(seed)}.csv", index=False)


def seed_out(seed):          # a retry seed (>=1000 offset) is still stored under its ORIGINAL seed label
    return seed % 1000


def generate_baselines(data, out_dir, seeds, models, dp_models, eps, epochs=300, batch_size=500, ddpm_iter=1000,
                       cpu=False, cat_threshold=15, retry_offset=1000):
    """Baselines on the SAME 70% train split, same seeds -> <out_dir>/base_<model>_s<seed>.csv.
    Every fit runs in its own subprocess: one crashing model (e.g. a CUDA device-side assert, which poisons the whole
    CUDA context) can no longer take down every model after it. A failed seed is retried once with seed+retry_offset
    and the substitution is recorded in baseline_failures.json (disclose it in the paper). Resumable."""
    import subprocess, sys
    jobs = [(f"base_{m}", m, None) for m in models] + [(f"base_{m}_e{e:g}", m, e) for m in dp_models for e in eps]
    fp = f"{out_dir}/baseline_failures.json"
    log = json.load(open(fp)) if os.path.exists(fp) else {}
    for tag, m, e in jobs:
        for s in seeds:
            p = f"{out_dir}/{tag}_s{s}.csv"
            if os.path.exists(p): continue
            for attempt_seed in (s, s + retry_offset):
                t0 = time.time()
                cmd = [sys.executable, os.path.abspath(__file__), "--single", tag, m, str(attempt_seed),
                       "none" if e is None else str(e), "--out_dir", out_dir, "--epochs", str(epochs),
                       "--ddpm_iter", str(ddpm_iter)] + (["--cpu"] if cpu else [])
                r = subprocess.run(cmd)
                if r.returncode == 0 and os.path.exists(p):
                    print(f"{tag} s{s}: ok seed_used={attempt_seed} {time.time()-t0:.0f}s", flush=True)
                    if attempt_seed != s: log[f"{tag}_s{s}"] = f"retried with seed {attempt_seed} after failure"
                    break
                log[f"{tag}_s{attempt_seed}"] = f"FAILED (exit {r.returncode})"
                print(f"[FAIL] {tag} seed {attempt_seed}", flush=True)
            json.dump(log, open(fp, "w"), indent=2)


def generate_all(data, out_dir, seeds, eps, arms, fit_on="train"):
    os.makedirs(out_dir, exist_ok=True)
    full = pd.read_csv(data); tr, te = X.split_real(full)
    tr.to_csv(f"{out_dir}/real_train.csv", index=False); te.to_csv(f"{out_dir}/real_test.csv", index=False)
    tr.to_csv(f"{out_dir}/ref_real_s0.csv", index=False)   # reference row: real train data scored as if synthetic
    fit = tr if fit_on == "train" else full
    jobs = [(a, ARMS[a], None) for a in arms] + [(f"dp_e{e:g}", {}, e) for e in eps]
    for tag, kw, e in jobs:
        for s in seeds:
            p = f"{out_dir}/{tag}_s{s}.csv"
            if os.path.exists(p): continue
            t0 = time.time()
            out, *_ = X.generate_enhanced(fit, seed=s, epsilon=e, verbose=False, **kw)
            out.to_csv(p, index=False)
            print(f"{tag} s{s}: {len(out)} rows {time.time()-t0:.0f}s", flush=True)

def aggregate(path, z=1.96):
    m = pd.read_csv(path); num = m.select_dtypes("number").columns.drop("seed", errors="ignore")
    g = m.groupby("tag")[list(num)]
    mean, sd, n = g.mean(), g.std(ddof=1), g.count()
    ci = z * sd / np.sqrt(n.clip(lower=1))    # normal approx; use t quantile when n<30 if preferred
    out = mean.round(4).astype(str) + " ± " + ci.round(4).astype(str)
    out.to_csv(path.replace(".csv", "_mean_ci95.csv")); print(out.T.head(40))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=S.default_data); ap.add_argument("--out_dir", default="rigour")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--eps", type=float, nargs="*", default=[1, 2, 4, 8, 16])
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--baselines", nargs="*", default=None,
                    help="run baselines.py baselines: names, or core/recent/all (e.g. --baselines all)")
    ap.add_argument("--dp_baselines", nargs="*", default=["pategan", "privbayes"], help="baselines also run at each --eps")
    ap.add_argument("--no_dp_baselines", action="store_true")
    ap.add_argument("--epochs", type=int, default=300); ap.add_argument("--ddpm_iter", type=int, default=1000)
    ap.add_argument("--cpu", action="store_true"); ap.add_argument("--skip_ehrgen", action="store_true")
    ap.add_argument("--single", nargs=4, metavar=("TAG", "MODEL", "SEED", "EPS"), help=argparse.SUPPRESS)
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--aggregate")
    a = ap.parse_args()
    if a.single:
        t, m_, sd, ep = a.single
        _single(a.out_dir, t, m_, int(sd), None if ep == "none" else float(ep), a.epochs, 500, a.ddpm_iter, a.cpu, 15)
    elif a.aggregate: aggregate(a.aggregate)
    elif a.quick: generate_all(a.data, a.out_dir, a.seeds[:1], [], ["full"])
    else:
        if not a.skip_ehrgen: generate_all(a.data, a.out_dir, a.seeds, a.eps, a.arms)
        if a.baselines:
            names = []
            for m in a.baselines: names += {"core": comp.CORE, "recent": comp.RECENT, "all": comp.CORE + comp.RECENT}.get(m, [m])
            generate_baselines(a.data, a.out_dir, a.seeds, names, [] if a.no_dp_baselines else a.dp_baselines, a.eps,
                               epochs=a.epochs, ddpm_iter=a.ddpm_iter, cpu=a.cpu)
