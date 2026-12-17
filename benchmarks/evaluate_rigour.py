"""
evaluate_rigour.py - score every CSV in <gen_dir> with Evaluate_EHR.py (unchanged metrics) and aggregate.

  python evaluate_rigour.py --data Train.csv --gen_dir rigour --out rigour/metrics
Files are named <tag>_s<seed>.csv (tag = full, ablate_ctx, dp_e4, base_smote, ref_real ...). real_train.csv/real_test.csv/
baseline_failures.json are skipped. Evaluate_EHR re-creates the 70/30 split (random_state=42, stratified) from --data,
which is exactly the split the generators were fitted on, so the 30% part is held out from every model.
Outputs: <out>.csv (one row per file), <out>_mean_ci95.csv (mean ± 95% CI per tag), <out>_rank.csv (overall mean rank
over seeds-averaged tags, direction-aware ranking is done by your existing rank.py on metrics.csv).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (shared modules)
import argparse, os, re, sys
from glob import glob
import numpy as np, pandas as pd
from scipy import stats
import Evaluate_EHR as EV
from schema import S

SKIP = {"real_train.csv", "real_test.csv"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=S.default_data); ap.add_argument("--gen_dir", default="rigour")
    ap.add_argument("--out", default="rigour/metrics"); ap.add_argument("--only", nargs="*", help="substring filter on tags")
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if not a.plots:
        EV.generate_diagnostic_plots = lambda *x, **k: None
    real_full = EV.load_and_filter(a.data, collapse=False); real_raw = EV.collapse_findings(real_full)
    files = [f for f in sorted(glob(os.path.join(a.gen_dir, "*_s*.csv"))) if os.path.basename(f) not in SKIP]
    if a.only: files = [f for f in files if any(o in os.path.basename(f) for o in a.only)]
    done = pd.read_csv(a.out + ".csv") if os.path.exists(a.out + ".csv") else pd.DataFrame()
    have = set(done["file"]) if len(done) else set()
    rows = []
    for f in files:
        name = os.path.basename(f)
        if name in have: continue          # resumable
        print("Evaluating", name, flush=True)
        try:
            sf = EV.load_and_filter(f, collapse=False)
            if len(sf) > len(real_raw): sf = sf.sample(n=len(real_raw), random_state=EV.random_state).reset_index(drop=True)
            res = EV.evaluate_one(real_raw, EV.collapse_findings(sf), name, real_full=real_full, synth_full=sf)
        except Exception as e:
            print("  [FAIL]", name, type(e).__name__, e); continue
        r = {"file": name}
        for d in res:                       # same column naming as Evaluate_EHR's wide output
            k = d["Metric"] if not d["Detail"] else f"{d['Metric']} [{d['Detail']}]"
            r.setdefault(k, d["Value"])
        rows.append(r)
        pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(a.out + ".csv", index=False)  # checkpoint
    m = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    mm = re.compile(r"^(?P<tag>.+)_s(?P<seed>\d+)\.csv$")
    m.insert(1, "tag", m["file"].map(lambda s: mm.match(s).group("tag")))
    m.insert(2, "seed", m["file"].map(lambda s: int(mm.match(s).group("seed"))))
    m.to_csv(a.out + ".csv", index=False)
    num = m.drop(columns=["file", "tag", "seed"]).apply(pd.to_numeric, errors="coerce")
    g = num.groupby(m["tag"]); mean, sd, n = g.mean(), g.std(ddof=1), g.count()
    t = n.map(lambda k: stats.t.ppf(0.975, max(k - 1, 1)))      # t-quantile: only a few seeds
    ci = t * sd / np.sqrt(n.clip(lower=1))
    mean.to_csv(a.out + "_mean.csv"); ci.to_csv(a.out + "_ci95.csv")
    (mean.round(4).astype(str) + " ± " + ci.round(4).astype(str)).to_csv(a.out + "_mean_ci95.csv")
    print(f"\nwrote {a.out}.csv, _mean.csv, _ci95.csv, _mean_ci95.csv ({m['tag'].nunique()} tags, {len(m)} files)")

if __name__ == "__main__":
    main()
