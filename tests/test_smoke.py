"""Smoke tests. Each scenario runs in a fresh interpreter because the schema is bound at import time.
Run:  pip install pytest && pytest -q"""
import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "examples", "diabetes130_sample.csv")


def run(code, schema=None):
    env = dict(os.environ, PYTHONPATH=ROOT, MPLBACKEND="Agg")
    if schema:
        env["EHR_SCHEMA"] = schema
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-2500:]
    return p.stdout


MIMIC_FIXTURE = """
import numpy as np, pandas as pd
def mimic_like(n=1500, seed=0):
    r = np.random.default_rng(seed); lab = r.poisson(40, n)
    d = dict(subject_id=r.integers(1, 800, n), hadm_id=np.arange(n), stay_id=np.arange(n), study_id=np.arange(n),
             stay_los=np.exp(r.normal(3, 1, n)).round(2), anchor_age=r.integers(18, 95, n),
             anchor_year=r.integers(2110, 2200, n), icd_code_count=r.poisson(8, n), lab_count=lab,
             has_chronic_issue=(r.random(n) < .4).astype(int),
             abnormal_lab_flags=(np.minimum(r.poisson(5, n), lab) > 0).astype(int))
    for c in ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
              "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
              "Pneumothorax", "Support Devices"]:
        d[c] = r.choice([np.nan, 0, -1, 1], n, p=[.6, .1, .05, .25])
    d.update(race=r.choice(['WHITE', 'BLACK', 'ASIAN'], n), admission_type=r.choice(['EMER', 'ELECTIVE'], n),
             admission_location=r.choice(['ER', 'CLINIC'], n), insurance=r.choice(['Medicare', 'Other'], n),
             marital_status=r.choice(['MARRIED', 'SINGLE'], n), gender=r.choice(['F', 'M'], n))
    return pd.DataFrame(d)
"""


def test_schema_detection():
    out = run("""
        import pandas as pd, schema
        print(schema.detect_schema(pd.read_csv('examples/diabetes130_sample.csv').columns))
    """)
    assert "diabetes130" in out


def test_ehrgen_mimic_schema():
    run(MIMIC_FIXTURE + """
import EHRGen
df = mimic_like()
out, pre, post = EHRGen.generate(df, seed=1, n_rows=400, verbose=False)
assert len(out) == 400 and out["has_chronic_issue"].isin([0, 1]).all()
assert out["anchor_age"].between(0, 120).all()
""", schema="mimic_cxr")


def test_ehrgen_dp_mimic_schema():
    run(MIMIC_FIXTURE + """
from EHRGen_DP import generate_dp
out, _, _ = generate_dp(mimic_like(), epsilon=4, seed=1, n_rows=300, verbose=False)
assert len(out) == 300
""", schema="mimic_cxr")


def test_ehrgen_and_dp_diabetes():
    run("""
import pandas as pd, EHRGen
from EHRGen_DP import generate_dp
df = pd.read_csv('examples/diabetes130_sample.csv')
out, _, _ = EHRGen.generate(df, seed=1, n_rows=300, verbose=False)
assert len(out) == 300 and out["readmitted_30d"].isin([0, 1]).all()
out, _, _ = generate_dp(df, epsilon=4, seed=1, n_rows=300, verbose=False, max_rows_per_subject=1)
assert len(out) == 300
""", schema="diabetes130")


def test_custom_schema_and_evaluation():
    run("""
import pandas as pd, schema
df = pd.read_csv('examples/diabetes130_sample.csv').rename(columns={'readmitted_30d': 'outcome'})
spec = schema.suggest_roles(df)
spec.label_col = 'outcome'
err, warn = schema.validate_roles(df, spec)
frame = schema.prepare_frame(df, spec)
schema.build_schema(frame, spec); schema.use('custom')
import EHRGen, utils
out, _, _ = EHRGen.generate(frame, seed=1, n_rows=300, verbose=False)
m = utils.evaluate_full(frame.drop(columns=[c for c in EHRGen.ID_COLS if c in frame.columns]), out)
assert 'Statistical Similarity' in m
""")


def test_baseline_smote():
    run("""
import types, pandas as pd, baselines as B
df = pd.read_csv('examples/diabetes130_sample.csv')
df = df.drop(columns=B.schema_drop_cols(df))
prep = B.make_prep(df, 20).fit(df)
out = prep.inverse(B.m_smote(prep.transform(df), prep, 200, 1, types.SimpleNamespace(), k=5))
assert len(out) == 200 and list(out.columns) == list(df.columns)
""", schema="diabetes130")
