# EHRForge

Synthetic EHR studio: generate and evaluate synthetic tabular electronic health records.
It contains **EHRGen**, **EHRGen-DP** (pure ε-DP) and **14 baselines**, an **8-category evaluation suite**,
and a Streamlit app. Presets cover MIMIC-IV chest X-ray and Diabetes 130-US hospitals; any other table can be
configured in the app.

- **Generators (16):** EHRGen, EHRGen-DP, SMOTE-NC, GAN, WGAN-GP, VAE, CTGAN, TVAE, CopulaGAN, SDV Gaussian copula,
  TabDDPM, ARF, ADS-GAN, PATE-GAN, PrivBayes, GReaT (all share one preprocessing layer in `baselines.py`).
- **Evaluation (8 categories):** statistical similarity, structural fidelity, predictive utility (TSTR/TRTS, LOS regression),
  time-to-event, fairness, privacy (DCR, NNDR, MIA), clinical rules, rare subgroups.
- **App:** Dataset type selector, Dataset setup (label, positive class, outputs, disease tags, roles, patient ID, DP context,
  JSON save/load), patient-disjoint hold-out, per-patient DP row cap.

## Install
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt     # heavy baselines (torch, sdv, synthcity, ...) are optional, see the file

## Quick start
    streamlit run app.py

Command line (put your CSV anywhere; for the sample use `examples/diabetes130_sample.csv`):

    python EHRGen.py --data examples/diabetes130_sample.csv
    python EHRGen_DP.py --help
    python baselines.py --train examples/diabetes130_sample.csv --models smote --holdout --cpu
    python Evaluate_EHR.py
    python Evaluate_baselines.py --real examples/diabetes130_sample.csv

Benchmark with seeds, DP arms and confidence intervals:

    python benchmarks/run_rigour.py --help
    python benchmarks/evaluate_rigour.py --help

Run `--help` on each script for current options; `python -m pytest -q tests` runs the smoke tests.

## Layout
    app.py                 Streamlit app
    schema.py              dataset schemas, role detection, custom-schema builder
    EHRGen.py / EHRGen_DP.py   the generators
    baselines.py           baseline registry (MODELS) + shared Prep layer
    utils.py, Evaluate_*.py    evaluation suite and drivers
    prepare_diabetes130.py     raw UCI files -> Diabetes130.csv
    benchmarks/            multi-seed rigour pipeline
    examples/ tests/ docs/ data/

## Extending
- **New model:** write a function with the same signature as the existing ones in `baselines.py` and add it to `MODELS`.
- **New dataset:** add a `Schema` to `schema.py` (see `docs/DATASETS.md`) or use Custom in the app.

## Data
MIMIC-IV is restricted (credentialed access) and is **not** included; never commit it. Diabetes 130 is public. See `data/README.md`.

## Privacy caveats
- Non-DP EHRGen has a copy guard for hygiene only. It is **not** a privacy guarantee.
- EHRGen-DP is ε-DP per row (replace-one neighbours, basic composition). For per-patient protection set "Max rows per patient".
- Synthetic data from restricted sources may still fall under the source's data use terms.

## Known limitations
- The benchmark split is row-level; the app offers a patient-disjoint split.
- The schema is bound at import time (one dataset per process).
- Not yet validated on a real MIMIC-IV table through the UI; heavy baselines depend on optional packages and GPU.
- Verified: on a MIMIC-shaped fixture, EHRGen/EHRGen-DP outputs and 200 evaluation metrics match the pre-schema code.

## Citation
See `CITATION.cff`. Licence: MIT (see `LICENSE`).
