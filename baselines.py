#!/usr/bin/env python3
"""
baselines.py - generate synthetic tabular EHR data with baseline generators, so that
each output can be scored by Evaluate_EHR.py exactly like an EHRGen output.

Output layout (one folder per model, file names follow the evaluator's convention):
    <out_dir>/<model>/synthetic_data_0001.csv
    <out_dir>/<model>/synthetic_data_0002.csv   (only if --n_files > 1; each file is a
                                                 separate re-training with seed+i)
    <out_dir>/run_summary.json                  (status + wall-clock per model)

Models
    core    smote  gan  wgan  vae  ctgan  tvae  copulagan  sdv_gc
    recent  tabddpm  arf  adsgan  pategan  privbayes      (via `synthcity`)
            great                                          (via `be_great`, needs a GPU)

Dataset: a schema (schema.py) is auto-detected from the CSV header (or set EHR_SCHEMA=diabetes130); it fixes the
numeric / categorical roles and drops ID columns. Add --holdout for the held-out protocol.

Examples
    python baselines.py --train Training_data.csv --models core --epochs 300 \
        --drop_cols subject_id hadm_id stay_id
    python baselines.py --train Training_data.csv --models tabddpm arf --ddpm_iter 3000
    python baselines.py --train Training_data.csv --models all --n_files 3

All models share ONE preprocessing layer (class Prep): NaNs in categorical columns
(e.g. CheXpert NaN/-1/0/1 finding states) become their own category, NaNs in numeric
columns become median + an "is-NaN" flag, and everything is mapped back to the original
values/dtypes on output. Numeric values are clipped to the observed training range and
integer-valued columns are rounded.
"""
import argparse
import json
import os
import time
import traceback
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
NA_TOKEN = "__NA__"

CORE = ["smote", "gan", "wgan", "vae", "ctgan", "tvae", "copulagan", "sdv_gc"]
RECENT = ["tabddpm", "arf", "adsgan", "pategan", "privbayes"]


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# =====================================================================================
# Shared preprocessing: raw frame  <->  NaN-free frame (float numerics, string categoricals)
# =====================================================================================
class Prep:
    def __init__(self, cat_threshold=15, force_cat=(), force_num=()):
        self.cat_threshold = cat_threshold
        self.force_cat, self.force_num = set(force_cat), set(force_num)

    def fit(self, df):
        self.orig_cols = list(df.columns)
        self.meta, self.p_num, self.p_cat = {}, [], []
        for c in self.orig_cols:
            s = df[c]
            numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            nn = s.dropna()
            intlike = bool(numeric and len(nn) and np.allclose(nn.values, np.round(nn.values)))
            is_cat = (not numeric) or (intlike and nn.nunique() <= self.cat_threshold)
            if len(nn) == 0:          # entirely blank column (e.g. a very rare drug in a small sample): keep it as the NA category
                is_cat = True
            if c in self.force_cat:
                is_cat = True
            if c in self.force_num and numeric:
                is_cat = False
            has_na = bool(s.isna().any())
            if is_cat:
                self.meta[c] = dict(kind="cat", has_na=has_na, dtype=s.dtype,
                                    map={str(v): v for v in nn.unique()}, numeric=numeric)
                self.p_cat.append(c)
            else:
                self.meta[c] = dict(kind="num", has_na=has_na, dtype=s.dtype, intlike=intlike,
                                    lo=float(nn.min()), hi=float(nn.max()), median=float(nn.median()))
                self.p_num.append(c)
                if has_na:
                    self.p_cat.append(c + "__isna")
        return self

    def transform(self, df):
        out = {}
        for c in self.orig_cols:
            m, s = self.meta[c], df[c]
            if m["kind"] == "num":
                out[c] = s.fillna(m["median"]).astype(float).values
                if m["has_na"]:
                    out[c + "__isna"] = np.where(s.isna(), "1", "0").astype(object)
            else:
                out[c] = np.where(s.isna(), NA_TOKEN, s.astype(str)).astype(object)
        return pd.DataFrame(out)

    def inverse(self, dp):
        dp = dp.reset_index(drop=True)
        out = {}
        for c in self.orig_cols:
            m = self.meta[c]
            if m["kind"] == "num":
                v = np.clip(pd.to_numeric(dp[c], errors="coerce").astype(float).values, m["lo"], m["hi"])
                if m["intlike"]:
                    v = np.round(v)
                if m["has_na"]:
                    v = np.where(dp[c + "__isna"].astype(str).values == "1", np.nan, v)
                s = pd.Series(v)
                if not m["has_na"] and pd.api.types.is_integer_dtype(m["dtype"]):
                    s = s.astype(m["dtype"])
            else:
                s = dp[c].astype(str).map(lambda x, mp=m["map"]: np.nan if x == NA_TOKEN else mp.get(x, np.nan))
                if m["numeric"]:
                    s = pd.to_numeric(s, errors="coerce")
                    if not m["has_na"] and pd.api.types.is_integer_dtype(m["dtype"]):
                        s = s.astype(m["dtype"])
            out[c] = s.values
        return pd.DataFrame(out)[self.orig_cols]


def make_prep(df, cat_threshold=15, force_cat=(), force_num=(), use_schema=None):
    """Prep fitted on df. With a non-default dataset schema (diabetes130 ...) the column roles come from the schema
    instead of the cat_threshold heuristic: numeric_cols stay numeric (e.g. time_in_hospital has only 14 distinct
    values and would otherwise be treated as categorical); categoricals, the label, findings and derived columns are
    categorical. For the default MIMIC schema nothing changes."""
    try:
        from schema import S
    except ImportError:
        S = None
    if use_schema is None:
        use_schema = S is not None and S.name != "mimic_cxr"
    fc, fn = set(force_cat), set(force_num)
    if use_schema and S is not None:
        fc |= {c for c in list(S.categorical_cols) + [S.label_col] + list(S.derived_cols) + list(S.finding_cols or [])
               if c in df.columns}
        fn |= {c for c in S.numeric_cols if c in df.columns}
    return Prep(cat_threshold, fc, fn).fit(df)


def schema_drop_cols(df):
    """Identifier columns of the active schema present in df (the baselines never synthesise IDs)."""
    try:
        from schema import S
    except ImportError:
        return []
    return [c for c in S.id_cols if c in df.columns]


# =====================================================================================
# Encoder for the hand-written torch models: quantile-normal numerics + one-hot categoricals
# =====================================================================================
class TabEncoder:
    def __init__(self, num_cols, cat_cols):
        self.num_cols, self.cat_cols = list(num_cols), list(cat_cols)

    def fit(self, dp):
        from sklearn.preprocessing import QuantileTransformer
        self.n_num = len(self.num_cols)
        if self.n_num:
            self.qt = QuantileTransformer(n_quantiles=min(1000, len(dp)), output_distribution="normal",
                                          subsample=10 ** 9, random_state=0)
            self.qt.fit(dp[self.num_cols].values.astype(float))
        self.cats = {c: sorted(dp[c].astype(str).unique()) for c in self.cat_cols}
        self.spans, pos = [], self.n_num
        for c in self.cat_cols:
            self.spans.append((pos, pos + len(self.cats[c])))
            pos += len(self.cats[c])
        self.dim = pos
        return self

    def transform(self, dp):
        parts = []
        if self.n_num:
            parts.append(self.qt.transform(dp[self.num_cols].values.astype(float)))
        for c in self.cat_cols:
            idx = pd.Categorical(dp[c].astype(str), categories=self.cats[c]).codes
            oh = np.zeros((len(dp), len(self.cats[c])), dtype=np.float32)
            oh[np.arange(len(dp)), idx] = 1.0
            parts.append(oh)
        return np.hstack(parts).astype(np.float32)

    def inverse(self, X, sample=True, seed=0):
        rng = np.random.default_rng(seed)
        out = {}
        if self.n_num:
            vals = self.qt.inverse_transform(np.asarray(X[:, :self.n_num], dtype=float))
            for j, c in enumerate(self.num_cols):
                out[c] = vals[:, j]
        for c, (s, e) in zip(self.cat_cols, self.spans):
            p = np.clip(np.asarray(X[:, s:e], dtype=float), 0, None)
            if sample:
                p = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
                idx = np.minimum((p.cumsum(1) < rng.random((len(p), 1))).sum(1), p.shape[1] - 1)
            else:
                idx = p.argmax(1)
            out[c] = np.array(self.cats[c], dtype=object)[idx]
        return pd.DataFrame(out)


def _device(a):
    import torch
    return "cuda" if (torch.cuda.is_available() and not a.cpu) else "cpu"


def _activate(out, enc, tau=0.2, hard=True):
    import torch
    import torch.nn.functional as F
    parts = [out[:, :enc.n_num]] if enc.n_num else []
    for s, e in enc.spans:
        parts.append(F.gumbel_softmax(out[:, s:e], tau=tau, hard=hard))
    return torch.cat(parts, 1)


# =====================================================================================
# 1) SMOTE-NC style interpolation (unconditional, whole-table)
# =====================================================================================
def m_smote(dp, prep, n, seed, a, k=5):
    """SMOTE-NC: pick a real row, pick one of its k nearest neighbours, interpolate numeric
    features (uniform gap) and take the neighbourhood mode for categorical features.
    Distance = standardised numerics + one-hot categoricals weighted so that a category
    mismatch costs about one standard deviation (as in SMOTE-NC). Unlike imblearn's SMOTE,
    this generates exactly n unlabeled rows (no class column needed)."""
    from sklearn.neighbors import NearestNeighbors
    rng = np.random.default_rng(seed)
    Xn = dp[prep.p_num].values.astype(float) if prep.p_num else np.zeros((len(dp), 0))
    mu, sd = Xn.mean(0), Xn.std(0) + 1e-9
    Z = (Xn - mu) / sd
    codes, cats, blocks = {}, {}, []
    for c in prep.p_cat:
        cats[c] = sorted(dp[c].astype(str).unique())
        codes[c] = pd.Categorical(dp[c].astype(str), categories=cats[c]).codes
        oh = np.zeros((len(dp), len(cats[c])))
        oh[np.arange(len(dp)), codes[c]] = 1.0 / np.sqrt(2.0)
        blocks.append(oh)
    F_ = np.hstack([Z] + blocks)
    k = min(k, len(dp) - 1)
    nbr = NearestNeighbors(n_neighbors=k + 1).fit(F_).kneighbors(F_, return_distance=False)[:, 1:]
    base = rng.integers(0, len(dp), n)
    nb = nbr[base, rng.integers(0, k, n)]
    gap = rng.random((n, 1))
    num = Z[base] + gap * (Z[nb] - Z[base])
    out = pd.DataFrame(num * sd + mu, columns=prep.p_num)
    for c in prep.p_cat:
        nn_codes = codes[c][nbr[base]]                       # (n, k)
        counts = np.stack([(nn_codes == v).sum(1) for v in range(len(cats[c]))], 1)
        counts = counts + rng.random(counts.shape) * 1e-3    # random tie-break
        out[c] = np.array(cats[c], dtype=object)[counts.argmax(1)]
    return out


# =====================================================================================
# 2) GAN  and  3) WGAN-GP  (same architecture, different objective)
# =====================================================================================
def _torch_gan(dp, prep, n, seed, a, wgan):
    import torch
    import torch.nn as nn
    dev = _device(a)
    enc = TabEncoder(prep.p_num, prep.p_cat).fit(dp)
    X = torch.tensor(enc.transform(dp), device=dev)
    N, D = X.shape
    bs, z_dim, h, n_critic, gp_w = min(a.batch_size, N), 128, 256, 5, 10.0

    def blk(i, o):
        return [nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU()]

    G = nn.Sequential(*blk(z_dim, h), *blk(h, h), nn.Linear(h, D)).to(dev)
    if wgan:   # critic: no sigmoid, no dropout, no batch-norm (needed for the gradient penalty)
        C = nn.Sequential(nn.Linear(D, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, 1))
        lr = 1e-4
    else:
        C = nn.Sequential(nn.Linear(D, h), nn.LeakyReLU(0.2), nn.Dropout(0.3),
                          nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Dropout(0.3), nn.Linear(h, 1))
        lr = 2e-4
    C = C.to(dev)
    oG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.9))
    oC = torch.optim.Adam(C.parameters(), lr=lr, betas=(0.5, 0.9))
    bce, step = nn.BCEWithLogitsLoss(), 0
    for ep in range(a.epochs):
        perm = torch.randperm(N, device=dev)
        for i in range(0, N - bs + 1, bs):
            real = X[perm[i:i + bs]]
            fake = _activate(G(torch.randn(bs, z_dim, device=dev)), enc)
            if wgan:
                eps = torch.rand(bs, 1, device=dev)
                xh = (eps * real + (1 - eps) * fake.detach()).requires_grad_(True)
                g = torch.autograd.grad(C(xh).sum(), xh, create_graph=True)[0]
                gp = ((g.norm(2, dim=1) - 1) ** 2).mean()
                lc = C(fake.detach()).mean() - C(real).mean() + gp_w * gp
            else:
                lc = bce(C(real), torch.full((bs, 1), 0.9, device=dev)) + \
                     bce(C(fake.detach()), torch.zeros(bs, 1, device=dev))
            oC.zero_grad(); lc.backward(); oC.step()
            step += 1
            if (not wgan) or step % n_critic == 0:
                fake = _activate(G(torch.randn(bs, z_dim, device=dev)), enc)
                lg = -C(fake).mean() if wgan else bce(C(fake), torch.ones(bs, 1, device=dev))
                oG.zero_grad(); lg.backward(); oG.step()
    G.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, n, 4096):
            m = min(4096, n - i)
            outs.append(_activate(G(torch.randn(m, z_dim, device=dev)), enc).cpu().numpy())
    return enc.inverse(np.vstack(outs), sample=False, seed=seed)


def m_gan(dp, prep, n, seed, a):
    return _torch_gan(dp, prep, n, seed, a, wgan=False)


def m_wgan(dp, prep, n, seed, a):
    return _torch_gan(dp, prep, n, seed, a, wgan=True)


# =====================================================================================
# 4) VAE  (Gaussian numerics, softmax categoricals, KL warm-up)
# =====================================================================================
def m_vae(dp, prep, n, seed, a):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    dev = _device(a)
    enc = TabEncoder(prep.p_num, prep.p_cat).fit(dp)
    X = torch.tensor(enc.transform(dp), device=dev)
    N, D = X.shape
    bs, h, zd = min(a.batch_size, N), 256, 64
    E = nn.Sequential(nn.Linear(D, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()).to(dev)
    mu_l, lv_l = nn.Linear(h, zd).to(dev), nn.Linear(h, zd).to(dev)
    Dec = nn.Sequential(nn.Linear(zd, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, D)).to(dev)
    params = list(E.parameters()) + list(mu_l.parameters()) + list(lv_l.parameters()) + list(Dec.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)

    def recon_loss(out, x):
        loss = F.mse_loss(out[:, :enc.n_num], x[:, :enc.n_num], reduction="none").sum(1) if enc.n_num else 0
        for s, e in enc.spans:
            loss = loss + (-(x[:, s:e] * F.log_softmax(out[:, s:e], 1)).sum(1))
        return loss.mean()

    warm = max(1, int(0.2 * a.epochs))
    for ep in range(a.epochs):
        beta = min(1.0, (ep + 1) / warm)
        perm = torch.randperm(N, device=dev)
        for i in range(0, N, bs):
            x = X[perm[i:i + bs]]
            hh = E(x)
            mu, lv = mu_l(hh), lv_l(hh).clamp(-10, 10)
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            loss = recon_loss(Dec(z), x) + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():   # residual std of numerics -> added back at sampling time
        res = torch.cat([(Dec(mu_l(E(X[i:i + 4096])))[:, :enc.n_num] - X[i:i + 4096, :enc.n_num])
                         for i in range(0, N, 4096)]).std(0).cpu().numpy() if enc.n_num else None
        outs = []
        for i in range(0, n, 4096):
            m = min(4096, n - i)
            o = Dec(torch.randn(m, zd, device=dev))
            parts = [o[:, :enc.n_num].cpu().numpy() + np.random.randn(m, enc.n_num) * res] if enc.n_num else []
            for s, e in enc.spans:
                parts.append(torch.softmax(o[:, s:e], 1).cpu().numpy())
            outs.append(np.hstack(parts))
    return enc.inverse(np.vstack(outs), sample=True, seed=seed)


# =====================================================================================
# 5) CTGAN / TVAE  (Xu et al., NeurIPS 2019 - reference `ctgan` package)
# =====================================================================================
def m_ctgan(dp, prep, n, seed, a):
    from ctgan import CTGAN
    m = CTGAN(epochs=a.epochs, batch_size=a.batch_size, verbose=False)
    m.fit(dp, discrete_columns=prep.p_cat)
    return m.sample(n)


def m_tvae(dp, prep, n, seed, a):
    from ctgan import TVAE
    m = TVAE(epochs=a.epochs, batch_size=a.batch_size)
    m.fit(dp, discrete_columns=prep.p_cat)
    return m.sample(n)


# =====================================================================================
# 6) SDV Gaussian copula (real SDV implementation) and CopulaGAN
# =====================================================================================
def _sdv_meta(dp, prep):
    try:
        from sdv.metadata import Metadata
        md = Metadata.detect_from_dataframe(dp, table_name="ehr")
    except Exception:
        from sdv.metadata import SingleTableMetadata
        md = SingleTableMetadata()
        md.detect_from_dataframe(dp)
    for c in prep.p_cat:
        md.update_column(column_name=c, sdtype="categorical")
    for c in prep.p_num:
        md.update_column(column_name=c, sdtype="numerical")
    return md


def m_sdv_gc(dp, prep, n, seed, a):
    from sdv.single_table import GaussianCopulaSynthesizer
    s = GaussianCopulaSynthesizer(_sdv_meta(dp, prep), enforce_min_max_values=True, enforce_rounding=False)
    s.fit(dp)
    return s.sample(num_rows=n)


def m_copulagan(dp, prep, n, seed, a):
    from sdv.single_table import CopulaGANSynthesizer
    s = CopulaGANSynthesizer(_sdv_meta(dp, prep), epochs=a.epochs, batch_size=a.batch_size, verbose=False)
    s.fit(dp)
    return s.sample(num_rows=n)


# =====================================================================================
# Recent baselines (reference implementations wrapped by `synthcity`, Qian et al. 2023)
#   tabddpm   : TabDDPM, Kotelnikov et al., ICML 2023 (Gaussian + multinomial diffusion)
#   arf       : Adversarial Random Forests, Watson et al., AISTATS 2023
#   adsgan    : ADS-GAN, Yoon et al., IEEE JBHI 2020 (privacy-aware GAN for clinical data)
#   pategan   : PATE-GAN, Jordon et al., ICLR 2019 (differentially private GAN)
#   privbayes : PrivBayes, Zhang et al., SIGMOD 2014/TODS 2017 (Bayesian network, DP)
# =====================================================================================
def _synthcity(name, params=lambda a: {}):
    def fn(dp, prep, n, seed, a):
        from synthcity.plugins import Plugins
        from synthcity.plugins.core.dataloader import GenericDataLoader
        plugin = Plugins().get(name, random_state=seed, **params(a))
        plugin.fit(GenericDataLoader(dp))
        return plugin.generate(count=n).dataframe()
    return fn


def m_great(dp, prep, n, seed, a):
    """Fine-tune GReaT on preprocessed EHR rows and sample exactly n rows.

    Install the optional dependency with ``python -m pip install be-great``.
    A GPU is recommended. Sampling retries are bounded to avoid an infinite loop
    if the language model repeatedly produces rows that cannot be parsed.
    """
    try:
        from be_great import GReaT
    except ImportError as exc:
        raise ImportError(
            "GReaT requires the optional package 'be-great'. "
            "Install it with: python -m pip install be-great"
        ) from exc

    # The shared caller seeds Python/NumPy/Torch before invoking this function.
    llm = getattr(a, "great_llm", "distilgpt2")
    max_length = int(getattr(a, "great_max_length", 512))
    epochs = max(1, int(a.epochs))
    batch_size = max(1, int(a.batch_size))
    m = GReaT(
        llm=llm,
        batch_size=batch_size,
        epochs=epochs,
        fp16=_device(a) == "cuda",
    )
    m.fit(dp)

    chunks = []
    valid_count = 0
    attempts = 0
    max_attempts = 5
    while valid_count < n and attempts < max_attempts:
        need = n - valid_count
        sampled = m.sample(max(need, min(32, n)), max_length=max_length)
        if not isinstance(sampled, pd.DataFrame):
            sampled = pd.DataFrame(sampled)
        # GReaT should return the training schema. Fail clearly rather than
        # silently passing malformed columns into the shared inverse transform.
        missing = [c for c in dp.columns if c not in sampled.columns]
        if missing:
            raise ValueError(
                "GReaT output is missing expected columns: "
                + ", ".join(map(str, missing[:12]))
            )
        sampled = sampled.loc[:, dp.columns].dropna(how="all")
        if not sampled.empty:
            chunks.append(sampled)
            valid_count += len(sampled)
        attempts += 1

    if valid_count < n:
        raise RuntimeError(
            f"GReaT produced only {valid_count} usable rows after {max_attempts} sampling attempts; "
            "try increasing maximum serialized row length or using a smaller table."
        )
    return pd.concat(chunks, ignore_index=True).iloc[:n]


MODELS = {
    "smote": m_smote, "gan": m_gan, "wgan": m_wgan, "vae": m_vae,
    "ctgan": m_ctgan, "tvae": m_tvae, "copulagan": m_copulagan, "sdv_gc": m_sdv_gc,
    "tabddpm": _synthcity("ddpm", lambda a: dict(n_iter=a.ddpm_iter)),
    "arf": _synthcity("arf"),
    "adsgan": _synthcity("adsgan", lambda a: dict(n_iter=a.epochs * 20)),
    "pategan": _synthcity("pategan", lambda a: dict(n_iter=a.epochs * 20)),
    "privbayes": _synthcity("privbayes"),
    "great": m_great,
}


# =====================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="training CSV (the same one EHRGen is trained on)")
    ap.add_argument("--out_dir", default="baselines_out")
    ap.add_argument("--models", nargs="+", default=["all"],
                    help="model names, or 'core' / 'recent' / 'all' (default: core)")
    ap.add_argument("--n_rows", type=int, default=None, help="rows per synthetic file (default: len(train))")
    ap.add_argument("--n_files", type=int, default=1, help="independent re-trainings per model (seed+i)")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=500)
    ap.add_argument("--ddpm_iter", type=int, default=1000, help="TabDDPM training iterations")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--drop_cols", nargs="*", default=[], help="columns to exclude (IDs, timestamps ...)")
    ap.add_argument("--cat_cols", nargs="*", default=[], help="force these columns to be categorical")
    ap.add_argument("--num_cols", nargs="*", default=[], help="force these columns to be numeric")
    ap.add_argument("--cat_threshold", type=int, default=15,
                    help="integer columns with <= this many unique values are categorical")
    ap.add_argument("--cpu", action="store_true", help="never use the GPU")
    ap.add_argument("--holdout", action="store_true",
                    help="train on the same 70%% stratified split Evaluate_EHR.py uses (random_state=42, stratified on the "
                         "label) so the evaluator's 30%% test part is unseen by the baseline. Pass the FULL table as --train "
                         "and the full table to Evaluate_baselines.py. Recommended for any reported result.")
    a = ap.parse_args()

    names = []
    for m in a.models:
        names += {"core": CORE, "recent": RECENT, "all": CORE + RECENT}.get(m, [m])
    unknown = [m for m in names if m not in MODELS]
    if unknown:
        raise SystemExit(f"unknown model(s): {unknown}; choose from {sorted(MODELS)}")

    df = pd.read_csv(a.train)
    if a.holdout:
        from sklearn.model_selection import train_test_split
        try:
            from schema import S
            lab = S.label_col if S.label_col in df.columns else None
        except ImportError:
            lab = "has_chronic_issue" if "has_chronic_issue" in df.columns else None
        df, _ = train_test_split(df, test_size=0.30, random_state=42, stratify=df[lab] if lab else None)
        df = df.reset_index(drop=True)
        print(f"[holdout] training on {len(df)} rows; the evaluator's 30% test split is withheld")
    df = df.drop(columns=[c for c in set(a.drop_cols) | set(schema_drop_cols(df)) if c in df.columns])
    for c in df.columns:
        if len(df) > 20 and df[c].nunique() >= 0.95 * len(df):
            print(f"[warn] column '{c}' is ~unique per row (ID?). Use --drop_cols if it should not be synthesised.")
    prep = make_prep(df, a.cat_threshold, a.cat_cols, a.num_cols)
    dp = prep.transform(df)
    n_rows = a.n_rows or len(df)
    print(f"train: {len(df)} rows x {df.shape[1]} cols | numeric: {prep.p_num}\n"
          f"categorical: {prep.p_cat}\nmodels: {names}")

    summary = {}
    for name in names:
        os.makedirs(os.path.join(a.out_dir, name), exist_ok=True)
        summary[name] = []
        for i in range(a.n_files):
            seed, t0 = a.seed + i, time.time()
            path = os.path.join(a.out_dir, name, f"synthetic_data_{i + 1:04d}.csv")
            try:
                set_seed(seed)
                syn = prep.inverse(MODELS[name](dp, prep, n_rows, seed, a))
                assert list(syn.columns) == list(df.columns) and len(syn) == n_rows
                syn.to_csv(path, index=False)
                summary[name].append(dict(file=path, seconds=round(time.time() - t0, 1), status="ok"))
                print(f"[ok]   {name:10s} -> {path}  ({time.time() - t0:.0f}s)")
            except Exception as e:
                traceback.print_exc()
                summary[name].append(dict(file=path, status=f"FAILED: {type(e).__name__}: {e}"))
                print(f"[FAIL] {name:10s} {type(e).__name__}: {e}")
                break
    with open(os.path.join(a.out_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
