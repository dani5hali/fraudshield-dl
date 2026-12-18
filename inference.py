import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False


# ============================================================
# Exact PyTorch Architectures (matching Kaggle Steps 3-5)
# ============================================================
class EntityEmbeddingMLP(nn.Module):
    def __init__(self, num_features, cat_dims, emb_dropout=0.15):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_emb, emb_dim) for num_emb, emb_dim in cat_dims
        ])
        total_emb_dim = sum(d for _, d in cat_dims)
        self.emb_drop = nn.Dropout(emb_dropout)
        in_dim = num_features + total_emb_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x_num, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num, self.emb_drop(torch.cat(embs, dim=1))], dim=1)
        return self.net(x).squeeze(-1)


class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, dropout=0.20):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.drop(self.act(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class TabularResNet1D(nn.Module):
    def __init__(self, num_features, cat_dims, seq_len=16, base_ch=64, emb_dropout=0.15):
        super().__init__()
        self.seq_len = seq_len
        self.base_ch = base_ch
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_emb, emb_dim) for num_emb, emb_dim in cat_dims
        ])
        total_emb_dim = sum(d for _, d in cat_dims)
        self.emb_drop = nn.Dropout(emb_dropout)
        in_dim = num_features + total_emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, base_ch * seq_len),
            nn.LayerNorm(base_ch * seq_len),
            nn.SiLU(),
        )
        self.stem = nn.Sequential(
            nn.Conv1d(base_ch, base_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(base_ch),
            nn.SiLU(),
        )
        self.block1 = ResBlock1D(base_ch, base_ch, kernel_size=3, stride=1, dropout=0.20)
        self.block2 = ResBlock1D(base_ch, base_ch * 2, kernel_size=3, stride=2, dropout=0.20)
        self.block3 = ResBlock1D(base_ch * 2, base_ch * 2, kernel_size=3, stride=1, dropout=0.20)
        head_in = base_ch * 4
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(0.25),
            nn.Linear(head_in, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_num, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num, self.emb_drop(torch.cat(embs, dim=1))], dim=1)
        h = self.input_proj(x).view(-1, self.base_ch, self.seq_len)
        h = self.stem(h)
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
        return self.head(pooled).squeeze(-1)


class DenoisingAutoencoder(nn.Module):
    def __init__(self, num_features, cat_dims, latent_dim=24, noise_std=0.25, emb_dropout=0.20):
        super().__init__()
        self.num_features = num_features
        self.cat_dims = cat_dims
        self.noise_std = noise_std
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_emb, emb_dim) for num_emb, emb_dim in cat_dims
        ])
        total_emb_dim = sum(d for _, d in cat_dims)
        self.emb_drop = nn.Dropout(emb_dropout)
        in_dim = num_features + total_emb_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder_hidden = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.num_head = nn.Linear(128, num_features)
        self.cat_heads = nn.ModuleList([
            nn.Linear(128, num_emb) for num_emb, _ in cat_dims
        ])

    def forward(self, x_num, x_cat, corrupt=False):
        xn = x_num + torch.randn_like(x_num) * self.noise_std if corrupt else x_num
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        cat_vec = torch.cat(embs, dim=1)
        if corrupt:
            cat_vec = self.emb_drop(cat_vec)
        z = self.encoder(torch.cat([xn, cat_vec], dim=1))
        dec = self.decoder_hidden(z)
        return self.num_head(dec), [head(dec) for head in self.cat_heads]

    def compute_errors(self, x_num, x_cat, corrupt=False):
        recon_num, recon_cats = self.forward(x_num, x_cat, corrupt=corrupt)
        num_err = ((recon_num - x_num) ** 2).mean(dim=1)
        cat_errs = [
            F.cross_entropy(logits, x_cat[:, i], reduction="none")
            for i, logits in enumerate(recon_cats)
        ]
        cat_err = torch.stack(cat_errs, dim=1).mean(dim=1)
        return num_err, cat_err


class FTBlock(nn.Module):
    def __init__(self, d_token=32, n_heads=4, d_ff=96, dropout=0.25, attn_dropout=0.15):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_token)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_token, num_heads=n_heads, dropout=attn_dropout, batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_token),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, return_attn=False):
        h = self.norm1(x)
        attn_out, attn_w = self.attn(h, h, h, need_weights=return_attn, average_attn_weights=True)
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x, attn_w


class FTTransformerV2(nn.Module):
    def __init__(self, num_features, cat_dims, d_token=32, n_heads=4, n_layers=3,
                 d_ff=96, dropout=0.25, attn_dropout=0.15, tok_dropout=0.15):
        super().__init__()
        self.num_weight = nn.Parameter(torch.empty(num_features, d_token))
        self.num_bias = nn.Parameter(torch.zeros(num_features, d_token))
        nn.init.normal_(self.num_weight, std=0.02)
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(num_emb, emb_dim) for num_emb, emb_dim in cat_dims
        ])
        self.cat_projs = nn.ModuleList([
            nn.Linear(emb_dim, d_token) for _, emb_dim in cat_dims
        ])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        self.tok_drop = nn.Dropout(tok_dropout)
        self.blocks = nn.ModuleList([
            FTBlock(d_token=d_token, n_heads=n_heads, d_ff=d_ff,
                    dropout=dropout, attn_dropout=attn_dropout)
            for _ in range(n_layers)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Dropout(dropout),
            nn.Linear(d_token, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x_num, x_cat, return_attn=False):
        tok_num = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
        tok_cat = torch.stack([
            proj(emb(x_cat[:, i]))
            for i, (emb, proj) in enumerate(zip(self.cat_embeddings, self.cat_projs))
        ], dim=1)
        cls = self.cls_token.expand(x_num.size(0), -1, -1)
        x = self.tok_drop(torch.cat([cls, tok_num, tok_cat], dim=1))
        last_attn = None
        for block in self.blocks:
            x, attn_w = block(x, return_attn=return_attn)
            if return_attn:
                last_attn = attn_w
        logits = self.head(x[:, 0, :]).squeeze(-1)
        if return_attn:
            return logits, last_attn[:, 0, 1:]
        return logits


class FTTransformer(nn.Module):
    def __init__(self, num_features, cat_dims, d_token=64, n_heads=4, n_layers=3,
                 d_ff=128, dropout=0.20, attn_dropout=0.10):
        super().__init__()
        self.num_weight = nn.Parameter(torch.empty(num_features, d_token))
        self.num_bias = nn.Parameter(torch.zeros(num_features, d_token))
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(num_emb, d_token) for num_emb, _ in cat_dims
        ])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        self.tok_drop = nn.Dropout(0.10)
        self.blocks = nn.ModuleList([
            FTBlock(d_token=d_token, n_heads=n_heads, d_ff=d_ff,
                    dropout=dropout, attn_dropout=attn_dropout)
            for _ in range(n_layers)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.Dropout(dropout),
            nn.Linear(d_token, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_num, x_cat, return_attn=False):
        tok_num = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
        tok_cat = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)], dim=1)
        cls = self.cls_token.expand(x_num.size(0), -1, -1)
        x = self.tok_drop(torch.cat([cls, tok_num, tok_cat], dim=1))
        last_attn = None
        for block in self.blocks:
            x, attn_w = block(x, return_attn=return_attn)
            if return_attn:
                last_attn = attn_w
        logits = self.head(x[:, 0, :]).squeeze(-1)
        if return_attn:
            return logits, last_attn[:, 0, 1:]
        return logits


# ============================================================
# Deterministic Feature Engineering (100% identical to Kaggle)
# ============================================================
def _extract_first_token(series):
    tok = series.astype(str).str.extract(r"^\s*([A-Za-z0-9]+)", expand=False).str.lower()
    return tok.where(series.notna() & tok.notna(), "__missing__")


def _clean_id_str(series):
    num = pd.to_numeric(series, errors="coerce")
    return num.round().astype("Int64").astype(str).where(num.notna(), "__missing__")


def _clean_cat_str(series):
    return series.astype(str).str.strip().str.lower().where(series.notna(), "__missing__")


def build_features(raw_df, stats):
    sub_df = raw_df.copy()
    missing_cols = []
    for col in stats["REQUIRED_RAW_COLS"]:
        if col not in sub_df.columns:
            sub_df[col] = np.nan
            missing_cols.append(col)

    out_num = {}
    out_cat = {}

    dt = pd.to_numeric(sub_df["TransactionDT"], errors="coerce").fillna(0.0).astype(np.float64)
    amt = pd.to_numeric(sub_df["TransactionAmt"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(np.float32)

    tx_hour = (dt // 3600) % 24
    tx_dow = (dt // 86400) % 7
    out_num["tx_hour_sin"] = np.sin(2 * np.pi * tx_hour / 24.0).astype(np.float32)
    out_num["tx_hour_cos"] = np.cos(2 * np.pi * tx_hour / 24.0).astype(np.float32)
    out_num["tx_dow"] = tx_dow.astype(np.float32)
    out_num["is_night"] = ((tx_hour >= 0) & (tx_hour <= 6)).astype(np.float32)

    out_num["amt_log"] = np.log1p(amt).astype(np.float32)
    amt_dec = amt - np.floor(amt)
    out_num["amt_decimal"] = amt_dec.astype(np.float32)
    out_num["amt_is_round"] = (amt_dec < 1e-4).astype(np.float32)

    out_num["has_identity"] = pd.to_numeric(sub_df["has_identity"], errors="coerce").fillna(0).astype(np.float32)
    nan_cols = [c for c in stats["CORE_NAN_COLS"] if c in sub_df.columns]
    out_num["core_nan_count"] = sub_df[nan_cols].isna().sum(axis=1).astype(np.float32)

    p_em = _clean_cat_str(sub_df["P_emaildomain"])
    r_em = _clean_cat_str(sub_df["R_emaildomain"])
    card1_cat = _clean_id_str(sub_df["card1"])
    addr1_cat = _clean_id_str(sub_df["addr1"])

    both_em = (p_em != "__missing__") & (r_em != "__missing__")
    out_num["email_both_present"] = both_em.astype(np.float32)
    out_num["email_mismatch"] = (both_em & (p_em != r_em)).astype(np.float32)

    out_num["card1_freq"] = card1_cat.map(stats["card1_freq_map"]).fillna(0.0).astype(np.float32)
    out_num["addr1_freq"] = addr1_cat.map(stats["addr1_freq_map"]).fillna(0.0).astype(np.float32)
    out_num["p_email_freq"] = p_em.map(stats["p_email_freq_map"]).fillna(0.0).astype(np.float32)

    c_mean = card1_cat.map(stats["card1_amt_mean_map"]).fillna(stats["global_amt_mean"]).astype(np.float32)
    c_std = card1_cat.map(stats["card1_amt_std_map"]).fillna(stats["global_amt_std"]).astype(np.float32)
    out_num["amt_vs_card1_zscore"] = ((amt - c_mean) / c_std).clip(-10.0, 10.0).astype(np.float32)
    out_num["amt_vs_card1_ratio"] = (amt / (c_mean + 1.0)).clip(0.0, 50.0).astype(np.float32)

    out_num["dist1"] = pd.to_numeric(sub_df["dist1"], errors="coerce").astype(np.float32)
    for col in stats["C_COLS"] + stats["D_COLS"] + stats["V_COLS"]:
        out_num[col] = pd.to_numeric(sub_df[col], errors="coerce").astype(np.float32)

    for col in ["ProductCD", "card4", "card6", "DeviceType", "M1", "M2", "M3", "M4", "M5", "M6"]:
        out_cat[col] = _clean_cat_str(sub_df[col])
    out_cat["P_emaildomain"] = p_em
    out_cat["R_emaildomain"] = r_em
    out_cat["id_30_os"] = _extract_first_token(sub_df["id_30"])
    out_cat["id_31_browser"] = _extract_first_token(sub_df["id_31"])
    out_cat["device_brand"] = _extract_first_token(sub_df["DeviceInfo"])
    out_cat["card1_cat"] = card1_cat
    out_cat["addr1_cat"] = addr1_cat

    return (
        pd.DataFrame(out_num, index=sub_df.index),
        pd.DataFrame(out_cat, index=sub_df.index),
        amt.values.astype(np.float32),
        missing_cols,
    )


def _load_state_dict(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


# ============================================================
# Scoring Engine Wrapper
# ============================================================
class FraudShieldEngine:
    def __init__(self, base_dir="."):
        self.base_dir = base_dir
        self.prep = joblib.load(os.path.join(base_dir, "artifacts", "preprocessor.joblib"))
        self.num_cols = self.prep["NUM_COLS"]
        self.cat_cols = self.prep["CAT_COLS"]
        self.all_feat_names = self.num_cols + self.cat_cols
        self.cat_dims = self.prep["cat_dims"]
        self.feat_stats = self.prep["feat_stats"]

        with open(os.path.join(base_dir, "artifacts", "dae_stats.json")) as f:
            self.dae_stats = json.load(f)
        with open(os.path.join(base_dir, "artifacts", "ft_config.json")) as f:
            self.ft_cfg = json.load(f)
        with open(os.path.join(base_dir, "artifacts", "metrics.json")) as f:
            self.metrics = json.load(f)
        with open(os.path.join(base_dir, "artifacts", "thresholds.json")) as f:
            self.thresholds = json.load(f)
        with open(os.path.join(base_dir, "artifacts", "curves.json")) as f:
            self.curves = json.load(f)

        n_num = len(self.num_cols)
        self.mlp = EntityEmbeddingMLP(n_num, self.cat_dims).eval()
        self.mlp.load_state_dict(_load_state_dict(os.path.join(base_dir, "models", "entity_mlp.pth")))

        self.resnet = TabularResNet1D(n_num, self.cat_dims).eval()
        self.resnet.load_state_dict(_load_state_dict(os.path.join(base_dir, "models", "resnet1d.pth")))

        self.dae = DenoisingAutoencoder(n_num, self.cat_dims, latent_dim=24, noise_std=0.25, emb_dropout=0.20).eval()
        self.dae.load_state_dict(_load_state_dict(os.path.join(base_dir, "models", "denoising_ae.pth")))

        ft_kwargs = {k: v for k, v in self.ft_cfg.items() if k != "arch"}
        ft_cls = FTTransformerV2 if self.ft_cfg.get("arch") == "FTTransformerV2" else FTTransformer
        self.ft = ft_cls(n_num, self.cat_dims, **ft_kwargs).eval()
        self.ft.load_state_dict(_load_state_dict(os.path.join(base_dir, "models", "ft_transformer.pth")))

        self.lgb_booster = None
        lgb_path = os.path.join(base_dir, "models", "lightgbm_ref.txt")
        if HAS_LGB and os.path.exists(lgb_path):
            try:
                self.lgb_booster = lgb.Booster(model_file=lgb_path)
            except Exception:
                self.lgb_booster = None

    def preprocess(self, raw_df):
        num_df, cat_df, amts, missing_cols = build_features(raw_df, self.feat_stats)
        num_df = num_df[self.num_cols]
        cat_df = cat_df[self.cat_cols]

        X_num = num_df.fillna(self.prep["num_medians"]).values.astype(np.float32)
        log_idx = self.prep["log_idx"]
        X_num[:, log_idx] = np.sign(X_num[:, log_idx]) * np.log1p(np.abs(X_num[:, log_idx]))
        X_num = np.clip(X_num, self.prep["clip_low"], self.prep["clip_high"])
        X_num = self.prep["scaler"].transform(X_num).astype(np.float32)

        X_cat = np.zeros((len(cat_df), len(self.cat_cols)), dtype=np.int64)
        for i, col in enumerate(self.cat_cols):
            vocab = self.prep["cat_vocabs"][col]
            X_cat[:, i] = cat_df[col].map(vocab).fillna(0).astype(np.int64).values

        return X_num, X_cat, num_df, cat_df, amts, missing_cols

    @torch.no_grad()
    def score_dataframe(self, raw_df, return_attention_for_first=False):
        t0 = time.perf_counter()
        X_num, X_cat, num_df, cat_df, amts, missing_cols = self.preprocess(raw_df)
        xn = torch.from_numpy(X_num)
        xc = torch.from_numpy(X_cat)

        p_mlp = torch.sigmoid(self.mlp(xn, xc)).numpy().astype(np.float64)
        p_res = torch.sigmoid(self.resnet(xn, xc)).numpy().astype(np.float64)

        if return_attention_for_first and len(X_num) >= 1:
            ft_logits, attn = self.ft(xn, xc, return_attn=True)
            p_ft = torch.sigmoid(ft_logits).numpy().astype(np.float64)
            attn_first = attn[0].numpy().astype(np.float64)
        else:
            p_ft = torch.sigmoid(self.ft(xn, xc)).numpy().astype(np.float64)
            attn_first = None

        ne, ce = self.dae.compute_errors(xn, xc, corrupt=False)
        ne_np, ce_np = ne.numpy(), ce.numpy()
        ds = self.dae_stats
        dae_raw = (
            0.5 * ((ne_np - ds["num_err_mean"]) / ds["num_err_std"])
            + 0.5 * ((ce_np - ds["cat_err_mean"]) / ds["cat_err_std"])
        ).astype(np.float64)
        z = np.clip(dae_raw, -5.0, 25.0) * ds["platt_coef"] + ds["platt_intercept"]
        p_dae = (1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))).astype(np.float64)

        if self.lgb_booster is not None:
            X_lgb = pd.concat(
                [pd.DataFrame(X_num, columns=self.num_cols),
                 pd.DataFrame(X_cat.astype(np.int32), columns=self.cat_cols)],
                axis=1,
            )
            p_lgb = self.lgb_booster.predict(X_lgb).astype(np.float64)
        else:
            p_lgb = np.full(len(X_num), np.nan, dtype=np.float64)

        w_dl = self.thresholds["dl_ensemble_weights"]
        p_dl = (
            w_dl["entity_mlp"] * p_mlp
            + w_dl["resnet1d"] * p_res
            + w_dl["ft_transformer"] * p_ft
            + w_dl["denoising_ae"] * p_dae
        )

        if self.lgb_booster is not None:
            w_hyb = self.thresholds["hybrid_ensemble_weights"]
            p_hyb = (
                w_hyb["lightgbm_ref"] * p_lgb
                + w_hyb["entity_mlp"] * p_mlp
                + w_hyb["resnet1d"] * p_res
                + w_hyb["ft_transformer"] * p_ft
                + w_hyb["denoising_ae"] * p_dae
            )
        else:
            p_hyb = p_dl.copy()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = pd.DataFrame({
            "TransactionAmt": amts,
            "p_entity_mlp": p_mlp,
            "p_resnet1d": p_res,
            "p_ft_transformer": p_ft,
            "p_denoising_ae": p_dae,
            "dae_anomaly_raw": dae_raw,
            "p_lightgbm_ref": p_lgb,
            "p_dl_ensemble": p_dl,
            "p_hybrid_ensemble": p_hyb,
        }, index=raw_df.index)

        return out, num_df, cat_df, attn_first, elapsed_ms, missing_cols

    def route_transactions(self, probs, amts, dae_raw, cost_cfg, use_dae_override=False):
        probs = np.asarray(probs, dtype=np.float64)
        amts = np.asarray(amts, dtype=np.float64)
        dae_raw = np.asarray(dae_raw, dtype=np.float64)

        cb_cost = amts + cost_cfg["chargeback_fee"]
        otp_legit_cost = cost_cfg["otp_friction_cost"]
        block_legit_cost = cost_cfg["decline_margin_rate"] * amts + cost_cfg["decline_fixed_cost"]

        exp_app = probs * cb_cost
        exp_otp = probs * (1.0 - cost_cfg["otp_catch_rate"]) * cb_cost + (1.0 - probs) * otp_legit_cost
        exp_blk = (1.0 - probs) * block_legit_cost

        action_id = np.argmin(np.vstack([exp_app, exp_otp, exp_blk]), axis=0)
        override_flag = np.zeros(len(probs), dtype=bool)
        if use_dae_override:
            p99 = self.thresholds["dae_p99_legit"]
            override_flag = (action_id == 0) & (dae_raw >= p99)
            action_id = np.where(override_flag, 1, action_id)

        labels = np.array(["Auto-Approve", "Step-Up OTP", "Auto-Block"])[action_id]
        return {
            "action_id": action_id,
            "action": labels,
            "exp_approve_usd": exp_app,
            "exp_otp_usd": exp_otp,
            "exp_block_usd": exp_blk,
            "dae_override": override_flag,
        }

    def explain_reasons(self, num_row, cat_row, amt, dae_raw):
        reasons = []
        if num_row["has_identity"] >= 0.5:
            reasons.append(("Identity Record Present", "7.85% base fraud rate vs 2.09% without identity in IEEE-CIS", "warning"))
        if num_row["email_mismatch"] >= 0.5:
            reasons.append(("Email Domain Mismatch", f"Purchaser ({cat_row['P_emaildomain']}) ≠ Recipient ({cat_row['R_emaildomain']})", "high"))
        if num_row["amt_vs_card1_zscore"] >= 2.0:
            reasons.append(("Card Amount Spike", f"${amt:,.2f} is {num_row['amt_vs_card1_zscore']:.1f}σ above this card's normal spend", "high"))
        if amt >= 500.0:
            reasons.append(("High Dollar Exposure", "Elevated chargeback loss potential ($500+)", "warning"))
        if num_row["is_night"] >= 0.5:
            reasons.append(("Off-Hour Activity", "Transaction occurred between 00:00 and 06:59", "info"))
        if dae_raw >= self.thresholds["dae_p99_legit"]:
            reasons.append(("Zero-Day Anomaly (DAE > P99)", f"Reconstruction error {dae_raw:.2f} exceeds 99% of legitimate traffic", "high"))
        elif dae_raw >= self.thresholds["dae_p95_legit"]:
            reasons.append(("Elevated Anomaly (DAE > P95)", f"Reconstruction error {dae_raw:.2f} exceeds 95% of legitimate traffic", "warning"))
        if num_row["amt_is_round"] >= 0.5 and amt >= 50:
            reasons.append(("Round Transaction Amount", f"Exact whole-dollar value (${amt:,.0f})", "info"))
        if not reasons:
            reasons.append(("Normal Behavioral Profile", "No high-risk rule triggers; low deviation from card baseline", "ok"))
        return reasons
