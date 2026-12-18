# FraudShield-DL: Cost-Sensitive Payment Fraud Detection & 3-Tier Risk Engine
**Live Demo:** https://fraudshield-dl.streamlit.app/ | **Training Notebook:** https://www.kaggle.com/code/dani5hali/fraudshield-dl-ieee-cis-benchmark

An end-to-end payment fraud detection system and interactive Fraud Ops dashboard built on the real-world **IEEE-CIS Fraud Detection** dataset (590,540 transactions joined with 144,233 identity records; 3.50% fraud rate).

Instead of optimizing a generic `0.50` threshold, FraudShield-DL combines **four PyTorch deep learning architectures** with a **LightGBM reference model** under a **leakage-free chronological split** and routes each transaction through an amount-aware **3-tier policy (`Auto-Approve`, `Step-Up OTP`, `Auto-Block`)** to minimize net expected USD loss.

---

## Key Highlights
- **Leakage-Free Validation:** Chronological `70% / 15% / 15%` split on `TransactionDT` (413,378 train / 88,581 validation / 88,581 test) to mirror real-world temporal drift.
- **Memory & Feature Engineering:** Numeric downcasting reduced RAM by **46.6%** (`1,955.9 MB -> 1,045.3 MB`). Engineered 42 numeric + 17 categorical features (**59 tokens**), including `has_identity` (7.85% fraud rate with identity vs 2.09% without), email-domain mismatch, cyclical time signals, card-level amount z-scores, and deduplicated `V`-features.
- **Multi-Model PyTorch Suite + Tree Benchmark:** Compares Entity-Embedding MLP, Tabular ResNet-1D, Self-Supervised Denoising Autoencoder (trained strictly on legitimate rows), and a calibrated FT-Transformer v2 against LightGBM.
- **Business Impact:** Cuts net test-set financial loss by **67.43%** (`$515,853.50 -> $168,014.81`, saving **`$347,838.69`**) while auto-approving **79.32%** of traffic and keeping the false-block rate at **0.830%**.
- **Interactive Fraud Ops Console:** 4-tab Streamlit app featuring live What-If scoring, FT-Transformer attention explanations, batch CSV queue export, and dynamic cost-policy sliders.

---

## Benchmark Results (Chronological Test Split — 88,581 Transactions)

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR | Brier Score | Size (MB) | Kaggle CPU Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid Ensemble (Val-Tuned)** | **0.5336** | **0.9058** | **0.4625** | **0.0221** | 8.76 | — |
| LightGBM (Reference) | 0.5183 | 0.8975 | 0.4590 | 0.0225 | 5.58 | — |
| DL-Only Ensemble (Pure PyTorch) | 0.5145 | 0.8992 | 0.4389 | 0.0227 | 3.18 | — |
| Entity-Embedding MLP | 0.5039 | 0.8884 | 0.4385 | 0.0232 | 0.41 | 0.48 |
| Tabular ResNet-1D | 0.4845 | 0.8798 | 0.4210 | 0.0251 | 1.65 | 1.33 |
| FT-Transformer v2 (Factorized) | 0.4062 | 0.8612 | 0.3526 | 0.0265 | 0.25 | 2.85 |
| Denoising Autoencoder (Legit-Only) | 0.1130 | 0.7259 | 0.0671 | 0.0339 | 0.87 | 0.69 |
| FT-Transformer v1 (Ablation) | 0.2907 | 0.8558 | 0.1907 | 0.0371 | 0.74 | — |

> **Zero-Day Anomaly Signal:** Trained strictly on 398,840 legitimate transactions (zero fraud labels), the Denoising Autoencoder achieved a **24x separation** in mean anomaly score on the unseen test split (`1.060` fraud vs `0.044` legitimate).

> **Debugging Note (FT-v1 -> FT-v2):** Under temporal shift, FT-Transformer v1 (64-dim direct ID embeddings, 188,545 params) produced 1,323 overconfident false positives (`>0.5` alerts jumped from 1,355 on validation to 2,779 on test). Factorized categorical embeddings, stronger dropout/weight decay, pure `fp32`, and validation-loss early stopping shrank the model **3.2x** (`59,050` params, `0.25 MB`) and recovered test **PR-AUC from `0.2907` to `0.4062`** and **Brier from `0.0371` to `0.0265`**.

---

## Business Cost Comparison (Test Split — 88,581 Transactions)

Assumes `$15` chargeback fee, `70%` OTP fraud catch rate, `$1.50` OTP friction cost, `5%` lost margin on false declines, and `$10` fixed false-decline cost (adjustable live in the Streamlit sidebar):

| Decision Policy | Net Test Loss (USD) | Loss Saved (%) | Auto-Block (%) | False-Block Rate (%) |
|---|---:|---:|---:|---:|
| Approve All (No Model) | $515,853.50 | 0.00% | — | — |
| Flat Threshold (`t=0.50`, Hybrid) | $389,531.97 | 24.49% | — | — |
| Val-Tuned Flat (`t=0.05`, Hybrid) | $286,179.25 | 44.52% | — | — |
| 3-Tier Amount-Aware (DL-Only) | $171,686.38 | 66.72% | — | — |
| **3-Tier Amount-Aware (Hybrid)** | **$168,014.81** | **67.43%** | **2.27%** | **0.830%** |
| 3-Tier Hybrid + DAE P99 Escalation | $168,889.41 | 67.26% | — | — |

3-Tier Hybrid routing breakdown: **79.32%** Auto-Approve, **18.41%** Step-Up OTP, **2.27%** Auto-Block, catching or challenging **79.92%** of fraudulent transactions.

---

## Visual Results

| Benchmark Comparison | Business Cost & Policy Savings |
|---|---|
| ![Model Comparison](results/01_model_comparison_bar.png) | ![Cost Curve and Savings](results/04_cost_curve_and_savings.png) |

| PR & ROC Curves | FT-Transformer v2 Attention Explainability |
|---|---|
| ![PR and ROC](results/02_pr_and_roc_curves.png) | ![Attention Explanation](results/05_ft_attention_explanation.png) |

---

## Run Locally (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure
```text
fraudshield-dl/
├── app.py                   # 4-tab interactive Streamlit Fraud Ops Console
├── inference.py             # Shared PyTorch architectures & deterministic feature pipeline
├── requirements.txt         # Runtime dependencies
├── models/                  # Trained .pth checkpoints + lightgbm_ref.txt
├── artifacts/               # preprocessor.joblib, metrics.json, thresholds.json, curves.json
├── data/                    # demo_transactions.csv (1,000 chronological test rows)
└── results/                 # Portfolio & report visualizations
```

## Author
**Muhammad Danish** (`BDA-23F-046`)  
BS Data Science (7th Semester), Sindh Madressatul Islam University  
Course: Artificial Neural Networks & Deep Learning (AIM-501)
