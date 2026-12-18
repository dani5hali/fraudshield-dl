import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score

from inference import FraudShieldEngine

st.set_page_config(
    page_title="FraudShield-DL | Payment Risk Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clean CSS for KPI cards & decision badges
st.markdown("""
<style>
.decision-badge {
    padding: 0.7rem 1.2rem;
    border-radius: 10px;
    font-size: 1.2rem;
    font-weight: 700;
    text-align: center;
    letter-spacing: 0.3px;
}
.badge-approve { background-color: #d3f9d8; color: #1b5e20; border: 1px solid #69db7c; }
.badge-otp     { background-color: #fff3bf; color: #8c5a00; border: 1px solid #ffd43b; }
.badge-block   { background-color: #ffe3e3; color: #9c1a1a; border: 1px solid #ff8787; }
.reason-pill {
    padding: 0.45rem 0.75rem;
    border-radius: 8px;
    margin-bottom: 0.38rem;
    font-size: 0.90rem;
    border-left: 4px solid #868e96;
    background: #f8f9fa;
    color: #1a1a1a !important;
}
.reason-pill b {
    color: #111111 !important;
}

.r-high    { border-left-color: #c92a2a; background: #fff5f5; }
.r-warning { border-left-color: #e67700; background: #fff9db; }
.r-info    { border-left-color: #1971c2; background: #e7f5ff; }
.r-ok      { border-left-color: #2b8a3e; background: #ebfbee; }
</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource
def load_engine():
    return FraudShieldEngine(BASE_DIR)


@st.cache_data
def load_demo_df():
    return pd.read_csv(os.path.join(BASE_DIR, "data", "demo_transactions.csv"))


engine = load_engine()
demo_df = load_demo_df()
default_cfg = engine.thresholds["cost_config"]

# ============================================================
# Sidebar: Policy & Cost Engine Controls
# ============================================================
st.sidebar.title("🛡️ FraudShield-DL")
st.sidebar.caption("4 PyTorch DL Models + LightGBM Ref | IEEE-CIS Real-World Benchmark")

engine_mode = st.sidebar.radio(
    "Active Scoring Engine",
    ["Hybrid Ensemble (Recommended)", "DL-Only Ensemble (Pure PyTorch)"],
    index=0,
)
prob_col = "p_hybrid_ensemble" if engine_mode.startswith("Hybrid") else "p_dl_ensemble"
if engine.lgb_booster is None and engine_mode.startswith("Hybrid"):
    st.sidebar.warning("LightGBM not loaded — falling back to DL-Only Ensemble.")
    prob_col = "p_dl_ensemble"

use_dae_override = st.sidebar.checkbox(
    "Zero-Day DAE P99 Override → Step-Up OTP",
    value=False,
    help="Optional defense against unseen fraud waves. Default OFF (adds minor OTP friction in steady-state test split).",
)

st.sidebar.markdown("---")
st.sidebar.subheader("Cost Parameters (USD)")
cb_fee = st.sidebar.slider("Chargeback Fee ($)", 0.0, 50.0, float(default_cfg["chargeback_fee"]), 1.0)
otp_catch = st.sidebar.slider("OTP Fraud Catch Rate", 0.30, 0.95, float(default_cfg["otp_catch_rate"]), 0.05)
otp_cost = st.sidebar.slider("OTP Friction Cost ($)", 0.25, 8.0, float(default_cfg["otp_friction_cost"]), 0.25)
dec_margin = st.sidebar.slider("Lost Margin % on False Decline", 1, 20, int(default_cfg["decline_margin_rate"] * 100), 1) / 100.0
dec_fixed = st.sidebar.slider("Fixed False-Decline Cost ($)", 0.0, 40.0, float(default_cfg["decline_fixed_cost"]), 1.0)

cost_cfg = {
    "chargeback_fee": cb_fee,
    "otp_catch_rate": otp_catch,
    "otp_friction_cost": otp_cost,
    "decline_margin_rate": dec_margin,
    "decline_fixed_cost": dec_fixed,
}

# Header Strip
st.title("FraudShield-DL: Cost-Sensitive Payment Risk Console")
hyb_m = engine.metrics["hybrid_ensemble"]["test"]
p_pol = engine.thresholds["policy_summary"]["policies_test"]["3-Tier Amount-Aware (Hybrid Ensemble)"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Hybrid Test PR-AUC", f"{hyb_m['pr_auc']:.4f}", f"vs {engine.metrics['lightgbm_ref']['test']['pr_auc']:.4f} LightGBM")
k2.metric("Hybrid Test ROC-AUC", f"{hyb_m['roc_auc']:.4f}", f"DL-Only: {engine.metrics['dl_ensemble']['test']['roc_auc']:.4f}")
k3.metric("Test Loss Saved (3-Tier)", f"{p_pol['savings_pct']:.2f}%", "vs Approve-All ($515.9K)")
k4.metric("False-Block Rate", f"{p_pol['false_block_rate_pct']:.3f}%", f"{p_pol['fraud_caught_or_otp_pct']:.1f}% Fraud Caught/OTP")

tabs = st.tabs([
    "1. Live Transaction & XAI",
    "2. Batch Fraud Ops Queue",
    "3. Business Cost Simulator",
    "4. Multi-Model Benchmark",
])

# ============================================================
# TAB 1: Single Transaction Analyzer + FT-Transformer Attention
# ============================================================
with tabs[0]:
    col_pick, col_edit = st.columns([1.05, 1.45])

    with col_pick:
        st.subheader("Select Test Transaction")
        filt = st.selectbox(
            "Filter Demo Pool (1,000 test rows)",
            ["All Transactions", "Known Fraud (isFraud=1)", "Legitimate (isFraud=0)", "High-Value (≥ $500)"],
        )
        sub = demo_df.copy()
        if filt.startswith("Known Fraud"):
            sub = sub[sub["isFraud"] == 1]
        elif filt.startswith("Legitimate"):
            sub = sub[sub["isFraud"] == 0]
        elif filt.startswith("High-Value"):
            sub = sub[sub["TransactionAmt"] >= 500]
        sub = sub.reset_index(drop=True)

        sel_idx = st.selectbox(
            "Pick Row",
            range(len(sub)),
            format_func=lambda i: (
                f"Tx #{int(sub.loc[i, 'TransactionID'])} | ${sub.loc[i, 'TransactionAmt']:,.2f} | "
                f"{sub.loc[i, 'ProductCD']} | Actual: {'FRAUD' if sub.loc[i, 'isFraud'] == 1 else 'Legit'}"
            ),
        )
        base_row = sub.loc[sel_idx].copy()
        orig_dt = float(base_row["TransactionDT"])
        orig_hour = int((orig_dt // 3600) % 24)
        base_day = int(orig_dt // 86400)

    with col_edit:
        st.subheader("What-If Overrides (Live Re-Score)")
        r1c1, r1c2, r1c3 = st.columns(3)
        amt_in = r1c1.number_input("TransactionAmt (USD)", min_value=0.01, max_value=50000.0, value=float(base_row["TransactionAmt"]), step=25.0)
        has_id_in = r1c2.selectbox("has_identity", [0, 1], index=int(base_row.get("has_identity", 0)))
        hour_in = r1c3.slider("Hour of Day (0–23)", 0, 23, orig_hour)

        r2c1, r2c2, r2c3 = st.columns(3)
        prod_opts = ["W", "H", "C", "S", "R"]
        cur_prod = str(base_row["ProductCD"]) if pd.notna(base_row["ProductCD"]) else "W"
        if cur_prod not in prod_opts:
            prod_opts.append(cur_prod)
        prod_in = r2c1.selectbox("ProductCD", prod_opts, index=prod_opts.index(cur_prod))

        p_em_in = r2c2.text_input("P_emaildomain", value="" if pd.isna(base_row["P_emaildomain"]) else str(base_row["P_emaildomain"]))
        r_em_in = r2c3.text_input("R_emaildomain", value="" if pd.isna(base_row["R_emaildomain"]) else str(base_row["R_emaildomain"]))

        r3c1, r3c2, r3c3 = st.columns(3)
        c4_opts = ["visa", "mastercard", "american express", "discover", ""]
        cur_c4 = str(base_row["card4"]).lower() if pd.notna(base_row["card4"]) else ""
        if cur_c4 not in c4_opts:
            c4_opts.append(cur_c4)
        card4_in = r3c1.selectbox("card4 (Network)", c4_opts, index=c4_opts.index(cur_c4))

        dev_opts = ["desktop", "mobile", ""]
        cur_dev = str(base_row["DeviceType"]).lower() if pd.notna(base_row["DeviceType"]) else ""
        if cur_dev not in dev_opts:
            dev_opts.append(cur_dev)
        dev_in = r3c2.selectbox("DeviceType", dev_opts, index=dev_opts.index(cur_dev))
        browser_in = r3c3.text_input("Browser (id_31)", value="" if pd.isna(base_row["id_31"]) else str(base_row["id_31"]))

    # Apply overrides to cloned row
    edited = base_row.copy()
    edited["TransactionAmt"] = amt_in
    edited["has_identity"] = has_id_in
    edited["TransactionDT"] = base_day * 86400 + hour_in * 3600
    edited["ProductCD"] = prod_in
    edited["P_emaildomain"] = np.nan if p_em_in.strip() == "" else p_em_in.strip()
    edited["R_emaildomain"] = np.nan if r_em_in.strip() == "" else r_em_in.strip()
    edited["card4"] = np.nan if card4_in == "" else card4_in
    edited["DeviceType"] = np.nan if dev_in == "" else dev_in
    edited["id_31"] = np.nan if browser_in.strip() == "" else browser_in.strip()

    row_df = pd.DataFrame([edited])
    scores, num_df, cat_df, attn_vec, lat_ms, _ = engine.score_dataframe(row_df, return_attention_for_first=True)
    sc = scores.iloc[0]
    active_prob = float(sc[prob_col])
    route = engine.route_transactions([active_prob], [amt_in], [sc["dae_anomaly_raw"]], cost_cfg, use_dae_override)
    action = str(route["action"][0])

    st.markdown("---")
    d_col1, d_col2, d_col3, d_col4 = st.columns([1.3, 0.9, 0.9, 0.9])
    badge_cls = "badge-approve" if action == "Auto-Approve" else ("badge-otp" if action == "Step-Up OTP" else "badge-block")
    icon = "✅" if action == "Auto-Approve" else ("🔐" if action == "Step-Up OTP" else "🛑")
    d_col1.markdown(f"<div class='decision-badge {badge_cls}'>{icon} {action.upper()}</div>", unsafe_allow_html=True)
    d_col2.metric("Active Fraud Prob", f"{active_prob * 100:.2f}%", f"Actual: {'FRAUD' if base_row['isFraud'] == 1 else 'Legit'}")
    d_col3.metric("DAE Anomaly Score", f"{sc['dae_anomaly_raw']:.2f}", f"P95={engine.thresholds['dae_p95_legit']:.2f} | P99={engine.thresholds['dae_p99_legit']:.2f}")
    d_col4.metric("CPU Inference (All 5)", f"{lat_ms:.1f} ms", "Local Windows CPU")

    st.markdown("")
    g_left, g_mid, g_right = st.columns([1.1, 1.0, 1.15])

    with g_left:
        st.markdown("**Model Probability Breakdown**")
        model_names = ["Entity MLP", "ResNet-1D", "FT-Trans v2", "Denoising AE", "DL Ensemble"]
        model_vals = [sc["p_entity_mlp"], sc["p_resnet1d"], sc["p_ft_transformer"], sc["p_denoising_ae"], sc["p_dl_ensemble"]]
        model_cols = ["#7048e8", "#f08c00", "#c92a2a", "#868e96", "#1971c2"]
        if pd.notna(sc["p_lightgbm_ref"]):
            model_names.extend(["LightGBM Ref", "Hybrid Ens."])
            model_vals.extend([sc["p_lightgbm_ref"], sc["p_hybrid_ensemble"]])
            model_cols.extend(["#0ca678", "#111111"])

        fig_m = go.Figure(go.Bar(
            x=[v * 100 for v in model_vals], y=model_names, orientation="h",
            marker_color=model_cols, text=[f"{v*100:.1f}%" for v in model_vals], textposition="outside"
        ))
        fig_m.update_layout(height=300, margin=dict(l=10, r=40, t=10, b=30), xaxis=dict(title="Fraud Probability (%)", range=[0, 115]))
        st.plotly_chart(fig_m, use_container_width=True)

    with g_mid:
        st.markdown("**Expected Cost per Action (Lowest Wins)**")
        act_names = ["Auto-Approve", "Step-Up OTP", "Auto-Block"]
        act_costs = [float(route["exp_approve_usd"][0]), float(route["exp_otp_usd"][0]), float(route["exp_block_usd"][0])]
        act_cols = ["#2b8a3e" if a == action else "#adb5bd" for a in act_names]
        fig_c = go.Figure(go.Bar(
            x=act_names, y=act_costs, marker_color=act_cols,
            text=[f"${c:.2f}" for c in act_costs], textposition="outside"
        ))
        fig_c.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=30), yaxis=dict(title="Expected Loss ($)", range=[0, max(act_costs) * 1.28 + 1]))
        st.plotly_chart(fig_c, use_container_width=True)

    with g_right:
        st.markdown("**FT-Transformer v2 Top-10 Attention Features**")
        top10 = np.argsort(-attn_vec)[:10][::-1]
        feat_lbls = [engine.all_feat_names[i] for i in top10]
        feat_wt = [float(attn_vec[i] * 100.0) for i in top10]
        fig_a = go.Figure(go.Bar(
            x=feat_wt, y=feat_lbls, orientation="h",
            marker_color="#c92a2a", text=[f"{w:.1f}%" for w in feat_wt], textposition="outside"
        ))
        fig_a.update_layout(height=300, margin=dict(l=10, r=35, t=10, b=30), xaxis=dict(title="[CLS] Attention (%)", range=[0, max(feat_wt) * 1.28]))
        st.plotly_chart(fig_a, use_container_width=True)

    st.markdown("**Automated Risk Explanation Badges**")
    reasons = engine.explain_reasons(num_df.iloc[0], cat_df.iloc[0], amt_in, sc["dae_anomaly_raw"])
    if bool(route["dae_override"][0]):
        reasons.insert(0, ("DAE Override Triggered", "Escalated from Auto-Approve to Step-Up OTP via Zero-Day P99 rule", "high"))
    for title, desc, sev in reasons:
        st.markdown(f"<div class='reason-pill r-{sev}'><b>{title}:</b> {desc}</div>", unsafe_allow_html=True)

# ============================================================
# TAB 2: Batch Fraud Ops Queue
# ============================================================
with tabs[1]:
    st.subheader("Batch CSV Scoring & Flagged Ops Queue")
    up_file = st.file_uploader("Upload Transactions CSV (optional — defaults to 1,000-row demo test set)", type=["csv"])
    batch_df = pd.read_csv(up_file) if up_file is not None else demo_df.copy()

    if st.button("🚀 Score Batch Now", type="primary") or up_file is None:
        with st.spinner(f"Scoring {len(batch_df):,} transactions on Windows CPU..."):
            b_scores, _, _, _, b_ms, miss_cols = engine.score_dataframe(batch_df)
            b_route = engine.route_transactions(b_scores[prob_col], b_scores["TransactionAmt"], b_scores["dae_anomaly_raw"], cost_cfg, use_dae_override)

        if miss_cols:
            st.info(f"Filled {len(miss_cols)} missing optional columns with NaN.")

        res_df = pd.DataFrame({
            "TransactionID": batch_df["TransactionID"].values if "TransactionID" in batch_df.columns else np.arange(len(batch_df)),
            "TransactionAmt": b_scores["TransactionAmt"].round(2).values,
            "ProductCD": batch_df["ProductCD"].values if "ProductCD" in batch_df.columns else "",
            "Decision": b_route["action"],
            "FraudProb_%": (b_scores[prob_col] * 100).round(2).values,
            "DAE_Anomaly": b_scores["dae_anomaly_raw"].round(2).values,
            "FT_Trans_%": (b_scores["p_ft_transformer"] * 100).round(2).values,
            "MLP_%": (b_scores["p_entity_mlp"] * 100).round(2).values,
            "ResNet_%": (b_scores["p_resnet1d"] * 100).round(2).values,
        })
        if "isFraud" in batch_df.columns:
            res_df["Actual_isFraud"] = batch_df["isFraud"].values

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rows Scored", f"{len(res_df):,}", f"{b_ms:.0f} ms total")
        c2.metric("Auto-Approve", f"{(res_df['Decision']=='Auto-Approve').mean()*100:.1f}%")
        c3.metric("Step-Up OTP", f"{(res_df['Decision']=='Step-Up OTP').mean()*100:.1f}%")
        c4.metric("Auto-Block", f"{(res_df['Decision']=='Auto-Block').mean()*100:.1f}%")
        if "isFraud" in batch_df.columns:
            y_b = batch_df["isFraud"].values.astype(int)
            pr_b = average_precision_score(y_b, b_scores[prob_col]) if y_b.sum() > 0 and y_b.sum() < len(y_b) else np.nan
            c5.metric("Batch PR-AUC", f"{pr_b:.3f}" if pd.notna(pr_b) else "N/A", f"{int(y_b.sum())} frauds")
        else:
            c5.metric("High-Risk USD", f"${res_df.loc[res_df['Decision']!='Auto-Approve', 'TransactionAmt'].sum():,.0f}")

        show_opt = st.multiselect("Filter Decisions", ["Auto-Block", "Step-Up OTP", "Auto-Approve"], default=["Auto-Block", "Step-Up OTP"])
        view_df = res_df[res_df["Decision"].isin(show_opt)].sort_values("FraudProb_%", ascending=False)
        st.dataframe(view_df.head(200), use_container_width=True, height=340)
        st.download_button(
            "⬇️ Download Full Scored CSV",
            data=res_df.to_csv(index=False).encode("utf-8"),
            file_name="fraudshield_scored_queue.csv",
            mime="text/csv",
        )

# ============================================================
# TAB 3: Business Cost Simulator
# ============================================================
with tabs[2]:
    st.subheader("Live Policy Cost Simulation (1,000-Row Demo Pool)")
    d_scores, _, _, _, _, _ = engine.score_dataframe(demo_df)
    y_d = demo_df["isFraud"].values.astype(int)
    a_d = d_scores["TransactionAmt"].values
    p_d = d_scores[prob_col].values

    cb_d = a_d + cost_cfg["chargeback_fee"]
    app_all_loss = float(cb_d[y_d == 1].sum())
    d_route = engine.route_transactions(p_d, a_d, d_scores["dae_anomaly_raw"].values, cost_cfg, use_dae_override)
    act_d = d_route["action_id"]
    tier3_loss = float(
        cb_d[(y_d == 1) & (act_d == 0)].sum()
        + (1.0 - cost_cfg["otp_catch_rate"]) * cb_d[(y_d == 1) & (act_d == 1)].sum()
        + cost_cfg["otp_friction_cost"] * ((y_d == 0) & (act_d == 1)).sum()
        + (cost_cfg["decline_margin_rate"] * a_d + cost_cfg["decline_fixed_cost"])[(y_d == 0) & (act_d == 2)].sum()
    )
    flat50 = (p_d >= 0.50)
    flat50_loss = float(
        cb_d[(y_d == 1) & (~flat50)].sum()
        + (cost_cfg["decline_margin_rate"] * a_d + cost_cfg["decline_fixed_cost"])[(y_d == 0) & flat50].sum()
    )

    sc1, sc2, sc3 = st.columns(3)
    sc1.metric("Demo Approve-All Loss", f"${app_all_loss:,.0f}")
    sc2.metric("Demo Flat t=0.50 Loss", f"${flat50_loss:,.0f}", f"{(app_all_loss - flat50_loss)/app_all_loss*100:.1f}% saved")
    sc3.metric("Demo 3-Tier Loss (Live Sliders)", f"${tier3_loss:,.0f}", f"{(app_all_loss - tier3_loss)/app_all_loss*100:.1f}% saved")

    st.markdown("---")
    st.subheader("Official Chronological TEST Split (88,581 Transactions)")
    cc = engine.curves["cost_curve"]
    fig_cost = go.Figure()
    fig_cost.add_trace(go.Scatter(x=cc["thresholds"], y=[v / 1000 for v in cc["loss_hybrid_test"]], name="Flat Threshold (Hybrid)", line=dict(color="#1971c2", width=3)))
    fig_cost.add_hline(y=cc["loss_approve_all"] / 1000, line_dash="dash", line_color="#c92a2a", annotation_text=f"Approve All (${cc['loss_approve_all']/1000:.1f}K)")
    fig_cost.add_hline(y=cc["loss_3tier_hybrid"] / 1000, line_dash="dashdot", line_color="#2b8a3e", annotation_text=f"3-Tier Hybrid (${cc['loss_3tier_hybrid']/1000:.1f}K)")
    fig_cost.update_layout(height=360, xaxis_title="Flat Fraud Probability Threshold", yaxis_title="Net Loss ($ Thousands)", margin=dict(l=20, r=20, t=20, b=40))
    st.plotly_chart(fig_cost, use_container_width=True)

    pol_rows = []
    for name, info in engine.thresholds["policy_summary"]["policies_test"].items():
        pol_rows.append({
            "Policy": name,
            "Net Loss (USD)": f"${info['total_loss']:,.2f}",
            "Saved (%)": f"{info['savings_pct']:.2f}%",
            "Auto-Block (%)": f"{info.get('block_pct', 0.0):.2f}%" if "block_pct" in info else "—",
            "False-Block Rate (%)": f"{info.get('false_block_rate_pct', 0.0):.3f}%" if "false_block_rate_pct" in info else "—",
        })
    st.dataframe(pd.DataFrame(pol_rows), use_container_width=True, hide_index=True)

# ============================================================
# TAB 4: Multi-Model Benchmark & Diagnostics
# ============================================================
with tabs[3]:
    st.subheader("Chronological TEST Split Benchmark (Includes FT-v1 Ablation)")
    order = ["hybrid_ensemble", "lightgbm_ref", "dl_ensemble", "entity_mlp", "resnet1d", "ft_transformer", "denoising_ae", "ft_transformer_v1_ablation"]
    rows = []
    for k in order:
        if k not in engine.metrics:
            continue
        m = engine.metrics[k]
        t = m["test"]
        rows.append({
            "Model": k,
            "PR-AUC": t["pr_auc"],
            "ROC-AUC": t["roc_auc"],
            "Recall @ 1% FPR": t["rec_at_1fpr"],
            "Brier": t["brier"],
            "Size (MB)": m["size_mb"],
            "CPU Latency (ms)": m.get("cpu_latency_ms", "—"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    p1, p2 = st.columns(2)
    palette = {
        "hybrid_ensemble": "#111111",
        "lightgbm_ref": "#0ca678",
        "dl_ensemble": "#1971c2",
        "entity_mlp": "#7048e8",
        "resnet1d": "#f08c00",
        "ft_transformer": "#c92a2a",
        "denoising_ae": "#868e96",
    }
    with p1:
        fig_pr = go.Figure()
        for m_name, d in engine.curves["pr"].items():
            fig_pr.add_trace(go.Scatter(x=d["recall"], y=d["precision"], name=f"{m_name} ({engine.metrics[m_name]['test']['pr_auc']:.3f})", line=dict(color=palette.get(m_name, "#333"), width=2.4 if "ensemble" in m_name else 1.5)))
        fig_pr.update_layout(title="Precision-Recall Curves (Test)", xaxis_title="Recall", yaxis_title="Precision", height=360, legend=dict(font=dict(size=9)))
        st.plotly_chart(fig_pr, use_container_width=True)
    with p2:
        fig_roc = go.Figure()
        for m_name, d in engine.curves["roc"].items():
            fig_roc.add_trace(go.Scatter(x=d["fpr"], y=d["tpr"], name=f"{m_name} ({engine.metrics[m_name]['test']['roc_auc']:.3f})", line=dict(color=palette.get(m_name, "#333"), width=2.4 if "ensemble" in m_name else 1.5)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="gray", dash="dash"), showlegend=False))
        fig_roc.update_layout(title="ROC Curves (Test)", xaxis_title="FPR", yaxis_title="TPR", height=360, legend=dict(font=dict(size=9)))
        st.plotly_chart(fig_roc, use_container_width=True)

    dh = engine.curves["dae_hist"]
    fig_dae = go.Figure()
    fig_dae.add_trace(go.Bar(x=dh["bin_centers"], y=dh["legit_density"], name="Legitimate Tx", marker_color="#2b8a3e", opacity=0.65))
    fig_dae.add_trace(go.Bar(x=dh["bin_centers"], y=dh["fraud_density"], name="Fraud Tx (Unseen)", marker_color="#c92a2a", opacity=0.60))
    fig_dae.add_vline(x=engine.thresholds["dae_p95_legit"], line_dash="dash", line_color="#e67700", annotation_text="P95")
    fig_dae.add_vline(x=engine.thresholds["dae_p99_legit"], line_dash="dash", line_color="#111111", annotation_text="P99")
    fig_dae.update_layout(barmode="overlay", title="Denoising Autoencoder — Zero-Day Reconstruction Score Separation (Test)", xaxis_title="Normalized Anomaly Score", yaxis_title="Density", height=330)
    st.plotly_chart(fig_dae, use_container_width=True)

    with st.expander("View Saved Kaggle Report Figures (results/)"):
        img_list = [
            ("eda_01_fraud_vs_amount.png", "EDA: Class Imbalance vs USD Exposure"),
            ("eda_02_time_and_identity.png", "EDA: Identity Signal & Weekly Drift"),
            ("01_model_comparison_bar.png", "Multi-Architecture Benchmark"),
            ("04_cost_curve_and_savings.png", "Business Cost Curve & Policy Savings"),
            ("05_ft_attention_explanation.png", "FT-Transformer v2 Attention Explanation"),
        ]
        for fname, cap in img_list:
            fpath = os.path.join(BASE_DIR, "results", fname)
            if os.path.exists(fpath):
                st.image(fpath, caption=cap, use_container_width=True)
