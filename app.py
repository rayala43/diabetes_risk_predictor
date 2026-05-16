"""
app.py  —  Diabetes Risk Predictor · Streamlit App
===================================================
Interactive app with 4 pages:
  1. Patient Risk Predictor  — fill in clinical + genetic values → risk score + SHAP
  2. EDA Explorer            — browse all EDA charts
  3. Model Performance       — confusion matrix, ROC, PR, comparison
  4. SHAP Explainability     — global importance, beeswarm, waterfall

Run: streamlit run app.py
"""

import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import shap
import streamlit as st

from src.data_generator import (
    SNPS, CLINICAL_FEATURES, GENETIC_FEATURES, ALL_FEATURES,
    FEATURE_LABELS, RISK_LABELS, RISK_COLORS, generate_dataset,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .block-container{padding-top:1.5rem;padding-bottom:2rem}
  div[data-testid="stMetric"]{background:white;border-radius:10px;
    padding:14px;box-shadow:0 1px 3px rgba(0,0,0,.07)}
  .risk-badge{display:inline-block;padding:8px 22px;border-radius:99px;
    font-size:20px;font-weight:700;letter-spacing:.5px}
</style>
""", unsafe_allow_html=True)


# ── Load artefacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model    = joblib.load("models/best_model.pkl")
    scaler   = joblib.load("models/scaler.pkl")
    features = joblib.load("models/features.pkl")
    summary  = json.loads(Path("models/model_summary.json").read_text())
    return model, scaler, features, summary

@st.cache_data
def load_data():
    p = Path("data/diabetes_risk_dataset.csv")
    if not p.exists():
        return generate_dataset(save_path=str(p))
    return pd.read_csv(p)

try:
    model, scaler, features, summary = load_artifacts()
    df_full = load_data()
    artifacts_ok = True
except Exception as e:
    st.error(f"Run `python src/pipeline.py` first to generate model artifacts.\n\n{e}")
    artifacts_ok = False
    st.stop()


# ── Sidebar navigation ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 Diabetes Risk Predictor")
    st.markdown("*Genetic + Clinical · 3-class risk*")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🩺 Patient Predictor",
        "📊 EDA Explorer",
        "🏆 Model Performance",
        "💡 SHAP Explainability",
    ])
    st.markdown("---")
    best = summary.get("best_model","XGBoost")
    cv   = summary.get("cv_results",{}).get(best,{})
    st.markdown(f"**Best model:** {best}")
    st.metric("CV Accuracy",      f"{cv.get('Accuracy',0):.3f}")
    st.metric("CV F1 Macro",      f"{cv.get('F1 Macro',0):.3f}")
    st.metric("CV ROC-AUC (OvR)", f"{cv.get('ROC-AUC (OvR)',0):.3f}")
    st.markdown("---")
    st.caption("Built by **Rayala Madhu Bhanu Varma** · GenepoweRx")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Patient Predictor
# ══════════════════════════════════════════════════════════════════════════════
if page == "🩺 Patient Predictor":
    st.markdown("# 🩺 Patient Risk Predictor")
    st.markdown("Enter clinical and genetic values to predict diabetes risk level with SHAP explanation.")
    st.markdown("---")

    col_form, col_result = st.columns([2, 1])

    with col_form:
        st.markdown("### Clinical Features")
        c1, c2, c3 = st.columns(3)
        age        = c1.slider("Age (years)",          25, 80, 52)
        bmi        = c2.slider("BMI (kg/m²)",          17.0, 50.0, 27.5, 0.1)
        glucose    = c3.slider("Fasting Glucose (mg/dL)", 60, 300, 105)
        hba1c      = c1.slider("HbA1c (%)",            4.0, 14.0, 6.2, 0.1)
        insulin    = c2.slider("Insulin (µU/mL)",      2, 400, 85)
        sbp        = c3.slider("Systolic BP (mmHg)",   80, 200, 128)
        dbp        = c1.slider("Diastolic BP (mmHg)",  50, 130, 82)
        trig       = c2.slider("Triglycerides (mg/dL)",40, 600, 145)
        hdl        = c3.slider("HDL Cholesterol (mg/dL)",20, 100, 48)
        fam_hist   = c1.selectbox("Family History",    [0,1], format_func=lambda x: "Yes" if x else "No")
        activity   = c2.selectbox("Physical Activity", [0,1,2], index=1,
                                  format_func=lambda x: ["Sedentary","Moderate","Active"][x])
        smoking    = c3.selectbox("Smoking Status",    [0,1,2],
                                  format_func=lambda x: ["Never","Former","Current"][x])

        st.markdown("### Genetic Features — SNP Dosages")
        st.caption("0 = homozygous reference  ·  1 = heterozygous  ·  2 = homozygous risk allele")
        snp_cols = st.columns(5)
        snp_vals = {}
        for i, (rsid, gene, freq, log_or) in enumerate(SNPS):
            col_key = f"{rsid}_{gene}"
            val = snp_cols[i % 5].selectbox(
                f"{gene}\n({rsid})", [0, 1, 2],
                key=col_key,
                help=f"Risk allele freq: {freq:.2f} · OR: {np.exp(log_or):.2f}",
            )
            snp_vals[col_key] = val

        prs = sum(snp_vals[f"{r}_{g}"] * lor for r, g, _, lor in SNPS)
        prs_norm = (prs - 0.85) / 0.45   # approximate mean/std from dataset

        st.info(f"**Computed Polygenic Risk Score (standardised): {prs_norm:.3f}**")
        predict_btn = st.button("🔮 Predict Risk", type="primary", use_container_width=True)

    # ── Build input vector ────────────────────────────────────────────────────
    input_dict = {
        "age": age, "bmi": bmi, "glucose_fasting": glucose,
        "hba1c": hba1c, "insulin": insulin, "systolic_bp": sbp,
        "diastolic_bp": dbp, "triglycerides": trig, "hdl_cholesterol": hdl,
        "family_history": fam_hist, "physical_activity": activity, "smoking": smoking,
        "polygenic_risk_score": round(prs_norm, 4),
        **snp_vals,
    }
    input_df = pd.DataFrame([input_dict])
    input_sel = input_df[features]
    input_sc  = scaler.transform(input_sel)

    proba      = model.predict_proba(input_sc)[0]
    pred_class = int(np.argmax(proba))
    risk_label = RISK_LABELS[pred_class]
    risk_color = RISK_COLORS[pred_class]

    with col_result:
        st.markdown("### Risk Prediction")
        st.markdown(f"""
        <div style="text-align:center;padding:20px 0">
          <div class="risk-badge" style="background:{risk_color}22;color:{risk_color};
               border:2px solid {risk_color}">{risk_label} Risk</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("**Class probabilities:**")
        for cls in range(3):
            pct = float(proba[cls]) * 100
            color = RISK_COLORS[cls]
            st.markdown(f"""
            <div style="margin:6px 0">
              <div style="display:flex;align-items:center;justify-content:space-between;
                          font-size:13px;margin-bottom:3px">
                <span>{RISK_LABELS[cls]}</span>
                <span style="font-weight:600;color:{color}">{pct:.1f}%</span>
              </div>
              <div style="background:#f1f5f9;border-radius:99px;height:8px">
                <div style="background:{color};width:{pct}%;height:100%;border-radius:99px"></div>
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("**Clinical flags:**")
        flags = []
        if glucose > 125: flags.append(("🔴", "High fasting glucose (≥126 mg/dL)"))
        if hba1c   > 6.4: flags.append(("🔴", "Diabetic HbA1c range (>6.4%)"))
        if hba1c   > 5.6: flags.append(("🟡", "Pre-diabetic HbA1c (5.7–6.4%)"))
        if bmi     > 29.9:flags.append(("🟡", "Obesity (BMI ≥30)"))
        if sbp     > 129: flags.append(("🟡", "Elevated blood pressure"))
        if prs_norm > 0.5:flags.append(("🟠", "Elevated polygenic risk score"))
        if fam_hist == 1: flags.append(("🟠", "Positive family history"))
        if not flags:     flags.append(("🟢", "No major clinical flags"))
        for icon, msg in flags:
            st.markdown(f"{icon} {msg}")

    # ── SHAP for this patient ─────────────────────────────────────────────────
    if predict_btn or True:
        st.markdown("---")
        st.markdown("### SHAP Explanation for This Patient")
        st.caption(f"How each feature pushed the prediction toward **{risk_label} Risk**")

        try:
            explainer   = shap.TreeExplainer(model)
            sv          = explainer.shap_values(pd.DataFrame(input_sc, columns=features))
            sv_class    = sv[pred_class][0]

            # Waterfall
            idx_sort = np.argsort(np.abs(sv_class))[::-1][:12]
            fig = go.Figure(go.Waterfall(
                orientation="h",
                measure=["relative"] * len(idx_sort) + ["total"],
                x=list(sv_class[idx_sort]) + [sv_class[idx_sort].sum()],
                y=[FEATURE_LABELS.get(features[i], features[i]) for i in idx_sort] + ["→ Net SHAP"],
                connector=dict(line=dict(color="#94A3B8", width=0.5)),
                increasing=dict(marker_color="#EF4444"),
                decreasing=dict(marker_color="#22C55E"),
                totals=dict(marker_color="#7F77DD"),
            ))
            fig.add_vline(x=0, line_color="gray", line_dash="dash")
            fig.update_layout(
                title=f"SHAP Waterfall — {risk_label} Risk Class",
                xaxis_title="SHAP value (impact on prediction)",
                plot_bgcolor="white", paper_bgcolor="white",
                height=420, margin=dict(l=200),
            )
            st.plotly_chart(fig, use_container_width=True)
        except Exception as e:
            st.warning(f"SHAP computation skipped: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA Explorer
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA Explorer":
    st.markdown("# 📊 EDA Explorer")
    st.markdown(f"Dataset: **{len(df_full):,}** patients · **{df_full.shape[1]-1}** features (12 clinical + 11 genetic)")
    st.markdown("---")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Class Balance", "Clinical Distributions", "Correlation", "PRS vs HbA1c", "SNP Dosage"
    ])

    colors = [RISK_COLORS[0], RISK_COLORS[1], RISK_COLORS[2]]

    with tab1:
        counts = df_full["risk_label"].value_counts().sort_index()
        fig = go.Figure(go.Bar(
            x=[RISK_LABELS[i] for i in counts.index], y=counts.values,
            marker_color=colors, text=counts.values, textposition="outside",
        ))
        fig.update_layout(title="Risk Label Distribution", plot_bgcolor="white",
                          paper_bgcolor="white", height=360,
                          xaxis_title="Risk Level", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)
        c1,c2,c3 = st.columns(3)
        for i,(col,cls) in enumerate(zip([c1,c2,c3],[0,1,2])):
            col.metric(f"{RISK_LABELS[cls]} Risk", counts[cls],
                       f"{counts[cls]/len(df_full)*100:.1f}% of total")

    with tab2:
        feat = st.selectbox("Feature", CLINICAL_FEATURES,
                            format_func=lambda f: FEATURE_LABELS.get(f, f))
        fig = go.Figure()
        for cls in range(3):
            fig.add_trace(go.Violin(
                y=df_full[df_full["risk_label"]==cls][feat],
                name=RISK_LABELS[cls], line_color=colors[cls],
                fillcolor=colors[cls], opacity=0.65,
            ))
        fig.update_layout(title=f"{FEATURE_LABELS.get(feat,feat)} by Risk Class",
                          violinmode="overlay", plot_bgcolor="white",
                          paper_bgcolor="white", height=420)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_full.groupby("risk_label")[feat]
                     .describe().round(2).rename(index=RISK_LABELS), use_container_width=True)

    with tab3:
        corr = df_full[CLINICAL_FEATURES + ["risk_label"]].corr()
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
            text=corr.values.round(2), texttemplate="%{text}",
            textfont=dict(size=9),
        ))
        fig.update_layout(title="Pearson Correlation Matrix",
                          height=520, plot_bgcolor="white", paper_bgcolor="white",
                          xaxis=dict(tickangle=-35, tickfont=dict(size=9)),
                          yaxis=dict(tickfont=dict(size=9)),
                          margin=dict(l=120, b=120))
        st.plotly_chart(fig, use_container_width=True)

    with tab4:
        fig = px.scatter(df_full.sample(800, random_state=42),
                         x="polygenic_risk_score", y="hba1c",
                         color="risk_label",
                         color_discrete_map={0:RISK_COLORS[0],1:RISK_COLORS[1],2:RISK_COLORS[2]},
                         opacity=0.6, trendline="ols",
                         labels={"polygenic_risk_score":"PRS","hba1c":"HbA1c (%)","risk_label":"Risk"})
        fig.for_each_trace(lambda t: t.update(name=RISK_LABELS[int(t.name)]) if t.name.isdigit() else None)
        fig.update_layout(title="Polygenic Risk Score vs HbA1c",
                          plot_bgcolor="white", paper_bgcolor="white", height=440)
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        snp_cols = [c for c in df_full.columns if c.startswith("rs")]
        means = df_full.groupby("risk_label")[snp_cols].mean()
        fig = go.Figure()
        for cls in range(3):
            fig.add_trace(go.Bar(
                name=RISK_LABELS[cls], x=snp_cols, y=means.loc[cls],
                marker_color=colors[cls],
            ))
        fig.update_layout(barmode="group", title="Mean SNP Dosage by Risk Class",
                          xaxis=dict(tickangle=-40, tickfont=dict(size=9)),
                          yaxis_title="Mean dosage (0–2)",
                          plot_bgcolor="white", paper_bgcolor="white", height=420,
                          margin=dict(b=120))
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model Performance
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏆 Model Performance":
    st.markdown("# 🏆 Model Performance")
    st.markdown("---")

    # CV comparison
    cv_res  = summary.get("cv_results", {})
    metrics = ["Accuracy", "F1 Macro", "ROC-AUC (OvR)"]
    model_names = list(cv_res.keys())
    bar_colors = ["#3B82F6","#10B981","#F97316"]

    fig = go.Figure()
    for i, metric in enumerate(metrics):
        fig.add_trace(go.Bar(
            name=metric, x=model_names,
            y=[cv_res[m].get(metric,0) for m in model_names],
            marker_color=bar_colors[i],
            text=[f"{cv_res[m].get(metric,0):.3f}" for m in model_names],
            textposition="outside",
        ))
    fig.update_layout(barmode="group",
                      title="5-Fold Cross-Validation: Random Forest vs XGBoost vs SVM",
                      yaxis=dict(range=[0.5,1.05], gridcolor="#f1f5f9"),
                      plot_bgcolor="white", paper_bgcolor="white",
                      height=420, legend_title="Metric")
    st.plotly_chart(fig, use_container_width=True)

    # Live evaluation on test split
    st.markdown("### Test Set Evaluation")
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
    from sklearn.preprocessing import label_binarize

    X = df_full[features]
    y = df_full["risk_label"].values
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_te_sc   = scaler.transform(X_te)
    y_pred    = model.predict(X_te_sc)
    y_proba   = model.predict_proba(X_te_sc)

    tab_cm, tab_roc, tab_pr = st.tabs(["Confusion Matrix","ROC Curves","Precision–Recall"])

    with tab_cm:
        cm = confusion_matrix(y_te, y_pred)
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Low","Medium","High"], y=["Low","Medium","High"],
            text=cm, texttemplate="%{text}",
            colorscale=[[0,"#F0F9FF"],[0.5,"#3B82F6"],[1,"#1E3A5F"]],
            hovertemplate="True: %{y}<br>Pred: %{x}<br>Count: %{z}<extra></extra>",
        ))
        fig.update_layout(title=f"Confusion Matrix — {best} (test set)",
                          xaxis_title="Predicted", yaxis_title="True",
                          plot_bgcolor="white", paper_bgcolor="white", height=420)
        st.plotly_chart(fig, use_container_width=True)
        acc = (y_pred == y_te).mean()
        c1,c2,c3 = st.columns(3)
        c1.metric("Test Accuracy", f"{acc:.3f}")
        y_bin = label_binarize(y_te, classes=[0,1,2])
        c2.metric("ROC-AUC (macro)", f"{roc_auc_score(y_bin, y_proba, multi_class='ovr', average='macro'):.3f}")
        c3.metric("Samples (test)", len(y_te))

    with tab_roc:
        y_bin = label_binarize(y_te, classes=[0,1,2])
        fig = go.Figure()
        for i, color in enumerate(["#22C55E","#F59E0B","#EF4444"]):
            fpr, tpr, _ = roc_curve(y_bin[:,i], y_proba[:,i])
            auc = roc_auc_score(y_bin[:,i], y_proba[:,i])
            fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                name=f"{RISK_LABELS[i]} (AUC={auc:.3f})", line=dict(color=color, width=2.5)))
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",
            line=dict(color="gray",dash="dash"),name="Random"))
        fig.update_layout(title="ROC Curves — One vs Rest",
                          xaxis_title="FPR", yaxis_title="TPR",
                          plot_bgcolor="white", paper_bgcolor="white", height=440,
                          xaxis=dict(gridcolor="#f1f5f9"), yaxis=dict(gridcolor="#f1f5f9"))
        st.plotly_chart(fig, use_container_width=True)

    with tab_pr:
        fig = go.Figure()
        for i, color in enumerate(["#22C55E","#F59E0B","#EF4444"]):
            prec, rec, _ = precision_recall_curve(y_bin[:,i], y_proba[:,i])
            ap = average_precision_score(y_bin[:,i], y_proba[:,i])
            fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
                name=f"{RISK_LABELS[i]} (AP={ap:.3f})", line=dict(color=color, width=2.5)))
        fig.update_layout(title="Precision–Recall Curves",
                          xaxis_title="Recall", yaxis_title="Precision",
                          plot_bgcolor="white", paper_bgcolor="white", height=440,
                          xaxis=dict(gridcolor="#f1f5f9"), yaxis=dict(gridcolor="#f1f5f9"))
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — SHAP Explainability
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💡 SHAP Explainability":
    st.markdown("# 💡 SHAP Explainability")
    st.markdown("How features drive predictions across the entire test set.")
    st.markdown("---")

    @st.cache_data
    def compute_shap():
        from sklearn.model_selection import train_test_split
        X = df_full[features]
        y = df_full["risk_label"].values
        _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        X_te_sc = scaler.transform(X_te)
        X_df    = pd.DataFrame(X_te_sc, columns=features)
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_df)
        if isinstance(shap_values, list):
            sv_list = shap_values
        else:
            sv_list = [shap_values[:,:,c] for c in range(3)]
        return sv_list, X_df, y_te

    with st.spinner("Computing SHAP values on test set …"):
        sv_list, X_df, y_te = compute_shap()

    tab_global, tab_class, tab_bee, tab_wf = st.tabs([
        "Global Importance", "Per-Class", "Beeswarm (High Risk)", "Waterfall",
    ])

    with tab_global:
        global_imp = np.mean([np.abs(sv).mean(axis=0) for sv in sv_list], axis=0)
        imp_df = pd.DataFrame({"feature": features, "importance": global_imp}) \
                   .sort_values("importance", ascending=True)
        fig = go.Figure(go.Bar(
            x=imp_df["importance"], y=[FEATURE_LABELS.get(f,f) for f in imp_df["feature"]],
            orientation="h", marker_color="#7F77DD",
            text=imp_df["importance"].round(3), textposition="outside",
        ))
        fig.update_layout(title="Global SHAP Feature Importance (mean |SHAP|)",
                          xaxis_title="Mean |SHAP| across classes",
                          plot_bgcolor="white", paper_bgcolor="white",
                          height=max(400, len(features)*24+80), margin=dict(l=200))
        st.plotly_chart(fig, use_container_width=True)

    with tab_class:
        cls_sel = st.selectbox("Risk class", [0,1,2], format_func=lambda x: RISK_LABELS[x])
        sv = sv_list[cls_sel]
        imp = np.abs(sv).mean(axis=0)
        idx = np.argsort(imp)
        fig = go.Figure(go.Bar(
            x=imp[idx], y=[FEATURE_LABELS.get(features[i],features[i]) for i in idx],
            orientation="h",
            marker_color=RISK_COLORS[cls_sel],
            text=imp[idx].round(3), textposition="outside",
        ))
        fig.update_layout(title=f"SHAP Importance — {RISK_LABELS[cls_sel]} Risk Class",
                          xaxis_title="Mean |SHAP|",
                          plot_bgcolor="white", paper_bgcolor="white",
                          height=max(400,len(features)*24+80), margin=dict(l=200))
        st.plotly_chart(fig, use_container_width=True)

    with tab_bee:
        hi_sv = sv_list[2]
        top12 = np.argsort(np.abs(hi_sv).mean(axis=0))[-12:]
        fig = go.Figure()
        for feat_idx in top12:
            fname = FEATURE_LABELS.get(features[feat_idx], features[feat_idx])
            fig.add_trace(go.Scatter(
                x=hi_sv[:, feat_idx] + np.random.uniform(-0.003,0.003,len(hi_sv)),
                y=[fname] * len(hi_sv),
                mode="markers",
                marker=dict(size=4, opacity=0.45,
                            color=X_df.iloc[:, feat_idx].values,
                            colorscale="RdBu_r"),
                showlegend=False,
                hovertemplate=f"<b>{fname}</b><br>SHAP: %{{x:.3f}}<extra></extra>",
            ))
        fig.add_vline(x=0, line_dash="dash", line_color="gray")
        fig.update_layout(title="SHAP Beeswarm — High Risk Class<br>"
                                "<sup>Red dot = high feature value · Blue = low</sup>",
                          xaxis_title="SHAP value",
                          plot_bgcolor="white", paper_bgcolor="white",
                          height=500, margin=dict(l=200))
        st.plotly_chart(fig, use_container_width=True)

    with tab_wf:
        pred_high = [sv_list[2][i].sum() for i in range(len(X_df))]
        sample_idx = st.slider("Patient index (sorted by High Risk SHAP sum)",
                                0, len(X_df)-1, int(np.argmax(pred_high)))
        cls_wf = st.selectbox("Explain for class", [0,1,2],
                               index=int(np.argmax([sv_list[c][sample_idx].sum() for c in range(3)])),
                               format_func=lambda x: RISK_LABELS[x])
        sv_s = sv_list[cls_wf][sample_idx]
        idx_sort = np.argsort(np.abs(sv_s))[-12:]
        fig = go.Figure(go.Waterfall(
            orientation="h",
            measure=["relative"]*len(idx_sort) + ["total"],
            x=list(sv_s[idx_sort]) + [sv_s[idx_sort].sum()],
            y=[FEATURE_LABELS.get(features[i],features[i]) for i in idx_sort] + ["→ Net SHAP"],
            connector=dict(line=dict(color="#94A3B8",width=0.5)),
            increasing=dict(marker_color="#EF4444"),
            decreasing=dict(marker_color="#22C55E"),
            totals=dict(marker_color="#7F77DD"),
        ))
        fig.add_vline(x=0, line_color="gray", line_dash="dash")
        fig.update_layout(title=f"SHAP Waterfall — Patient #{sample_idx} · {RISK_LABELS[cls_wf]} Risk",
                          xaxis_title="SHAP value",
                          plot_bgcolor="white", paper_bgcolor="white",
                          height=440, margin=dict(l=200))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Patient values:**")
        row = X_df.iloc[sample_idx]
        disp = {FEATURE_LABELS.get(f,f): round(float(row[f]),3) for f in features}
        st.dataframe(pd.DataFrame([disp]).T.rename(columns={0:"Value (scaled)"}),
                     use_container_width=True, height=260)
