"""
src/pipeline.py
---------------
Complete ML pipeline:
  Step 1 — EDA (distributions, correlations, class balance)
  Step 2 — Preprocessing + feature selection (mutual info + VIF)
  Step 3 — Model comparison: Random Forest, XGBoost, SVM (cross-validated)
  Step 4 — Best model training + evaluation (confusion matrix, ROC, PR)
  Step 5 — SHAP explainability (summary, waterfall, beeswarm)
  Step 6 — Save model artifacts

Run: python src/pipeline.py
"""

import sys, warnings, joblib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score,
)
from xgboost import XGBClassifier
import shap

from src.data_generator import (
    generate_dataset, ALL_FEATURES, CLINICAL_FEATURES, GENETIC_FEATURES,
    FEATURE_LABELS, RISK_LABELS, RISK_COLORS,
)

OUT  = Path("output")
MOD  = Path("models")
OUT.mkdir(exist_ok=True)
MOD.mkdir(exist_ok=True)

SEED = 42
CV   = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load / generate data
# ═══════════════════════════════════════════════════════════════════════════════

def step1_load(csv_path: str = "data/diabetes_risk_dataset.csv") -> pd.DataFrame:
    p = Path(csv_path)
    if not p.exists():
        print("  Generating dataset …")
        df = generate_dataset(save_path=csv_path)
    else:
        df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df):,} samples · {df.shape[1]-1} features")
    print(f"  Risk distribution: { {RISK_LABELS[k]: v for k, v in df['risk_label'].value_counts().sort_index().items()} }")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — EDA charts (saved as HTML)
# ═══════════════════════════════════════════════════════════════════════════════

def step2_eda(df: pd.DataFrame):
    print("  Generating EDA plots …")

    colors = [RISK_COLORS[0], RISK_COLORS[1], RISK_COLORS[2]]
    labels = [RISK_LABELS[i] for i in range(3)]

    # 2a. Class distribution
    counts = df["risk_label"].value_counts().sort_index()
    fig = go.Figure(go.Bar(
        x=[RISK_LABELS[i] for i in counts.index],
        y=counts.values,
        marker_color=colors,
        text=counts.values, textposition="outside",
    ))
    fig.update_layout(title="Risk Label Distribution", plot_bgcolor="white",
                      paper_bgcolor="white", height=340,
                      xaxis_title="Risk Level", yaxis_title="Count")
    fig.write_html(str(OUT / "eda_class_balance.html"), include_plotlyjs="cdn")

    # 2b. Clinical feature distributions by class
    clinical_key = ["glucose_fasting","hba1c","bmi","age","insulin","triglycerides","hdl_cholesterol","systolic_bp"]
    fig = make_subplots(rows=2, cols=4,
                        subplot_titles=[FEATURE_LABELS.get(f,f) for f in clinical_key])
    for idx, feat in enumerate(clinical_key):
        r, c = divmod(idx, 4)
        for cls in range(3):
            vals = df[df["risk_label"] == cls][feat]
            fig.add_trace(go.Violin(
                y=vals, name=RISK_LABELS[cls],
                line_color=colors[cls], fillcolor=colors[cls],
                opacity=0.6, showlegend=(idx == 0),
                legendgroup=RISK_LABELS[cls],
            ), row=r+1, col=c+1)
    fig.update_layout(title="Clinical Features by Risk Class", height=560,
                      plot_bgcolor="white", paper_bgcolor="white", violinmode="overlay")
    fig.write_html(str(OUT / "eda_clinical_distributions.html"), include_plotlyjs="cdn")

    # 2c. Correlation heatmap (clinical only)
    corr = df[CLINICAL_FEATURES + ["risk_label"]].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
        text=corr.values.round(2), texttemplate="%{text}",
        textfont=dict(size=9),
        hovertemplate="<b>%{x} × %{y}</b><br>r = %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(title="Feature Correlation Matrix", height=540,
                      plot_bgcolor="white", paper_bgcolor="white",
                      xaxis=dict(tickangle=-35, tickfont=dict(size=9)),
                      yaxis=dict(tickfont=dict(size=9)),
                      margin=dict(l=120, b=120))
    fig.write_html(str(OUT / "eda_correlation.html"), include_plotlyjs="cdn")

    # 2d. PRS vs HbA1c scatter coloured by class
    fig = px.scatter(df, x="polygenic_risk_score", y="hba1c",
                     color="risk_label",
                     color_discrete_map={0: RISK_COLORS[0], 1: RISK_COLORS[1], 2: RISK_COLORS[2]},
                     labels={"polygenic_risk_score": "Polygenic Risk Score",
                              "hba1c": "HbA1c (%)", "risk_label": "Risk"},
                     opacity=0.55, title="Polygenic Risk Score vs HbA1c")
    fig.for_each_trace(lambda t: t.update(name=RISK_LABELS[int(t.name)]) if t.name.isdigit() else None)
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=420)
    fig.write_html(str(OUT / "eda_prs_hba1c.html"), include_plotlyjs="cdn")

    # 2e. SNP dosage barplot (mean risk alleles per class)
    snp_cols = [c for c in df.columns if c.startswith("rs")]
    means = df.groupby("risk_label")[snp_cols].mean()
    fig = go.Figure()
    for cls in range(3):
        fig.add_trace(go.Bar(
            name=RISK_LABELS[cls], x=snp_cols, y=means.loc[cls],
            marker_color=colors[cls],
        ))
    fig.update_layout(barmode="group",
                      title="Mean SNP Dosage by Risk Class",
                      xaxis=dict(title="SNP (rsID_gene)", tickangle=-40, tickfont=dict(size=9)),
                      yaxis=dict(title="Mean dosage (0–2)"),
                      plot_bgcolor="white", paper_bgcolor="white", height=420,
                      margin=dict(b=120))
    fig.write_html(str(OUT / "eda_snp_dosage.html"), include_plotlyjs="cdn")

    print(f"  Saved 5 EDA charts → {OUT}/")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Preprocessing + feature selection
# ═══════════════════════════════════════════════════════════════════════════════

def step3_preprocess(df: pd.DataFrame):
    print("  Preprocessing …")
    X = df[ALL_FEATURES].copy()
    y = df["risk_label"].values

    # Mutual information feature importance
    mi = mutual_info_classif(X, y, random_state=SEED)
    mi_df = pd.DataFrame({"feature": ALL_FEATURES, "mi_score": mi}) \
              .sort_values("mi_score", ascending=False)

    # Keep top 20 features (removes near-zero MI SNPs if any)
    top_features = mi_df[mi_df["mi_score"] > 0.005]["feature"].tolist()
    print(f"  Selected {len(top_features)} features (MI > 0.005)")

    # MI chart
    fig = go.Figure(go.Bar(
        x=mi_df["mi_score"].values[::-1],
        y=mi_df["feature"].values[::-1],
        orientation="h",
        marker_color=["#3B82F6" if f in top_features else "#CBD5E1"
                      for f in mi_df["feature"].values[::-1]],
    ))
    fig.update_layout(title="Mutual Information Feature Importance<br>"
                            "<sup>Blue = selected · Gray = excluded</sup>",
                      xaxis_title="MI Score",
                      plot_bgcolor="white", paper_bgcolor="white",
                      height=max(400, len(ALL_FEATURES)*22),
                      margin=dict(l=160))
    fig.write_html(str(OUT / "feature_selection_mi.html"), include_plotlyjs="cdn")

    X_sel = X[top_features]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_sel, y, test_size=0.20, stratify=y, random_state=SEED)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    return X_tr, X_te, X_tr_sc, X_te_sc, y_tr, y_te, top_features, scaler, mi_df


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Model comparison (5-fold CV)
# ═══════════════════════════════════════════════════════════════════════════════

def step4_model_comparison(X_tr_sc, y_tr):
    print("  Running 5-fold cross-validation …")

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5,
            class_weight="balanced", random_state=SEED, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
            eval_metric="mlogloss", random_state=SEED, n_jobs=-1),
        "SVM (RBF)": SVC(
            kernel="rbf", C=10, gamma="scale",
            probability=True, class_weight="balanced", random_state=SEED),
    }

    scoring = ["accuracy", "f1_macro", "roc_auc_ovr_weighted"]
    results = {}
    for name, model in models.items():
        cv_res = cross_validate(model, X_tr_sc, y_tr, cv=CV,
                                scoring=scoring, n_jobs=-1)
        results[name] = {
            "Accuracy":        cv_res["test_accuracy"].mean(),
            "F1 Macro":        cv_res["test_f1_macro"].mean(),
            "ROC-AUC (OvR)":  cv_res["test_roc_auc_ovr_weighted"].mean(),
            "Accuracy Std":    cv_res["test_accuracy"].std(),
            "F1 Std":          cv_res["test_f1_macro"].std(),
        }
        print(f"    {name:20s}  Acc={results[name]['Accuracy']:.3f}  "
              f"F1={results[name]['F1 Macro']:.3f}  "
              f"AUC={results[name]['ROC-AUC (OvR)']:.3f}")

    # Comparison chart
    metrics = ["Accuracy", "F1 Macro", "ROC-AUC (OvR)"]
    model_names = list(results.keys())
    bar_colors = ["#3B82F6", "#10B981", "#F97316"]
    fig = go.Figure()
    for i, metric in enumerate(metrics):
        fig.add_trace(go.Bar(
            name=metric,
            x=model_names,
            y=[results[m][metric] for m in model_names],
            error_y=dict(
                type="data",
                array=[results[m].get(f"{metric.split()[0]} Std", 0) for m in model_names],
                visible=True,
            ),
            marker_color=bar_colors[i],
            text=[f"{results[m][metric]:.3f}" for m in model_names],
            textposition="outside",
        ))
    fig.update_layout(
        barmode="group",
        title="Model Comparison — 5-Fold Cross-Validation<br>"
              "<sup>Error bars = ±1 std across folds</sup>",
        yaxis=dict(title="Score", range=[0.5, 1.05], gridcolor="#f1f5f9"),
        plot_bgcolor="white", paper_bgcolor="white",
        height=440, legend_title="Metric",
    )
    fig.write_html(str(OUT / "model_comparison.html"), include_plotlyjs="cdn")

    best = max(results, key=lambda m: results[m]["ROC-AUC (OvR)"])
    print(f"  Best model: {best}")
    return models, results, best


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Train best model, evaluate on test set
# ═══════════════════════════════════════════════════════════════════════════════

def step5_evaluate(models, best_name, X_tr_sc, X_te_sc, y_tr, y_te, features):
    print(f"  Training {best_name} on full train set …")
    model = models[best_name]
    model.fit(X_tr_sc, y_tr)
    y_pred    = model.predict(X_te_sc)
    y_proba   = model.predict_proba(X_te_sc)

    print(f"\n  Classification Report:\n{classification_report(y_te, y_pred, target_names=['Low','Medium','High'])}")

    # Confusion matrix
    cm = confusion_matrix(y_te, y_pred)
    fig = go.Figure(go.Heatmap(
        z=cm, x=["Low","Medium","High"], y=["Low","Medium","High"],
        text=cm, texttemplate="%{text}",
        colorscale=[[0,"#F0F9FF"],[0.5,"#3B82F6"],[1,"#1E3A5F"]],
        showscale=True,
        hovertemplate="True: %{y}<br>Pred: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Confusion Matrix — {best_name}",
        xaxis_title="Predicted", yaxis_title="True",
        plot_bgcolor="white", paper_bgcolor="white", height=400,
    )
    fig.write_html(str(OUT / "confusion_matrix.html"), include_plotlyjs="cdn")

    # ROC curves (one-vs-rest)
    classes = [0, 1, 2]
    y_bin   = label_binarize(y_te, classes=classes)
    fig = go.Figure()
    for i, (cls, color) in enumerate(zip(classes, ["#22C55E","#F59E0B","#EF4444"])):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        auc = roc_auc_score(y_bin[:, i], y_proba[:, i])
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, mode="lines", name=f"{RISK_LABELS[cls]} (AUC={auc:.3f})",
            line=dict(color=color, width=2.5),
        ))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                             line=dict(color="gray", dash="dash"), name="Random", showlegend=True))
    fig.update_layout(
        title=f"ROC Curves (One-vs-Rest) — {best_name}",
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        plot_bgcolor="white", paper_bgcolor="white", height=440,
        xaxis=dict(gridcolor="#f1f5f9"), yaxis=dict(gridcolor="#f1f5f9"),
    )
    fig.write_html(str(OUT / "roc_curves.html"), include_plotlyjs="cdn")

    # Precision-Recall curves
    fig = go.Figure()
    for i, (cls, color) in enumerate(zip(classes, ["#22C55E","#F59E0B","#EF4444"])):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
        ap = average_precision_score(y_bin[:, i], y_proba[:, i])
        fig.add_trace(go.Scatter(
            x=rec, y=prec, mode="lines", name=f"{RISK_LABELS[cls]} (AP={ap:.3f})",
            line=dict(color=color, width=2.5),
        ))
    fig.update_layout(
        title=f"Precision–Recall Curves — {best_name}",
        xaxis_title="Recall", yaxis_title="Precision",
        plot_bgcolor="white", paper_bgcolor="white", height=440,
        xaxis=dict(gridcolor="#f1f5f9"), yaxis=dict(gridcolor="#f1f5f9"),
    )
    fig.write_html(str(OUT / "pr_curves.html"), include_plotlyjs="cdn")

    return model, y_proba


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6 — SHAP explainability
# ═══════════════════════════════════════════════════════════════════════════════

def step6_shap(model, best_name, X_te_sc, y_te, features):
    print("  Computing SHAP values …")
    X_df = pd.DataFrame(X_te_sc, columns=features)

    if "XGBoost" in best_name:
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_df)
    elif "Random Forest" in best_name:
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_df)
    else:
        bg = shap.sample(X_df, 100, random_state=SEED)
        explainer   = shap.KernelExplainer(model.predict_proba, bg)
        shap_values = explainer.shap_values(X_df[:200])
        X_df        = X_df[:200]

    # SHAP: per-class mean absolute importance
    n_classes = 3
    if isinstance(shap_values, list):
        sv_list = shap_values
    else:
        sv_list = [shap_values[:, :, c] for c in range(n_classes)]

    # Global importance (mean |SHAP| averaged over classes)
    global_imp = np.mean([np.abs(sv).mean(axis=0) for sv in sv_list], axis=0)
    imp_df = pd.DataFrame({"feature": features, "importance": global_imp}) \
               .sort_values("importance", ascending=True)

    fig = go.Figure(go.Bar(
        x=imp_df["importance"], y=imp_df["feature"],
        orientation="h", marker_color="#7F77DD",
        text=imp_df["importance"].round(3), textposition="outside",
    ))
    fig.update_layout(
        title="SHAP Global Feature Importance<br><sup>Mean |SHAP value| averaged over all classes</sup>",
        xaxis_title="Mean |SHAP|", plot_bgcolor="white", paper_bgcolor="white",
        height=max(400, len(features)*22+80), margin=dict(l=160),
    )
    fig.write_html(str(OUT / "shap_global_importance.html"), include_plotlyjs="cdn")

    # Per-class SHAP importance
    class_names = ["Low Risk", "Medium Risk", "High Risk"]
    fig = go.Figure()
    bar_colors = ["#22C55E", "#F59E0B", "#EF4444"]
    for cls_idx, (cls_name, color) in enumerate(zip(class_names, bar_colors)):
        sv = sv_list[cls_idx]
        imp = np.abs(sv).mean(axis=0)
        idx_sorted = np.argsort(imp)[-15:]  # top 15
        fig.add_trace(go.Bar(
            name=cls_name,
            y=[features[i] for i in idx_sorted],
            x=imp[idx_sorted],
            orientation="h",
            marker_color=color,
            opacity=0.85,
        ))
    fig.update_layout(
        barmode="group",
        title="SHAP Importance per Risk Class (top 15 features)",
        xaxis_title="Mean |SHAP|",
        plot_bgcolor="white", paper_bgcolor="white",
        height=520, margin=dict(l=160),
        legend_title="Class",
    )
    fig.write_html(str(OUT / "shap_per_class.html"), include_plotlyjs="cdn")

    # SHAP beeswarm-style (scatter) for High Risk class
    hi_sv = sv_list[2]
    top15_idx = np.argsort(np.abs(hi_sv).mean(axis=0))[-12:]
    fig = go.Figure()
    for feat_idx in top15_idx:
        feat_name = features[feat_idx]
        fig.add_trace(go.Scatter(
            x=hi_sv[:, feat_idx],
            y=[feat_name] * len(hi_sv),
            mode="markers",
            marker=dict(
                size=4, opacity=0.5,
                color=X_df.iloc[:, feat_idx].values,
                colorscale="RdBu_r", showscale=bool(feat_idx == top15_idx[-1]),
                colorbar=dict(title="Feature value", len=0.6),
            ),
            name=feat_name, showlegend=False,
            hovertemplate=f"<b>{feat_name}</b><br>SHAP: %{{x:.3f}}<extra></extra>",
        ))
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title="SHAP Beeswarm — High Risk Class<br>"
              "<sup>Each dot = one patient · Red = high feature value · Blue = low</sup>",
        xaxis_title="SHAP value (impact on High Risk prediction)",
        plot_bgcolor="white", paper_bgcolor="white",
        height=480, margin=dict(l=160),
    )
    fig.write_html(str(OUT / "shap_beeswarm.html"), include_plotlyjs="cdn")

    # Waterfall for single patient (highest-risk predicted)
    pred_proba_high = [sv_list[2][i].sum() for i in range(len(X_df))]
    sample_idx = int(np.argmax(pred_proba_high))
    sv_sample  = sv_list[2][sample_idx]
    idx_sort   = np.argsort(np.abs(sv_sample))[-10:]
    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=["relative"] * len(idx_sort) + ["total"],
        x=list(sv_sample[idx_sort]) + [sv_sample[idx_sort].sum()],
        y=[features[i] for i in idx_sort] + ["→ Final SHAP"],
        connector=dict(line=dict(color="gray", width=0.5)),
        increasing=dict(marker_color="#EF4444"),
        decreasing=dict(marker_color="#22C55E"),
        totals=dict(marker_color="#7F77DD"),
    ))
    fig.update_layout(
        title=f"SHAP Waterfall — Highest-Risk Patient (sample #{sample_idx})<br>"
              "<sup>Red bars push toward High Risk · Green bars push away</sup>",
        xaxis_title="SHAP value",
        plot_bgcolor="white", paper_bgcolor="white",
        height=440, margin=dict(l=160),
    )
    fig.write_html(str(OUT / "shap_waterfall.html"), include_plotlyjs="cdn")

    print(f"  Saved 5 SHAP charts → {OUT}/")
    return sv_list, imp_df


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7 — Save artifacts
# ═══════════════════════════════════════════════════════════════════════════════

def step7_save(model, scaler, features, best_name, results):
    joblib.dump(model,   MOD / "best_model.pkl")
    joblib.dump(scaler,  MOD / "scaler.pkl")
    joblib.dump(features,MOD / "features.pkl")

    summary = {
        "best_model":  best_name,
        "n_features":  len(features),
        "features":    features,
        "cv_results":  results,
    }
    import json
    (MOD / "model_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  Saved model artifacts → {MOD}/")


# ═══════════════════════════════════════════════════════════════════════════════
# Dashboard index
# ═══════════════════════════════════════════════════════════════════════════════

def build_index(best_name, results):
    cards = [
        ("eda_class_balance.html",       "📊", "Class Balance",          "Risk label distribution across 2,000 patients"),
        ("eda_clinical_distributions.html","🎻","Clinical Distributions","Violin plots of all clinical features by risk class"),
        ("eda_correlation.html",         "🔥", "Correlation Heatmap",    "Pearson correlations between all features"),
        ("eda_prs_hba1c.html",           "🧬", "PRS vs HbA1c",          "Genetic risk vs glycated haemoglobin scatter"),
        ("eda_snp_dosage.html",          "🔬", "SNP Dosage by Class",    "Mean risk-allele dosage per SNP per class"),
        ("feature_selection_mi.html",    "📐", "Feature Selection",      "Mutual information scores (blue = selected)"),
        ("model_comparison.html",        "🏆", "Model Comparison",       "RF vs XGBoost vs SVM — 5-fold CV"),
        ("confusion_matrix.html",        "🎯", "Confusion Matrix",       f"{best_name} predictions vs ground truth"),
        ("roc_curves.html",              "📈", "ROC Curves",             "One-vs-Rest AUC per risk class"),
        ("pr_curves.html",               "📉", "Precision–Recall",       "Average precision per risk class"),
        ("shap_global_importance.html",  "💡", "SHAP Global",            "Mean |SHAP| averaged across all classes"),
        ("shap_per_class.html",          "🎨", "SHAP per Class",         "Top-15 features for each risk level"),
        ("shap_beeswarm.html",           "🐝", "SHAP Beeswarm",          "Per-patient SHAP scatter for High Risk"),
        ("shap_waterfall.html",          "🌊", "SHAP Waterfall",         "Single patient explanation — highest risk"),
    ]
    best_res  = results[best_name]
    cards_html = "\n".join(f"""
      <a class="card" href="{href}" target="_blank">
        <span class="card-icon">{icon}</span>
        <div><strong>{title}</strong><br><small>{desc}</small></div>
      </a>""" for href, icon, title, desc in cards)

    html = f"""<!DOCTYPE html><html lang="en"><head>
<meta charset="UTF-8"><title>Diabetes Risk Predictor</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0F172A;color:#E2E8F0}}
  .hdr{{background:linear-gradient(135deg,#1E3A5F,#1a5276);padding:28px 40px;border-bottom:1px solid #334155}}
  .hdr h1{{font-size:22px;font-weight:600;color:#F1F5F9;margin-bottom:4px}}
  .hdr p{{color:#94A3B8;font-size:13px}}
  .wrap{{max-width:1100px;margin:0 auto;padding:28px 20px}}
  .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-bottom:28px}}
  .stat{{background:#1E293B;border-radius:10px;padding:16px;text-align:center;border:1px solid #334155}}
  .stat .n{{font-size:26px;font-weight:600;color:#60A5FA}}
  .stat .l{{font-size:11px;color:#94A3B8;text-transform:uppercase;letter-spacing:.4px;margin-top:3px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:14px}}
  .card{{background:#1E293B;border:1px solid #334155;border-radius:12px;padding:16px 18px;
         display:flex;align-items:center;gap:12px;text-decoration:none;color:#E2E8F0;transition:border-color .2s}}
  .card:hover{{border-color:#60A5FA}}
  .card-icon{{font-size:26px;flex-shrink:0}}
  .card small{{color:#64748B;font-size:11px}}
  .card strong{{font-size:13px}}
  .ftr{{text-align:center;color:#475569;font-size:12px;margin-top:36px;padding-bottom:20px}}
</style></head><body>
<div class="hdr">
  <h1>🧬 Diabetes Risk Predictor — Pipeline Dashboard</h1>
  <p>Genetic + Clinical features · 3-class risk (Low / Medium / High) · 2,000 synthetic patients</p>
</div>
<div class="wrap">
  <div class="stats">
    <div class="stat"><div class="n">2,000</div><div class="l">Patients</div></div>
    <div class="stat"><div class="n">23</div><div class="l">Features</div></div>
    <div class="stat"><div class="n">10</div><div class="l">SNPs</div></div>
    <div class="stat"><div class="n" style="color:#22C55E">{best_res['Accuracy']:.3f}</div><div class="l">CV Accuracy</div></div>
    <div class="stat"><div class="n" style="color:#F59E0B">{best_res['F1 Macro']:.3f}</div><div class="l">F1 Macro</div></div>
    <div class="stat"><div class="n" style="color:#EF4444">{best_res['ROC-AUC (OvR)']:.3f}</div><div class="l">ROC-AUC</div></div>
  </div>
  <div class="grid">{cards_html}</div>
</div>
<div class="ftr">Best model: <strong>{best_name}</strong> &nbsp;|&nbsp;
Built by Rayala Madhu Bhanu Varma · GenepoweRx</div>
</body></html>"""
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"  Dashboard → {OUT}/index.html")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("  Diabetes Risk Predictor — Full ML Pipeline")
    print("="*60)

    print("\n[1/7] Loading data …")
    df = step1_load()

    print("\n[2/7] EDA …")
    step2_eda(df)

    print("\n[3/7] Preprocessing & feature selection …")
    X_tr, X_te, X_tr_sc, X_te_sc, y_tr, y_te, features, scaler, mi_df = step3_preprocess(df)

    print("\n[4/7] Model comparison …")
    models, results, best_name = step4_model_comparison(X_tr_sc, y_tr)

    print(f"\n[5/7] Evaluating {best_name} on test set …")
    model, y_proba = step5_evaluate(models, best_name, X_tr_sc, X_te_sc, y_tr, y_te, features)

    print("\n[6/7] SHAP explainability …")
    sv_list, imp_df = step6_shap(model, best_name, X_te_sc, y_te, features)

    print("\n[7/7] Saving artifacts …")
    step7_save(model, scaler, features, best_name, results)
    build_index(best_name, results)

    print(f"\n{'='*60}")
    print(f"  Done! Open output/index.html to explore all charts.")
    print(f"  Run the Streamlit app:  streamlit run app.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
