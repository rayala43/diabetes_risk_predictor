# 🧬 Diabetes Risk Predictor

End-to-end machine learning pipeline predicting **3-class diabetes risk** (Low / Medium / High) using a combination of **genetic SNP dosages** and **clinical features**. Includes full EDA, feature selection, model comparison, SHAP explainability, and a Streamlit app.

---

## Results

| Model | CV Accuracy | CV F1 Macro | CV ROC-AUC |
|---|---|---|---|
| **XGBoost** ⭐ | **0.892** | **0.892** | **0.980** |
| Random Forest | 0.882 | 0.882 | 0.976 |
| SVM (RBF) | 0.867 | 0.868 | 0.968 |

Test set accuracy: **91%** across all 3 risk classes.

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/diabetes-risk-predictor
cd diabetes-risk-predictor
pip install -r requirements.txt

# Step 1: Run the full pipeline (generates data, trains, saves all charts)
python src/pipeline.py

# Step 2: Launch the Streamlit app
streamlit run app.py
```

Open `output/index.html` to browse all 14 charts without Streamlit.

---

## Dataset

**2,000 synthetic patients** · **23 features** (12 clinical + 11 genetic)

### Clinical features
| Feature | Range | Clinical significance |
|---|---|---|
| Age | 25–80 years | Independent T2D risk factor |
| BMI | 17–50 kg/m² | Adiposity → insulin resistance |
| Fasting Glucose | 60–300 mg/dL | Primary diagnostic criterion |
| HbA1c | 4–14% | 3-month glycaemic control |
| Insulin | 2–400 µU/mL | Beta-cell function marker |
| Systolic / Diastolic BP | 80–200 / 50–130 mmHg | Metabolic syndrome component |
| Triglycerides | 40–600 mg/dL | Dyslipidaemia marker |
| HDL Cholesterol | 20–100 mg/dL | Cardioprotective lipid |
| Family History | 0/1 | Hereditary risk |
| Physical Activity | 0–2 | Lifestyle factor |
| Smoking | 0–2 | Metabolic risk modifier |

### Genetic features (SNPs — real published GWAS variants)
| Gene | rsID | Odds Ratio | Mechanism |
|---|---|---|---|
| TCF7L2 | rs7903146 | 1.37 | Impaired incretin effect |
| PPARG | rs1801282 | 1.25 | Reduced insulin sensitivity |
| KCNJ11 | rs5215 | 1.15 | Beta-cell K+ channel |
| GCK | rs1799884 | 1.28 | Glucokinase defect |
| MTNR1B | rs10830963 | 1.09 | Melatonin receptor |
| SLC30A8 | rs13266634 | 1.12 | Zinc transporter |
| CDKAL1 | rs9465871 | 1.20 | Beta-cell proliferation |
| ADCY5 | rs11708067 | 1.12 | Adenylate cyclase |
| HNF1A | rs1169288 | 1.07 | Transcription factor |
| IGF2BP2 | rs4402960 | 1.14 | Insulin secretion |

Genotypes follow **Hardy–Weinberg equilibrium** at published allele frequencies. Biological risk relationships are grounded in published GWAS literature.

---

## Pipeline Steps

```
src/pipeline.py
├── Step 1 — Load / generate data (2,000 samples)
├── Step 2 — EDA (5 charts: class balance, violin, correlation, PRS scatter, SNP dosage)
├── Step 3 — Preprocessing + mutual-info feature selection
├── Step 4 — 5-fold CV model comparison (RF, XGBoost, SVM)
├── Step 5 — Best model evaluation (confusion matrix, ROC, PR curves)
├── Step 6 — SHAP (global importance, per-class, beeswarm, waterfall)
└── Step 7 — Save model artifacts (models/) + dashboard index (output/)
```

---

## Streamlit App Pages

| Page | Content |
|---|---|
| **🩺 Patient Predictor** | Sliders for all clinical + SNP inputs → risk badge + probabilities + SHAP waterfall |
| **📊 EDA Explorer** | Interactive EDA: violin plots, correlation heatmap, PRS scatter, SNP dosage |
| **🏆 Model Performance** | CV comparison, confusion matrix, ROC curves, PR curves |
| **💡 SHAP Explainability** | Global importance, per-class bar, beeswarm, per-patient waterfall |

<img width="1619" height="884" alt="image" src="https://github.com/user-attachments/assets/73d4e629-377c-4a2c-97bf-bdcf2324e5fb" />

---

## Project Structure

```
diabetes_predictor/
├── app.py                          # Streamlit app (4 pages)
├── src/
│   ├── data_generator.py           # Synthetic dataset generator
│   └── pipeline.py                 # Full ML pipeline
├── data/
│   └── diabetes_risk_dataset.csv   # Generated on first run
├── models/
│   ├── best_model.pkl              # Trained XGBoost model
│   ├── scaler.pkl                  # StandardScaler
│   ├── features.pkl                # Selected feature list
│   └── model_summary.json          # CV results
├── output/
│   ├── index.html                  # Dashboard linking all charts
│   ├── eda_*.html                  # 5 EDA charts
│   ├── model_comparison.html
│   ├── confusion_matrix.html
│   ├── roc_curves.html
│   ├── pr_curves.html
│   └── shap_*.html                 # 5 SHAP charts
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Layer | Library |
|---|---|
| ML models | scikit-learn, XGBoost |
| Explainability | SHAP |
| App | Streamlit |
| Charts | Plotly |
| Data | pandas, numpy |

---

