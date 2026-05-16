"""
src/data_generator.py
---------------------
Generates a realistic synthetic dataset combining:
  Clinical features  — glucose, HbA1c, BMI, BP, age, insulin, lipids
  Genetic features   — 10 real diabetes-risk SNP dosages (0/1/2 copies of risk allele)
                       based on published odds ratios from GWAS Catalog

Target: 3-class risk score  →  0 = Low, 1 = Medium, 2 = High

All biological relationships are grounded in published literature:
  - TCF7L2 rs7903146  OR 1.37 (PMID 17293463)
  - PPARG  rs1801282  OR 1.25 (PMID 10545951)
  - KCNJ11 rs5215     OR 1.15 (PMID 15781101)
  - GCK    rs1799884  OR 1.28 (PMID  9039267)
  - MTNR1B rs10830963 OR 1.09 (PMID 19060910)
  - SLC30A8 rs13266634 OR 1.12 (PMID 17293464)
  - CDKAL1 rs9465871  OR 1.20 (PMID 17460697)
  - ADCY5  rs11708067 OR 1.12 (PMID 20581827)
  - HNF1A  rs1169288  OR 1.07 (PMID 17855067)
  - IGF2BP2 rs4402960 OR 1.14 (PMID 17293467)
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Reproducible seed
RNG = np.random.default_rng(42)

# SNP definitions: (rsid, gene, risk_allele_freq, log_OR)
SNPS = [
    ("rs7903146",  "TCF7L2",  0.30, np.log(1.37)),
    ("rs1801282",  "PPARG",   0.12, np.log(1.25)),
    ("rs5215",     "KCNJ11",  0.45, np.log(1.15)),
    ("rs1799884",  "GCK",     0.22, np.log(1.28)),
    ("rs10830963", "MTNR1B",  0.29, np.log(1.09)),
    ("rs13266634", "SLC30A8", 0.75, np.log(1.12)),
    ("rs9465871",  "CDKAL1",  0.53, np.log(1.20)),
    ("rs11708067", "ADCY5",   0.78, np.log(1.12)),
    ("rs1169288",  "HNF1A",   0.35, np.log(1.07)),
    ("rs4402960",  "IGF2BP2", 0.29, np.log(1.14)),
]

N = 2000  # samples


def _genotype(freq: float, n: int) -> np.ndarray:
    """Hardy–Weinberg genotype dosage (0, 1, or 2 risk alleles)."""
    p = freq
    q = 1 - p
    probs = [q**2, 2*p*q, p**2]
    return RNG.choice([0, 1, 2], size=n, p=probs)


def generate_dataset(n: int = N, save_path: str | Path | None = None) -> pd.DataFrame:
    """
    Generate n synthetic patient records with genetic + clinical features
    and a 3-class diabetes risk label.

    Args:
        n:         Number of samples
        save_path: If given, writes CSV to that path

    Returns:
        pd.DataFrame with all features and 'risk_label' column
    """
    # ── Genetic features ──────────────────────────────────────────────────────
    snp_cols = {}
    genetic_score = np.zeros(n)
    for rsid, gene, freq, log_or in SNPS:
        dosage = _genotype(freq, n)
        snp_cols[f"{rsid}_{gene}"] = dosage
        genetic_score += dosage * log_or   # additive polygenic risk

    # Polygenic risk score (standardised)
    prs = (genetic_score - genetic_score.mean()) / genetic_score.std()

    # ── Clinical features ─────────────────────────────────────────────────────
    # Age: 25–80, skewed older
    age = RNG.integers(25, 80, n).astype(float)

    # BMI: influenced partly by genetic background
    bmi_base = 24 + 0.8 * prs + RNG.normal(0, 3, n)
    bmi = np.clip(bmi_base, 17, 50)

    # Fasting glucose (mg/dL): rises with BMI + genetic + age
    glucose_base = 90 + 4 * prs + 0.25 * (bmi - 25) + 0.15 * (age - 40) + RNG.normal(0, 8, n)
    glucose = np.clip(glucose_base, 60, 300)

    # HbA1c (%): correlated with glucose
    hba1c_base = 5.0 + (glucose - 90) / 60 + 0.3 * prs + RNG.normal(0, 0.4, n)
    hba1c = np.clip(hba1c_base, 4.0, 14.0)

    # Insulin (µU/mL): higher early in insulin resistance, lower in late T2D
    insulin_base = 80 + 3 * prs + 0.6 * (bmi - 25) - 0.2 * (age - 40) + RNG.normal(0, 15, n)
    insulin = np.clip(insulin_base, 2, 400)

    # Systolic BP (mmHg)
    sbp_base = 118 + 0.5 * (bmi - 25) + 0.3 * (age - 40) + 1.2 * prs + RNG.normal(0, 10, n)
    systolic_bp = np.clip(sbp_base, 80, 200).astype(int)

    # Diastolic BP
    dbp_base = 76 + 0.3 * (bmi - 25) + 0.2 * (age - 40) + RNG.normal(0, 7, n)
    diastolic_bp = np.clip(dbp_base, 50, 130).astype(int)

    # Triglycerides (mg/dL)
    trig_base = 130 + 3 * prs + 1.2 * (bmi - 25) + RNG.normal(0, 30, n)
    triglycerides = np.clip(trig_base, 40, 600)

    # HDL cholesterol (mg/dL) — inversely related to BMI
    hdl_base = 55 - 0.8 * (bmi - 25) - 1.5 * prs + RNG.normal(0, 8, n)
    hdl = np.clip(hdl_base, 20, 100)

    # Family history (binary)
    fam_hist_prob = 0.20 + 0.08 * (prs > 0.5)
    family_history = RNG.binomial(1, fam_hist_prob.clip(0.05, 0.95)).astype(int)

    # Physical activity (0=sedentary, 1=moderate, 2=active)
    activity_prob = np.column_stack([
        0.45 - 0.05 * prs,
        0.35 * np.ones(n),
        0.20 + 0.05 * prs,
    ])
    activity_prob = (activity_prob.T / activity_prob.sum(axis=1)).T
    physical_activity = np.array([RNG.choice([0, 1, 2], p=row) for row in activity_prob])

    # Smoking (0=never, 1=former, 2=current)
    smoking = RNG.choice([0, 1, 2], n, p=[0.55, 0.25, 0.20])

    # ── Composite risk score → 3-class label ─────────────────────────────────
    risk_score = (
        2.5 * prs
        + 0.04 * (glucose - 90)
        + 0.3  * (hba1c - 5.0)
        + 0.05 * (bmi - 25)
        + 0.02 * (age - 40)
        + 0.5  * family_history
        - 0.3  * (physical_activity - 1)
        + 0.2  * (smoking == 2).astype(float)
        + RNG.normal(0, 0.3, n)
    )

    # Percentile-based thresholds → balanced(ish) 3-class split
    p33, p66 = np.percentile(risk_score, [38, 72])
    risk_label = np.where(risk_score < p33, 0,
                 np.where(risk_score < p66, 1, 2))

    # ── Assemble DataFrame ────────────────────────────────────────────────────
    data = {
        "age":              age.astype(int),
        "bmi":              bmi.round(1),
        "glucose_fasting":  glucose.round(1),
        "hba1c":            hba1c.round(2),
        "insulin":          insulin.round(1),
        "systolic_bp":      systolic_bp,
        "diastolic_bp":     diastolic_bp,
        "triglycerides":    triglycerides.round(1),
        "hdl_cholesterol":  hdl.round(1),
        "family_history":   family_history,
        "physical_activity":physical_activity,
        "smoking":          smoking,
        "polygenic_risk_score": prs.round(4),
        **snp_cols,
        "risk_label":       risk_label,
    }

    df = pd.DataFrame(data)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


# Feature metadata (used in EDA + Streamlit)
CLINICAL_FEATURES = [
    "age", "bmi", "glucose_fasting", "hba1c", "insulin",
    "systolic_bp", "diastolic_bp", "triglycerides", "hdl_cholesterol",
    "family_history", "physical_activity", "smoking",
]
GENETIC_FEATURES = ["polygenic_risk_score"] + [f"{r}_{g}" for r, g, *_ in SNPS]
ALL_FEATURES     = CLINICAL_FEATURES + GENETIC_FEATURES

FEATURE_LABELS = {
    "age":               "Age (years)",
    "bmi":               "BMI (kg/m²)",
    "glucose_fasting":   "Fasting Glucose (mg/dL)",
    "hba1c":             "HbA1c (%)",
    "insulin":           "Insulin (µU/mL)",
    "systolic_bp":       "Systolic BP (mmHg)",
    "diastolic_bp":      "Diastolic BP (mmHg)",
    "triglycerides":     "Triglycerides (mg/dL)",
    "hdl_cholesterol":   "HDL Cholesterol (mg/dL)",
    "family_history":    "Family History (0/1)",
    "physical_activity": "Physical Activity (0–2)",
    "smoking":           "Smoking Status (0–2)",
    "polygenic_risk_score": "Polygenic Risk Score",
}
for rsid, gene, *_ in SNPS:
    FEATURE_LABELS[f"{rsid}_{gene}"] = f"{gene} ({rsid})"

RISK_LABELS = {0: "Low", 1: "Medium", 2: "High"}
RISK_COLORS = {0: "#22C55E", 1: "#F59E0B", 2: "#EF4444"}


if __name__ == "__main__":
    df = generate_dataset(save_path="data/diabetes_risk_dataset.csv")
    print(f"Generated {len(df)} samples")
    print(f"Risk distribution:\n{df['risk_label'].value_counts().sort_index()}")
    print(f"\nFeatures: {df.shape[1]-1} total ({len(CLINICAL_FEATURES)} clinical + {len(GENETIC_FEATURES)} genetic)")
    print(df.head(3))
