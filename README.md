# CreditGuard AI — Loan Default & Credit Risk Predictor

An end-to-end machine learning web application for credit risk underwriting. Built with a tuned **XGBoost** pipeline, **SHAP** explainability, asymmetric business-cost threshold optimization, and a **Flask** REST API + interactive FinTech dashboard.

**Live Demo:** https://creditguard-ai-ujc0.onrender.com  
*(Hosted on Render Free Tier — initial load may take 30–50 seconds after inactivity.)*

---

## Key Highlights
- **Strong Holdout Performance:** Achieved **0.956 ROC-AUC** and **0.917 PR-AUC** on 6,482 unseen test loans with zero data leakage (full `scikit-learn` preprocessing + model pipeline).
- **Business-Cost Threshold Tuning:** Modeled a **5:1 asymmetric cost** (`5 × Missed Default + 1 × Good Customer Rejected`), lowering the decision cutoff from `0.50` to `0.20` to catch **84.8% of defaults** while cutting expected bank loss by **15.1%**.
- **Real-Time SHAP Explainability:** Computes per-applicant `TreeExplainer` SHAP values on every prediction to highlight the top 5 risk drivers.
- **Fairness Audit:** Evaluated rejection rates across age brackets (`18–25`, `26–35`, `36+`), confirming model rejections track true default rates consistently (`+2.3%` to `+3.7%` buffer).
- **Full-Stack Deployment:** Production Flask API (`POST /predict`) served via Gunicorn with a responsive Light/Dark dashboard, live risk cutoff slider, expected loss estimator (`PD × LGD × EAD`), session comparison table, and built-in API Inspector.

---

## Model Benchmark & Final Evaluation

| Model / Strategy | Recall | Precision | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression (Class Weights) | 0.775 | 0.550 | 0.870 | 0.719 |
| Random Forest (Default) | 0.717 | 0.964 | 0.930 | 0.881 |
| XGBoost + SMOTE | 0.722 | 0.957 | 0.932 | 0.882 |
| XGBoost (5-Fold CV Default) | 0.720 | 0.968 | 0.944 | 0.897 |
| **Tuned XGBoost (Holdout Test @ t=0.20)** | **0.848** | **0.754** | **0.956** | **0.917** |

**Holdout Confusion Matrix (`t = 0.20`):** `TN = 4,671` | `FP = 393` | `FN = 215` | `TP = 1,203`

---

## Project Structure
```text
├── 01_EDA.py                  # Exploratory data analysis & target imbalance check
├── 02_clean.py                # Outlier handling & dataset cleaning
├── 03_baseline.py             # Baseline Logistic Regression pipeline
├── 04_compare_models.py       # 5-fold CV comparison (RF, XGBoost, SMOTE, class weights)
├── 05_threshold_tuning.py     # Asymmetric 5:1 business cost threshold optimization
├── 06_features_and_tuning.py  # Feature engineering & hyperparameter tuning
├── 07_final_eval_and_shap.py  # Final holdout test, SHAP analysis, age fairness & model export
├── app.py                     # Flask backend & /predict REST API
├── templates/index.html       # Interactive Light/Dark FinTech dashboard
├── loan_default_model.joblib  # Serialized end-to-end pipeline
└── requirements.txt           # Pinned production dependencies
```

---

## Tech Stack
- **ML & Explainability:** Python, Scikit-learn, XGBoost, SHAP, Pandas, NumPy, Joblib
- **Backend & Deployment:** Flask, Gunicorn, Render
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, SVG Gauges & Charts

---

## Run Locally
```bash
git clone [https://github.com/v-aishali-g/creditguard-loan-risk.git](https://github.com/v-aishali-g/creditguard-loan-risk.git)
cd creditguard-loan-risk
pip install -r requirements.txt
python app.py
```
Open `http://127.0.0.1:5000` in your browser.
