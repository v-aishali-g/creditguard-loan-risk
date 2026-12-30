import pandas as pd
import numpy as np
import joblib
import shap
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, precision_score, recall_score
from xgboost import XGBClassifier

# 1. Data load aur wahi same 80/20 split
df = pd.read_csv("credit_risk_clean.csv")
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_test = X_test.reset_index(drop=True)
y_test = y_test.reset_index(drop=True)

num_cols = X.select_dtypes(include=["number"]).columns
cat_cols = X.select_dtypes(exclude=["number"]).columns

preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), cat_cols)
])

# 2. Best Tuned XGBoost ko full X_train par train karo
final_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", XGBClassifier(
        n_estimators=350,
        max_depth=6,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4
    ))
])
final_pipe.fit(X_train, y_train)

# 3. FINAL EXAM: Locked X_test par check (threshold = 0.20)
threshold = 0.20
test_probs = final_pipe.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, test_preds).ravel()
print("=== FINAL TEST SET RESULTS (Threshold 0.20) ===")
print(f"ROC-AUC   : {roc_auc_score(y_test, test_probs):.4f}")
print(f"PR-AUC    : {average_precision_score(y_test, test_probs):.4f}")
print(f"Recall    : {recall_score(y_test, test_preds):.4f}")
print(f"Precision : {precision_score(y_test, test_preds):.4f}")
print(f"Confusion : TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# 4. SHAP: 1 flagged applicant kyun reject hua?
prep = final_pipe.named_steps["prep"]
model = final_pipe.named_steps["model"]
X_test_trans = prep.transform(X_test)
feature_names = prep.get_feature_names_out()

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_trans[:100])

flagged_idx = int(np.where(test_preds[:100] == 1)[0][0])
print(f"\n=== EXPLAINING 1 FLAGGED APPLICANT (Row #{flagged_idx}) ===")
print(f"Predicted Default Risk: {test_probs[flagged_idx]*100:.1f}% | Actual Status: {y_test[flagged_idx]}")

contrib = pd.Series(shap_values[flagged_idx], index=feature_names)
top_reasons = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)
print("\nTop 5 reasons (+ risk badhaya, - risk kam kiya):")
for feat, val in top_reasons.items():
    clean_name = feat.replace("num__", "").replace("cat__", "")
    print(f"  {clean_name:<30}: {val:+.3f}")

# 5. FAIRNESS CHECK: Age groups ke hisaab se rejection rate
print("\n=== AGE FAIRNESS CHECK ===")
fair_df = pd.DataFrame({
    "age_group": pd.cut(X_test["person_age"], bins=[18, 25, 35, 100], labels=["18-25", "26-35", "36+"]),
    "actual_default": y_test,
    "predicted_reject": test_preds
})
summary = fair_df.groupby("age_group", observed=False).agg(
    applicants=("actual_default", "count"),
    actual_default_rate=("actual_default", "mean"),
    model_reject_rate=("predicted_reject", "mean")
)
print(summary.round(3))

# 6. Model save karo Stage 10 ke liye
joblib.dump(final_pipe, "loan_default_model.joblib")
print("\nSaved loan_default_model.joblib successfully!")