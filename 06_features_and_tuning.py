import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier

df = pd.read_csv("credit_risk_clean.csv")

# 3 naye features banane ka function (har row apna math khud karti hai -> zero leakage)
def add_features(data):
    d = data.copy()
    d["annual_interest_cost"] = d["loan_amnt"] * (d["loan_int_rate"] / 100.0)
    d["emp_to_age_ratio"] = d["person_emp_length"] / d["person_age"]
    d["cred_to_age_ratio"] = d["cb_person_cred_hist_length"] / d["person_age"]
    return d

def make_pipeline(X_sample):
    num_cols = X_sample.select_dtypes(include=["number"]).columns
    cat_cols = X_sample.select_dtypes(exclude=["number"]).columns
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), cat_cols)
    ])
    model = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=4)
    return Pipeline([("prep", prep), ("model", model)])

# Split (same random_state=42 taaki X_test locked rahe)
X_old = df.drop("loan_status", axis=1)
y = df["loan_status"]
X_train_old, _, y_train, _ = train_test_split(X_old, y, test_size=0.2, stratify=y, random_state=42)

# Naye features add karo
X_train_new = add_features(X_train_old)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 1. Compare: Old features vs New features
old_score = cross_val_score(make_pipeline(X_train_old), X_train_old, y_train, cv=cv, scoring="average_precision", n_jobs=1).mean()
new_score = cross_val_score(make_pipeline(X_train_new), X_train_new, y_train, cv=cv, scoring="average_precision", n_jobs=1).mean()

print(f"Old Features PR-AUC : {old_score:.4f}")
print(f"New Features PR-AUC : {new_score:.4f}")

# Jo jeeta uspar Hyperparameter Tuning chalao
X_best = X_train_new if new_score >= old_score else X_train_old
print("\nTuning XGBoost on:", "New Features" if new_score >= old_score else "Old Features")

param_grid = {
    "model__n_estimators": [150, 250, 350],
    "model__max_depth": [4, 5, 6, 7],
    "model__learning_rate": [0.05, 0.08, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
}

search = RandomizedSearchCV(
    make_pipeline(X_best),
    param_distributions=param_grid,
    n_iter=10,
    cv=cv,
    scoring="average_precision",
    random_state=42,
    n_jobs=1
)
search.fit(X_best, y_train)

print(f"Tuned XGBoost PR-AUC: {search.best_score_:.4f}")
print("Best Params:", search.best_params_)