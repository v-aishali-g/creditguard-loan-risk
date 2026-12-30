import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import confusion_matrix, precision_score, recall_score
from xgboost import XGBClassifier

df = pd.read_csv("credit_risk_clean.csv")
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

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

pipe = Pipeline([
    ("prep", preprocessor),
    ("model", XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=4))
])

# Sirf train data par CV probabilities nikalo (X_test abhi bhi locked hai!)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
probs = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]

print(f"{'Thresh':>6} | {'TP':>5} | {'FP':>5} | {'FN':>5} | {'Recall':>6} | {'Prec':>6} | {'Cost (5*FN+FP)':>14}")
print("-" * 68)

best_t, best_cost = 0.5, float("inf")
for t in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
    preds = (probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_train, preds).ravel()
    rec = recall_score(y_train, preds)
    prec = precision_score(y_train, preds)
    cost = (fn * 5) + (fp * 1)
    print(f"{t:>6.2f} | {tp:>5} | {fp:>5} | {fn:>5} | {rec:>6.3f} | {prec:>6.3f} | {cost:>14}")
    if cost < best_cost:
        best_cost, best_t = cost, t

print(f"\nBest Threshold for Bank: {best_t:.2f} (Lowest Cost: {best_cost})")