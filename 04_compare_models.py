import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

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

ratio = (y_train == 0).sum() / (y_train == 1).sum()

experiments = {
    "LogReg + Class Weights": ImbPipeline([
        ("prep", preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]),
    "Random Forest (Default)": ImbPipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=4))
    ]),
    "Random Forest + Class Weights": ImbPipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=4))
    ]),
    "XGBoost (Default)": ImbPipeline([
        ("prep", preprocessor),
        ("model", XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=4))
    ]),
    "XGBoost + Class Weights": ImbPipeline([
        ("prep", preprocessor),
        ("model", XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, scale_pos_weight=ratio, random_state=42, n_jobs=4))
    ]),
    "XGBoost + SMOTE": ImbPipeline([
        ("prep", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("model", XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=4))
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
metrics = ["recall", "precision", "f1", "roc_auc", "average_precision"]

print(f"{'Model':<32} | {'Recall':>6} | {'Prec':>6} | {'F1':>6} | {'ROC':>6} | {'PR-AUC':>6}")
print("-" * 78)

for name, pipe in experiments.items():
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=metrics, n_jobs=1)
    print(
        f"{name:<32} | "
        f"{scores['test_recall'].mean():>6.3f} | "
        f"{scores['test_precision'].mean():>6.3f} | "
        f"{scores['test_f1'].mean():>6.3f} | "
        f"{scores['test_roc_auc'].mean():>6.3f} | "
        f"{scores['test_average_precision'].mean():>6.3f}"
    )