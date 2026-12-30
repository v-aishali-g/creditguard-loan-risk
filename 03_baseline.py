import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, recall_score

# 1. Clean data load karo
df = pd.read_csv("credit_risk_clean.csv")
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# 2. Stratified Train/Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Numeric aur Text columns alag karo
num_cols = X.select_dtypes(include=["number"]).columns
cat_cols = X.select_dtypes(exclude=["number"]).columns

# 3. Leak-free Preprocessing (sirf train data se seekhega)
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

# 4. Teen models compare karo (Baseline vs Overfit vs Fixed)
models = {
    "Logistic Regression (Baseline)": LogisticRegression(max_iter=1000),
    "Decision Tree (Overfit)"       : DecisionTreeClassifier(random_state=42),
    "Decision Tree (Fixed depth=6)" : DecisionTreeClassifier(max_depth=6, random_state=42),
}

for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)

    train_f1 = f1_score(y_train, pipe.predict(X_train))
    test_f1 = f1_score(y_test, pipe.predict(X_test))
    test_recall = recall_score(y_test, pipe.predict(X_test))

    print(f"\n{name}")
    print(f"  Train F1: {train_f1:.3f} | Test F1: {test_f1:.3f} | Defaulter Recall: {test_recall:.3f}")