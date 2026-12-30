import pandas as pd

df = pd.read_csv("credit_risk_dataset.csv")
print("Rows before cleaning:", len(df))

# 1. Remove exact duplicate rows
df = df.drop_duplicates()

# 2. Remove impossible ages (> 100 years)
df = df[df["person_age"] <= 100]

# 3. Remove impossible work lengths (> 60 years, while keeping NaN rows for now)
df = df[(df["person_emp_length"] <= 60) | (df["person_emp_length"].isna())]

print("Rows after cleaning:", len(df))
print("\nNew max age:", df["person_age"].max())
print("New max emp length:", df["person_emp_length"].max())
print("\nStill missing (we will fix after train/test split):")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Save the cleaned file for Stage 4
df.to_csv("credit_risk_clean.csv", index=False)
print("\nSaved credit_risk_clean.csv!")