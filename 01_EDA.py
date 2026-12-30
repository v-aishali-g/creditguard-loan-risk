import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("credit_risk_dataset.csv")

print("Shape:", df.shape)
print("\nTarget %:\n", df["loan_status"].value_counts(normalize=True))
print("\nMissing values:\n", df.isnull().sum())
print("\nSummary stats:\n", df.describe())

cols = ["person_age", "person_income", "loan_amnt", "loan_int_rate", "loan_status"]
df[cols].hist(figsize=(10, 6), bins=30)
plt.tight_layout()
plt.show()