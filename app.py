from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import shap

app = Flask(__name__)

# Model aur SHAP explainer startup par ek hi baar load karo
pipe = joblib.load("loan_default_model.joblib")
prep = pipe.named_steps["prep"]
model = pipe.named_steps["model"]
explainer = shap.TreeExplainer(model)
feat_names = [f.replace("num__", "").replace("cat__", "") for f in prep.get_feature_names_out()]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        income = float(data["person_income"])
        loan_amnt = float(data["loan_amnt"])
        threshold = float(data.get("threshold", 0.20))

        if income <= 0:
            return jsonify({"error": "Income must be greater than 0"}), 400

        input_df = pd.DataFrame([{
            "person_age": float(data["person_age"]),
            "person_income": income,
            "person_home_ownership": data["person_home_ownership"],
            "person_emp_length": float(data["person_emp_length"]),
            "loan_intent": data["loan_intent"],
            "loan_grade": data["loan_grade"],
            "loan_amnt": loan_amnt,
            "loan_int_rate": float(data["loan_int_rate"]),
            "loan_percent_income": round(loan_amnt / income, 4),
            "cb_person_default_on_file": data["cb_person_default_on_file"],
            "cb_person_cred_hist_length": float(data["cb_person_cred_hist_length"]),
        }])

        prob = float(pipe.predict_proba(input_df)[0, 1])
        decision = "REJECT" if prob >= threshold else "APPROVE"

        # Top 5 SHAP reasons nikalo
        X_trans = prep.transform(input_df)
        shap_vals = np.asarray(explainer.shap_values(X_trans)).flatten()
        contrib = pd.Series(shap_vals, index=feat_names)
        top5 = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)

        reasons = [
            {
                "feature": feat,
                "impact": round(float(val), 3),
                "direction": "Increases Risk" if val > 0 else "Reduces Risk"
            }
            for feat, val in top5.items()
        ]

        return jsonify({
            "probability": round(prob, 4),
            "decision": decision,
            "loan_percent_income": round(loan_amnt / income, 2),
            "reasons": reasons
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)