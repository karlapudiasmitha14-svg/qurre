import joblib
import pandas as pd

artifact = joblib.load("models/pcos_tier1_v1.joblib")
pipe = artifact["pipeline"]
features = artifact["features"]

LABELS = {
    "Age (yrs)": "Age",
    "BMI": "Body mass index",
    "Cycle(R/I)": "Cycle regularity",
    "Cycle length(days)": "Period length (days of bleeding)",
    "Weight gain(Y/N)": "Recent weight gain",
    "hair growth(Y/N)": "Excess hair growth",
    "Skin darkening (Y/N)": "Skin darkening",
    "Hair loss(Y/N)": "Hair loss",
    "Pimples(Y/N)": "Pimples / acne",
    "Fast food (Y/N)": "Fast food habit",
    "Reg.Exercise(Y/N)": "Regular exercise",
    "WHR": "Waist-to-hip ratio",
}

def risk_band(pct):
    if pct <= 25: return "Low"
    if pct <= 50: return "Moderate"
    if pct <= 75: return "Elevated"
    return "High"

def predict_risk(answers):
    row = pd.DataFrame([answers])[features]
    prob = float(pipe.predict_proba(row)[0, 1])
    pct = round(prob * 100)

    z = pipe.named_steps["scale"].transform(pipe.named_steps["imp"].transform(row))[0]
    coefs = pipe.named_steps["model"].coef_[0]
    contrib = coefs * z

    factors = sorted(zip(features, contrib), key=lambda x: abs(x[1]), reverse=True)[:5]
    return {
        "risk_percent": pct,
        "risk_band": risk_band(pct),
        "factors": [
            {"factor": LABELS[f], "effect": "raises" if c > 0 else "lowers", "strength": round(float(c), 2)}
            for f, c in factors
        ],
    }

if __name__ == "__main__":
    sample = {
        "Age (yrs)": 24, "BMI": 28, "Cycle(R/I)": 4, "Cycle length(days)": 7,
        "Weight gain(Y/N)": 1, "hair growth(Y/N)": 1, "Skin darkening (Y/N)": 1,
        "Hair loss(Y/N)": 0, "Pimples(Y/N)": 1, "Fast food (Y/N)": 1,
        "Reg.Exercise(Y/N)": 0, "WHR": 0.9,
    }
    result = predict_risk(sample)
    print(f"Risk: {result['risk_percent']}% ({result['risk_band']})")
    for f in result["factors"]:
        print(f"  {f['factor']}: {f['effect']} estimated risk ({f['strength']})")
    print("\nThis is a screening result, not a diagnosis.")