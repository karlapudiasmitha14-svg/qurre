from predict import predict_risk

low = {
    "Age (yrs)": 24, "BMI": 21, "Cycle(R/I)": 2, "Cycle length(days)": 5,
    "Weight gain(Y/N)": 0, "hair growth(Y/N)": 0, "Skin darkening (Y/N)": 0,
    "Hair loss(Y/N)": 0, "Pimples(Y/N)": 0, "Fast food (Y/N)": 0,
    "Reg.Exercise(Y/N)": 1, "WHR": 0.8,
}
result = predict_risk(low)
print(f"Risk: {result['risk_percent']}% ({result['risk_band']})")
for f in result["factors"]:
    print(f"  {f['factor']}: {f['effect']} estimated risk ({f['strength']})")