import pandas as pd

df = pd.read_excel("data/PCOS_data_without_infertility.xlsx", sheet_name="Full_new")
df.columns = df.columns.str.strip()

# recalculate BMI and waist-hip ratio because the original columns are mostly empty
df["BMI"] = df["Weight (Kg)"] / (df["Height(Cm)"] / 100) ** 2
df["WHR"] = df["Waist(inch)"] / df["Hip(inch)"]

features = ["Age (yrs)", "BMI", "Cycle(R/I)", "Cycle length(days)",
            "Weight gain(Y/N)", "hair growth(Y/N)", "Skin darkening (Y/N)",
            "Hair loss(Y/N)", "Pimples(Y/N)", "Fast food (Y/N)",
            "Reg.Exercise(Y/N)", "WHR"]
target = "PCOS (Y/N)"

data = df[features + [target]].copy()

print("Missing values after fixing:")
print(data.isna().sum())
print()
print(data[["BMI", "WHR"]].describe())

data.to_csv("data/tier1_clean.csv", index=False)
print("\nSaved data/tier1_clean.csv")