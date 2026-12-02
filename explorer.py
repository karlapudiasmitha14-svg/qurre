import pandas as pd

df = pd.read_excel("data/PCOS_data_without_infertility.xlsx", sheet_name="Full_new")

# clean column names (remove stray spaces) and drop useless columns
df.columns = df.columns.str.strip()
df = df.drop(columns=["Unnamed: 44", "Sl. No", "Patient File No."], errors="ignore")

print("Shape:", df.shape)

print("\nPCOS vs not:")
print(df["PCOS (Y/N)"].value_counts())

print("\nColumns with missing values:")
missing = df.isna().sum()
print(missing[missing > 0])

tier1 = ["Age (yrs)", "BMI", "Cycle(R/I)", "Cycle length(days)",
         "Weight gain(Y/N)", "hair growth(Y/N)", "Skin darkening (Y/N)",
         "Hair loss(Y/N)", "Pimples(Y/N)", "Fast food (Y/N)",
         "Reg.Exercise(Y/N)", "Waist:Hip Ratio"]
print("\nTier 1 feature summary:")
print(df[tier1].describe().T)

print("\nCycle(R/I) values:")
print(df["Cycle(R/I)"].value_counts())