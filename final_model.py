import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, recall_score, precision_score,
                             fbeta_score, brier_score_loss, confusion_matrix)

data = pd.read_csv("data/tier1_clean.csv")
X = data.drop(columns=["PCOS (Y/N)"])
y = data["PCOS (Y/N)"]

# same split as before (random_state=42), so the test set is the same one
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipe = Pipeline([
    ("imp", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000)),
])

# choose the decision threshold using ONLY training data (cross-validated predictions)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_prob = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]

thresholds = np.arange(0.05, 0.95, 0.01)
f2_scores = [fbeta_score(y_train, (cv_prob >= t).astype(int), beta=2) for t in thresholds]
best_t = float(thresholds[int(np.argmax(f2_scores))])
print(f"Chosen threshold (best F2 on training CV): {best_t:.2f}")

# train the final model on the training set, then test ONCE
pipe.fit(X_train, y_train)
prob = pipe.predict_proba(X_test)[:, 1]
pred = (prob >= best_t).astype(int)

print("\n=== Final test results (reported once) ===")
print(f"ROC-AUC:   {roc_auc_score(y_test, prob):.3f}")
print(f"Recall:    {recall_score(y_test, pred):.3f}")
print(f"Precision: {precision_score(y_test, pred):.3f}")
print(f"F2:        {fbeta_score(y_test, pred, beta=2):.3f}")
print(f"Brier:     {brier_score_loss(y_test, prob):.3f}")
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

# save the model so the backend can load it later
os.makedirs("models", exist_ok=True)
joblib.dump(
    {"pipeline": pipe, "threshold": best_t, "features": list(X.columns), "version": "pcos_tier1_v1"},
    "models/pcos_tier1_v1.joblib",
)
print("\nSaved models/pcos_tier1_v1.joblib")