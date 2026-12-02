import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score, confusion_matrix

data = pd.read_csv("data/tier1_clean.csv")
X = data.drop(columns=["PCOS (Y/N)"])
y = data["PCOS (Y/N)"]

# split FIRST, so the test set stays untouched while we build models
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# imputer lives inside the pipeline, so it only learns from training data
models = {
    "Logistic Regression": Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "Random Forest": Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
    ]),
    "XGBoost": Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                scale_pos_weight=2, eval_metric="logloss", random_state=42)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, pipe in models.items():
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    print(f"\n=== {name} ===")
    print(f"CV ROC-AUC (train only): {cv_auc.mean():.3f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, prob):.3f}")
    print(f"Test recall: {recall_score(y_test, pred):.3f}")
    print(f"Test precision: {precision_score(y_test, pred):.3f}")
    print(f"Test F1: {f1_score(y_test, pred):.3f}")
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))