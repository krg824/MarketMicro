# walk_forward_validation.py
# Run this locally (where xgboost is installed) to reproduce Step 3
# results with the real XGBoost model instead of the GradientBoosting
# placeholder used in the sandboxed analysis.
#
# Usage: place this in your MarketMicro/ project folder and run:
#   python walk_forward_validation.py
#
# Requires: data/featured_dataset.csv (built using mean aggregation,
# confirmed as the correct method in Step 2)

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

d = pd.read_csv("data/featured_dataset.csv", index_col=0)
d.index = pd.to_datetime(d.index)
d = d.sort_index()

feature_cols = ["OFI", "Volume_Zscore", "Realized_Vol", "Amihud", "VWAP_Dev", "Spread_Pct"]
N = len(d)

# Walk-forward config: expanding window, initial train = 50%, step = 25 days
initial_train = int(0.5 * N)
step = 25
n_folds = (N - initial_train) // step
print(f"N={N}, initial_train={initial_train}, step={step}, n_folds={n_folds}")

needs_scaling = {"LR", "SVM"}
models_list = ["LR", "RF", "XGB", "SVM"]
fold_results = {m: [] for m in models_list}

for fold in range(n_folds):
    train_end = initial_train + fold * step
    test_start = train_end
    test_end = min(train_end + step, N)
    if test_end <= test_start:
        break

    train = d.iloc[:train_end]
    test = d.iloc[test_start:test_end]

    X_train, y_train = train[feature_cols].values, train["target"].values
    X_test, y_test = test[feature_cols].values, test["target"].values

    if len(np.unique(y_train)) < 2 or len(test) == 0:
        continue

    for name in models_list:
        Xtr, Xte = X_train, X_test
        if name in needs_scaling:
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X_train)
            Xte = scaler.transform(X_test)

        if name == "LR":
            model = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced")
            model.fit(Xtr, y_train)
        elif name == "RF":
            model = RandomForestClassifier(n_estimators=100, max_depth=4,
                                            min_samples_leaf=5, class_weight="balanced",
                                            random_state=42)
            model.fit(Xtr, y_train)
        elif name == "XGB":
            n_pos = (y_train == 1).sum(); n_neg = (y_train == 0).sum()
            spw = n_neg / max(n_pos, 1)
            model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                   scale_pos_weight=spw, eval_metric="logloss",
                                   random_state=42)
            model.fit(Xtr, y_train)
        elif name == "SVM":
            model = SVC(C=1.0, gamma="scale", class_weight="balanced", probability=True)
            model.fit(Xtr, y_train)

        preds = model.predict(Xte)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, zero_division=0)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)

        fold_results[name].append({
            "fold": fold + 1, "train_size": len(train), "test_size": len(test),
            "acc": acc, "f1": f1, "prec": prec, "rec": rec
        })

print("\n" + "=" * 60)
print("WALK-FORWARD VALIDATION SUMMARY (10 folds)")
print("=" * 60)
for name in models_list:
    df_res = pd.DataFrame(fold_results[name])
    df_res.to_csv(f"outputs/walkforward_{name}.csv", index=False)
    print(f"\n{name}:")
    print(df_res[["fold", "acc", "f1"]].to_string(index=False))
    print(f"  MEAN Acc = {df_res['acc'].mean():.3f} ± {df_res['acc'].std():.3f}")
    print(f"  MEAN F1  = {df_res['f1'].mean():.3f} ± {df_res['f1'].std():.3f}")

print("\nDone. Per-fold CSVs saved to outputs/walkforward_<MODEL>.csv")
print("Use these for Step 7 (confidence intervals + significance tests).")
