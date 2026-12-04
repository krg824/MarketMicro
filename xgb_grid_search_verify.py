# xgb_grid_search_verify.py
# Verifies the winning XGBoost hyperparameters found via the
# GradientBoosting placeholder search, using real XGBoost.
#
# Usage: place in your MarketMicro/ folder and run:
#   python xgb_grid_search_verify.py

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from xgboost import XGBClassifier
from itertools import product

d = pd.read_csv("data/featured_dataset.csv", index_col=0)
d.index = pd.to_datetime(d.index)
d = d.sort_index()

feature_cols = ["OFI", "Volume_Zscore", "Realized_Vol", "Amihud", "VWAP_Dev", "Spread_Pct"]
N = len(d)
initial_train = int(0.5 * N)
step = 25
n_folds = (N - initial_train) // step

def walk_forward_f1(max_depth, learning_rate, n_estimators):
    f1s = []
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

        n_pos = (y_train == 1).sum(); n_neg = (y_train == 0).sum()
        spw = n_neg / max(n_pos, 1)

        model = XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, scale_pos_weight=spw,
            eval_metric="logloss", random_state=42
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        f1s.append(f1_score(y_test, preds, zero_division=0))
    return np.mean(f1s), np.std(f1s)

print("=== XGBOOST GRID SEARCH (REAL) ===")
best = (None, -1)
for max_depth, lr, n_est in product([2, 3, 4], [0.05, 0.1, 0.2], [50, 100, 150]):
    mean_f1, std_f1 = walk_forward_f1(max_depth, lr, n_est)
    print(f"depth={max_depth}  lr={lr}  n_est={n_est}  ->  F1={mean_f1:.3f} +/- {std_f1:.3f}")
    if mean_f1 > best[1]:
        best = ({"max_depth": max_depth, "learning_rate": lr, "n_estimators": n_est}, mean_f1)

print("\nBEST PARAMETERS:", best[0])
print("BEST F1:", round(best[1], 3))
print("\nCompare this against the placeholder result: depth=2, lr=0.2, n_est=100, F1=0.557")
