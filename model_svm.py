
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, classification_report
)

DATA_PATH  = os.path.join("data", "featured_dataset.csv")
OUTPUT_DIR = os.path.join("outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURES = [
    "OFI", "Volume_Zscore", "Realized_Vol",
    "Amihud", "VWAP_Dev", "Spread_Pct"
]
TARGET = "target"


def main():
    print("=" * 45)
    print("SVM")
    print("=" * 45)

    df    = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True).dropna()
    split = int(len(df) * 0.8)
    train = df.iloc[:split]
    test  = df.iloc[split:]

    print("train: " + str(len(train)) + " days")
    print("test:  " + str(len(test))  + " days")

    X_train = train[FEATURES].values
    y_train = train[TARGET].values
    X_test  = test[FEATURES].values
    y_test  = test[TARGET].values

    # svm needs scaling
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = round(accuracy_score(y_test, y_pred) * 100, 2)
    f1  = round(f1_score(y_test, y_pred), 4)
    auc = round(roc_auc_score(y_test, y_prob), 4)

    print("\nResults:")
    print("  Accuracy : " + str(acc) + "%")
    print("  F1-score : " + str(f1))
    print("  ROC-AUC  : " + str(auc))
    print("\n" + classification_report(
        y_test, y_pred, target_names=["DOWN", "UP"]
    ))

if __name__ == "__main__":
    main()
