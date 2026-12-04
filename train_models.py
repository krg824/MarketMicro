import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_PATH = "Data/featured_dataset.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    "OFI", "Volume_Zscore", "Realized_Vol",
    "Amihud", "VWAP_Dev", "Spread_Pct"
]
TARGET = "target"

df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True).dropna()
split = int(len(df) * 0.8)

train = df.iloc[:split]
test  = df.iloc[split:]

X_train = train[FEATURES]
y_train = train[TARGET]

# Scaling for LR + SVM
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

# Logistic Regression
logreg = LogisticRegression(max_iter=1000, class_weight="balanced")
logreg.fit(X_train_scaled, y_train)
joblib.dump(logreg, f"{MODEL_DIR}/logreg.pkl")

# Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=4, class_weight="balanced")
rf.fit(X_train, y_train)
joblib.dump(rf, f"{MODEL_DIR}/rf.pkl")

# SVM
svm = SVC(kernel="rbf", probability=True, class_weight="balanced")
svm.fit(X_train_scaled, y_train)
joblib.dump(svm, f"{MODEL_DIR}/svm.pkl")

# XGBoost
neg = (y_train == 0).sum()
pos = (y_train == 1).sum()

xgb = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    scale_pos_weight=neg/(pos+1e-9),
    eval_metric="logloss"
)
xgb.fit(X_train, y_train)
joblib.dump(xgb, f"{MODEL_DIR}/xgb.pkl")

print("✅ Models saved successfully")