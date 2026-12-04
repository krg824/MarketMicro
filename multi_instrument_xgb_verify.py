# multi_instrument_xgb_verify.py
# Verifies XGBoost walk-forward results across SPY, QQQ, IWM
# using real XGBoost (placeholder used GradientBoostingClassifier).
#
# Requires: data/SPY_dataset.csv, data/QQQ_dataset.csv, data/IWM_dataset.csv
# (the raw 1-minute files you already fetched and uploaded)
#
# Usage: place in your MarketMicro/ folder, ensure the 3 raw CSVs are
# in data/ with those exact names, then run:
#   python multi_instrument_xgb_verify.py

import os
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score

feature_cols = ["OFI", "Volume_Zscore", "Realized_Vol", "Amihud", "VWAP_Dev", "Spread_Pct"]

def engineer_features(path):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    df = df.sort_index().dropna()

    df["OFI"] = (df["Close"] - df["Open"]) / (df["High"] - df["Low"] + 1e-9)
    m = df["Volume"].rolling(20).mean()
    s = df["Volume"].rolling(20).std()
    df["Volume_Zscore"] = (df["Volume"] - m) / (s + 1e-9)
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    df["Realized_Vol"] = log_ret.rolling(20).std() * np.sqrt(252 * 390) * 100
    ret = df["Close"].pct_change()
    df["Amihud"] = ret.abs() / (df["Volume"] + 1e-9)
    vwap = (df["Close"] * df["Volume"]).cumsum() / df["Volume"].cumsum()
    df["VWAP_Dev"] = (df["Close"] - vwap) / (vwap + 1e-9) * 100
    df["Spread_Pct"] = (df["High"] - df["Low"]) / (df["Close"] + 1e-9) * 100
    df["date"] = df.index.date

    rows = []
    for date, day in df.groupby("date"):
        day = day.sort_index()
        signal = day.between_time("09:30", "09:59")
        target = day.between_time("10:00", "10:14")
        if len(signal) < 5 or len(target) < 5:
            continue
        fwd_return = (target["Close"].iloc[-1] - target["Close"].iloc[0]) / target["Close"].iloc[0]
        row = {"date": date}
        for col in feature_cols:
            row[col] = signal[col].mean()
        row["fwd_return"] = fwd_return
        row["target"] = 1 if fwd_return > 0 else 0
        rows.append(row)

    daily = pd.DataFrame(rows).set_index("date")
    daily.index = pd.to_datetime(daily.index)
    return daily.dropna()

def walk_forward_xgb(d):
    N = len(d)
    initial_train = int(0.5 * N)
    step = 25
    n_folds = (N - initial_train) // step
    accs, f1s = [], []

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
        if len(np.unique(y_train)) < 2:
            continue

        n_pos = (y_train == 1).sum(); n_neg = (y_train == 0).sum()
        spw = n_neg / max(n_pos, 1)

        # using the tuned hyperparameters confirmed in Step 4
        model = XGBClassifier(
            n_estimators=150, max_depth=2, learning_rate=0.1,
            scale_pos_weight=spw, eval_metric="logloss", random_state=42
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        accs.append(accuracy_score(y_test, preds))
        f1s.append(f1_score(y_test, preds, zero_division=0))

    return np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)

tickers = {
    "SPY": "data/SPY_dataset.csv",
    "QQQ": "data/QQQ_dataset.csv",
    "IWM": "data/IWM_dataset.csv",
}

results = []
print(f"{'Ticker':6s} {'MeanAcc':>8s} {'StdAcc':>8s} {'MeanF1':>8s} {'StdF1':>8s}")
for name, path in tickers.items():
    d = engineer_features(path)
    ma, sa, mf, sf = walk_forward_xgb(d)
    results.append((name, ma, sa, mf, sf))
    print(f"{name:6s} {ma:8.3f} {sa:8.3f} {mf:8.3f} {sf:8.3f}")

pd.DataFrame(results, columns=["ticker", "mean_acc", "std_acc", "mean_f1", "std_f1"]).to_csv(
    "outputs/multi_instrument_xgb_real.csv", index=False
)
print("\nSaved outputs/multi_instrument_xgb_real.csv — send this back.")
