# deep_learning_baselines.py
# Trains LSTM and GRU models under the same walk-forward protocol
# used for the classical ML models, for direct comparison.
#
# Framing note: LSTM/GRU require sequential input. Since MarketMicro's
# daily dataset is one feature vector per trading day (not a long
# continuous sequence), each input sample is constructed as a sequence
# of the past LOOKBACK=5 trading days' feature vectors, used to predict
# the 6th day's direction. This is the standard way to apply sequence
# models to daily-frequency tabular financial data.
#
# Requires: pip install tensorflow
# Usage: place in your MarketMicro/ folder and run:
#   python deep_learning_baselines.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

tf.random.set_seed(42)
np.random.seed(42)

LOOKBACK = 5  # past 5 trading days used to predict the 6th

d = pd.read_csv("data/featured_dataset.csv", index_col=0)
d.index = pd.to_datetime(d.index)
d = d.sort_index()

feature_cols = ["OFI", "Volume_Zscore", "Realized_Vol", "Amihud", "VWAP_Dev", "Spread_Pct"]
N = len(d)

def make_sequences(df_slice):
    """Convert a daily dataframe slice into (X_seq, y) where X_seq has
    shape (samples, LOOKBACK, n_features)."""
    X_seq, y_seq = [], []
    values = df_slice[feature_cols].values
    targets = df_slice["target"].values
    for i in range(LOOKBACK, len(df_slice)):
        X_seq.append(values[i - LOOKBACK:i])
        y_seq.append(targets[i])
    return np.array(X_seq), np.array(y_seq)

def build_model(kind, n_features):
    model = Sequential()
    if kind == "LSTM":
        model.add(LSTM(32, input_shape=(LOOKBACK, n_features)))
    elif kind == "GRU":
        model.add(GRU(32, input_shape=(LOOKBACK, n_features)))
    model.add(Dropout(0.2))
    model.add(Dense(16, activation="relu"))
    model.add(Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

# ---- Walk-forward config: identical to classical ML models ----
initial_train = int(0.5 * N)
step = 25
n_folds = (N - initial_train) // step

results = {"LSTM": [], "GRU": []}

for kind in ["LSTM", "GRU"]:
    print(f"\n=== {kind} WALK-FORWARD ===")
    for fold in range(n_folds):
        train_end = initial_train + fold * step
        test_start = train_end
        test_end = min(train_end + step, N)
        if test_end <= test_start:
            break

        # include LOOKBACK extra days before test_start so the first
        # test sample has full history
        train_df = d.iloc[:train_end]
        test_df = d.iloc[max(0, test_start - LOOKBACK):test_end]

        # Scale features (fit on train only)
        scaler = StandardScaler()
        train_scaled = train_df.copy()
        train_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols])
        test_scaled = test_df.copy()
        test_scaled[feature_cols] = scaler.transform(test_df[feature_cols])

        X_train, y_train = make_sequences(train_scaled)
        X_test, y_test = make_sequences(test_scaled)

        if len(X_train) == 0 or len(X_test) == 0 or len(np.unique(y_train)) < 2:
            continue

        model = build_model(kind, n_features=len(feature_cols))
        es = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
        model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0, callbacks=[es])

        preds_prob = model.predict(X_test, verbose=0).flatten()
        preds = (preds_prob > 0.5).astype(int)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, zero_division=0)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)

        results[kind].append({
            "fold": fold + 1, "train_size": len(X_train), "test_size": len(X_test),
            "acc": acc, "f1": f1, "prec": prec, "rec": rec
        })
        print(f"  fold {fold+1}: acc={acc:.3f}  f1={f1:.3f}")

print("\n" + "=" * 60)
print("DEEP LEARNING WALK-FORWARD SUMMARY")
print("=" * 60)
for kind in ["LSTM", "GRU"]:
    df_res = pd.DataFrame(results[kind])
    df_res.to_csv(f"outputs/walkforward_{kind}.csv", index=False)
    print(f"\n{kind}:")
    print(f"  MEAN Acc = {df_res['acc'].mean():.3f} +/- {df_res['acc'].std():.3f}")
    print(f"  MEAN F1  = {df_res['f1'].mean():.3f} +/- {df_res['f1'].std():.3f}")

print("\nDone. Saved outputs/walkforward_LSTM.csv and outputs/walkforward_GRU.csv")
print("Send both files back for inclusion in the paper.")
