
from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# PATHS
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "Data"

INPUT = DATA_DIR / "dataset.csv"
OUTPUT = DATA_DIR / "featured_dataset.csv"

FEATURES = [
    "OFI",
    "Volume_Zscore",
    "Realized_Vol",
    "Amihud",
    "VWAP_Dev",
    "Spread_Pct",
]

TARGET = "target"


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def main():

    print("=" * 55)
    print("MARKETMICRO FEATURE ENGINEERING")
    print("=" * 55)

    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found: {INPUT}"
        )

    print("\nLoading raw dataset...")

    df = pd.read_csv(INPUT, index_col=0)

    df.index = pd.to_datetime(
        df.index,
        utc=True,
    ).tz_convert("America/New_York")

    df = df.sort_index()

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Raw dataset is missing columns: {missing}"
        )

    df = df.dropna(subset=required_columns)

    if df.empty:
        raise ValueError("Raw dataset contains no usable rows.")

    print(f"Loaded {len(df):,} one-minute observations.")

    # Identify individual trading sessions.
    session_keys = pd.Series(
        df.index.date,
        index=df.index,
    )

    grouped = df.groupby(
        session_keys,
        sort=False,
    )

    # -----------------------------------------------------
    # FEATURE 1: ORDER FLOW IMBALANCE PROXY
    # -----------------------------------------------------

    df["OFI"] = (
        (df["Close"] - df["Open"])
        / (df["High"] - df["Low"] + 1e-9)
    )

    # -----------------------------------------------------
    # FEATURE 2: VOLUME Z-SCORE
    # Rolling window resets every trading session.
    # -----------------------------------------------------

    volume_mean = grouped["Volume"].transform(
        lambda series: series.rolling(
            window=20,
            min_periods=20,
        ).mean()
    )

    volume_std = grouped["Volume"].transform(
        lambda series: series.rolling(
            window=20,
            min_periods=20,
        ).std()
    )

    df["Volume_Zscore"] = (
        (df["Volume"] - volume_mean)
        / (volume_std + 1e-9)
    )

    # -----------------------------------------------------
    # FEATURE 3: REALIZED VOLATILITY
    # -----------------------------------------------------

    log_returns = grouped["Close"].transform(
        lambda series: np.log(
            series / series.shift(1)
        )
    )

    rolling_volatility = log_returns.groupby(
        session_keys,
        sort=False,
    ).transform(
        lambda series: series.rolling(
            window=20,
            min_periods=20,
        ).std()
    )

    df["Realized_Vol"] = (
        rolling_volatility
        * np.sqrt(252 * 390)
        * 100
    )

    # -----------------------------------------------------
    # FEATURE 4: AMIHUD ILLIQUIDITY
    # -----------------------------------------------------

    returns = grouped["Close"].transform(
        lambda series: series.pct_change(
            fill_method=None
        )
    )

    df["Amihud"] = (
        returns.abs()
        / (df["Volume"] + 1e-9)
    )

    # -----------------------------------------------------
    # FEATURE 5: SESSION VWAP DEVIATION
    # VWAP resets at the beginning of each trading day.
    # -----------------------------------------------------

    cumulative_price_volume = (
        (df["Close"] * df["Volume"])
        .groupby(session_keys, sort=False)
        .cumsum()
    )

    cumulative_volume = (
        df["Volume"]
        .groupby(session_keys, sort=False)
        .cumsum()
    )

    session_vwap = (
        cumulative_price_volume
        / (cumulative_volume + 1e-9)
    )

    df["VWAP_Dev"] = (
        (df["Close"] - session_vwap)
        / (session_vwap + 1e-9)
        * 100
    )

    # -----------------------------------------------------
    # FEATURE 6: SPREAD PROXY
    # -----------------------------------------------------

    df["Spread_Pct"] = (
        (df["High"] - df["Low"])
        / (df["Close"] + 1e-9)
        * 100
    )

    # -----------------------------------------------------
    # DAILY SIGNAL AND TARGET CONSTRUCTION
    #
    # Signal window: 09:30–09:59
    # Target window: 10:00–10:14
    #
    # Require all 30 signal bars and all 15 target bars.
    # -----------------------------------------------------

    df["date"] = session_keys

    print("\nBuilding daily feature dataset...")

    rows = []

    for date, day in df.groupby("date", sort=True):

        day = day.sort_index()

        signal = day.between_time(
            "09:30",
            "09:59",
        )

        target_window = day.between_time(
            "10:00",
            "10:14",
        )

        # Skip incomplete observation windows.
        if len(signal) != 30 or len(target_window) != 15:
            continue

        entry_price = target_window["Open"].iloc[0]
        exit_price = target_window["Close"].iloc[-1]

        if entry_price <= 0:
            continue

        fwd_return = (
            exit_price - entry_price
        ) / entry_price

        rows.append(
            {
                "date": date,
                "OFI": signal["OFI"].mean(),
                "Volume_Zscore": signal["Volume_Zscore"].mean(),
                "Realized_Vol": signal["Realized_Vol"].mean(),
                "Amihud": signal["Amihud"].mean(),
                "VWAP_Dev": signal["VWAP_Dev"].mean(),
                "Spread_Pct": signal["Spread_Pct"].mean(),
                "fwd_return": fwd_return,
                "target": int(fwd_return > 0),
            }
        )

    if not rows:
        raise ValueError(
            "No complete trading-day observations were generated. "
            "Check timestamps, market hours and missing one-minute bars."
        )

    daily = pd.DataFrame(rows)

    daily = daily.set_index("date")

    daily.index = pd.to_datetime(daily.index)

    daily = daily.dropna()

    # -----------------------------------------------------
    # OUTPUT
    # -----------------------------------------------------

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    daily.to_csv(OUTPUT)

    print("\nFeature engineering completed.")
    print(f"Saved: {OUTPUT}")
    print(f"Daily observations: {len(daily):,}")

    print("\nTarget distribution:")

    counts = daily[TARGET].value_counts()

    print(f"UP days:   {counts.get(1, 0):,}")
    print(f"DOWN days: {counts.get(0, 0):,}")

    print("\nFeature columns:")

    for feature in FEATURES:
        print(f" - {feature}")

    print("\n" + "=" * 55)


if __name__ == "__main__":
    main()
