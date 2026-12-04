# data_loader.py
# fetches 5 years of 1-minute data for SPY, QQQ, and IWM from polygon.io
# saves them as:
#   Data/SPY_dataset.csv
#   Data/QQQ_dataset.csv
#   Data/IWM_dataset.csv
#
# run:
# python data_loader.py

import os
import time
import requests
import pandas as pd
from datetime import datetime, timedelta

# --- config ---
API_KEY = os.getenv("POLYGON_API_KEY", "").strip()
TICKERS = ["SPY", "QQQ", "IWM"]

END_DATE = datetime.today()
START_DATE = END_DATE - timedelta(days=5 * 365)  # 5 years


def fetch_data(ticker):
    if not API_KEY:
        raise RuntimeError(
            "Missing POLYGON_API_KEY environment variable."
        )

    all_bars = []

    url = (
        "https://api.polygon.io/v2/aggs/ticker/" + ticker +
        "/range/1/minute/" +
        START_DATE.strftime("%Y-%m-%d") + "/" +
        END_DATE.strftime("%Y-%m-%d") +
        "?adjusted=true&sort=asc&limit=50000"
    )

    page = 1

    while url:

        print("fetching page " + str(page) +
              " | bars so far: " + str(len(all_bars)))

        try:
            r = requests.get(url, params={"apiKey": API_KEY}, timeout=30)

        except Exception as e:
            print("request failed: " + str(e) + " — retrying in 20s")
            time.sleep(20)
            r = requests.get(url, params={"apiKey": API_KEY}, timeout=30)

        if r.status_code == 429:
            print("rate limited — waiting 20s")
            time.sleep(20)
            r = requests.get(url, params={"apiKey": API_KEY}, timeout=30)

        data = r.json()

        if data.get("status") == "ERROR":
            print("API error: " + str(data.get("error")))
            break

        bars = data.get("results", [])

        if not bars:
            print("no more results")
            break

        all_bars.extend(bars)

        next_url = data.get("next_url")
        url = next_url

        if next_url:
            time.sleep(13)  # Polygon free-tier rate limit

        page += 1

    return all_bars


def build_dataframe(bars):

    df = pd.DataFrame(bars)

    df = df.rename(columns={
        "t": "timestamp",
        "o": "Open",
        "h": "High",
        "l": "Low",
        "c": "Close",
        "v": "Volume"
    })

    df["timestamp"] = (
        pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        .dt.tz_convert("America/New_York")
    )

    df = df[["timestamp", "Open", "High", "Low", "Close", "Volume"]]

    df = df.set_index("timestamp").sort_index()

    # Keep regular trading hours only
    df = df.between_time("09:30", "16:00")

    # Remove bad rows
    df = df.dropna()
    df = df[df["Close"] > 0]

    return df


def main():

    os.makedirs("Data", exist_ok=True)

    for ticker in TICKERS:

        save_path = os.path.join("Data", f"{ticker}_dataset.csv")

        if os.path.exists(save_path):
            print(f"{ticker}_dataset.csv already exists — skipping")
            continue

        print("")
        print("=" * 60)
        print(f"Fetching 5 years of {ticker} 1-minute data")
        print("This will take approximately 20–30 minutes due to Polygon rate limits.")
        print("=" * 60)

        bars = fetch_data(ticker)

        if not bars:
            print(f"No data returned for {ticker}")
            continue

        df = build_dataframe(bars)

        df.to_csv(save_path)

        print("")
        print("Done!")
        print("Ticker    :", ticker)
        print("Rows      :", len(df))
        print("Date range:", df.index.min().date(),
              "to", df.index.max().date())
        print("Saved to  :", save_path)

    print("")
    print("=" * 60)
    print("All downloads complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()