# MarketMicro — Intraday Market Microstructure Analysis

MarketMicro is a research-oriented financial machine-learning project that studies whether market microstructure signals derived from intraday OHLCV data can help predict short-horizon market direction.

The project combines intraday data processing, feature engineering, classification models, chronological evaluation, and a Streamlit dashboard for model diagnostics and strategy simulation.

> **Research use only.** MarketMicro is an educational and research project, not investment advice or a live trading system. Historical predictive performance does not guarantee future results.

## Research overview

The research pipeline was developed around **194,424 one-minute SPY OHLCV observations** from Polygon.io. It constructs a daily observation from an opening signal window and a subsequent target window:

- **Signal window:** 9:30–9:59 a.m. America/New_York.
- **Target window:** 10:00–10:14 a.m. America/New_York.
- **Prediction target:** whether the target-window return is positive or non-positive.

The current feature-engineering script requires complete signal and target windows, producing one observation per eligible trading day. The latest local run generated **500 daily observations** (253 UP and 247 DOWN) from the 194,424 one-minute observations. Results can change when the input data or feature-engineering logic changes.

## Engineered features

Six features are calculated from the signal window:

1. **Order Flow Imbalance proxy (OFI):** candle close-to-open movement scaled by the high-low range.
2. **Volume Z-score:** current volume relative to a rolling 20-bar session average and standard deviation.
3. **Realized Volatility:** rolling standard deviation of log returns, annualized using 252 trading days and 390 minutes per session.
4. **Amihud Illiquidity proxy:** absolute percentage return relative to traded volume.
5. **VWAP Deviation:** percentage difference between the close and session VWAP; VWAP resets for each trading session.
6. **Spread proxy:** high-low range as a percentage of close.

These are OHLCV-derived proxies. They are not direct order-book measurements, quoted bid-ask spreads, or exchange-reported order-flow data.

## Models and evaluation

The dashboard loads four trained classifiers:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

The training script uses a chronological 80/20 split. StandardScaler is fitted on the training portion and applied to the test portion for Logistic Regression and SVM; tree-based models use the unscaled features.

The broader research work also reports comparison of six classification models, expanding-window walk-forward validation over 250 out-of-sample trading days, and analysis across SPY, QQQ, and IWM. The research resume reports a mean XGBoost F1-score of **0.547 ± 0.120** for that broader evaluation. This figure is a research result, not a performance claim for every model or for the current dashboard's latest 80/20 split.

## Dashboard

Run the Streamlit application locally to access:

- **Overview:** accuracy, F1-score, ROC-AUC, and prediction-confidence distribution.
- **Model Diagnostics:** confusion matrix and XGBoost feature importance.
- **Prediction Explorer:** model prediction, confidence, actual label, and feature values for a selected test observation.
- **Strategy Backtest:** a long-only, threshold-based simulation with configurable round-trip transaction-cost assumptions, an equity curve, and summary metrics.

The backtest assumes each observation represents one daily trade opportunity and uses the dataset's `fwd_return`. Its Sharpe ratio is annualized using 252 trading days and assumes a zero risk-free rate. Transaction costs are user-configurable assumptions, not measured execution costs. The simulation does not model market impact, slippage beyond the chosen cost assumption, capacity, partial fills, borrow costs, or live execution constraints.

## Research paper

**Reading Between the Bars: Inferring Market Microstructure from Free OHLCV Data**  
Co-authored with **Dr. Aishwarya Mishra**; presented at **AITA 2026** and accepted for publication in **Springer Lecture Notes in Computer Science (LNCS)**.

The paper studies the inference of market microstructure information from OHLCV data. Bibliographic details such as the final LNCS volume, page range, and DOI should be added here once assigned by the publisher.

## Repository structure

```text
MarketMicro/
├── app.py
├── backtest.py
├── data_loader.py
├── feature_engineering.py
├── train_models.py
├── utils.py
├── model_logreg.py
├── model_rf.py
├── model_svm.py
├── model_xgboost.py
├── walk_forward_validation.py
├── multi_instrument_xgb_verify.py
├── xgb_grid_search_verify.py
├── deep_learning_baselines.py
├── Data/                  # local data; intentionally not tracked
├── models/                # local model artifacts; intentionally not tracked
├── Outputs/               # generated outputs; intentionally not tracked
├── requirements.txt
├── .env.example
└── .gitignore
```

File names may vary slightly as the research code evolves. Data, model binaries, and generated output directories are intentionally excluded from the public source repository until redistribution rights are confirmed.

## Local setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-github-username>/MarketMicro.git
cd MarketMicro
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the Polygon API key

Copy `.env.example` to `.env` as a local reference and set the `POLYGON_API_KEY` environment variable in your shell. The current data loader reads the environment variable directly; it does not automatically parse `.env` files.

**Windows PowerShell**

```powershell
$env:POLYGON_API_KEY = "YOUR_POLYGON_API_KEY"
```

**macOS / Linux**

```bash
export POLYGON_API_KEY="YOUR_POLYGON_API_KEY"
```

Never commit `.env`, API keys, or other credentials. Do not paste a real API key into source code or public issue trackers.

### 5. Prepare local data and model assets

The raw data and model binaries are not included in this repository. Obtain and use data only where your Polygon plan, data licence, and applicable terms permit it.

Expected local files include:

```text
Data/dataset.csv
Data/featured_dataset.csv
models/logreg.pkl
models/rf.pkl
models/svm.pkl
models/xgb.pkl
models/scaler.pkl
```

If you have an authorized source dataset at `Data/dataset.csv`, run:

```bash
python feature_engineering.py
python train_models.py
```

### 6. Launch the dashboard

```bash
streamlit run app.py
```

If the required local datasets or trained models are unavailable, the dashboard displays the missing asset paths rather than silently distributing or fabricating those assets.

## Reproducibility notes

- Keep observations sorted by timestamp before splitting or training.
- Re-run feature engineering and model training after changing the raw dataset or feature definitions.
- Record the source, retrieval date, data coverage, and applicable data licence for every dataset used.
- Report the evaluation method alongside every metric. A single chronological holdout and expanding-window walk-forward validation answer different questions and should not be conflated.
- The dashboard's current 80/20 split is intended to mirror `train_models.py`; update both together if the training protocol changes.

## Data and licensing notice

Market data may be subject to provider terms governing storage, redistribution, display, and machine-learning use. This repository therefore excludes raw datasets, derived datasets, trained model files, and generated outputs by default. Confirm that your specific licence permits each intended use before downloading, training, publishing, or deploying with the data. The presence of source code in this repository does not grant rights to third-party market data.

## Disclaimer

MarketMicro is provided for research and educational purposes only. It is not a recommendation to buy or sell any security, does not provide personalized investment advice, and should not be used as the sole basis for financial decisions. Backtest results are hypothetical and sensitive to data quality, modelling choices, execution assumptions, and market conditions.
