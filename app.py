
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from utils import (
    FEATURES,
    load_data,
    load_models,
    load_scaler,
    predict,
    get_missing_asset_labels,
)

from backtest import run_backtest


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SPY Intraday Predictor",
    page_icon="📊",
    layout="wide",
)

# =========================================================
# PAGE STYLE
# =========================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
        }

        body {
            background-color: #f7f9fb;
        }

        h1, h2, h3 {
            color: #2c3e50;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# CHECK REQUIRED DATA AND MODEL FILES
# =========================================================

missing_assets = get_missing_asset_labels()

if missing_assets:
    st.title("SPY Intraday Direction Dashboard")

    st.warning(
        "Research assets are not included in this public repository. "
        "Market datasets and trained model files must be supplied locally "
        "before the dashboard can run."
    )

    st.markdown("### Required local files")

    st.code("\n".join(missing_assets))

    st.info(
        "This repository publishes research source code and methodology. "
        "It does not distribute licensed market data or trained model files."
    )

    st.stop()


# =========================================================
# LOAD DATA AND MODELS
# =========================================================

try:
    df = load_data()
    models = load_models()
    scaler = load_scaler()

except Exception as error:
    st.error(f"Unable to load research assets: {error}")
    st.stop()


if df.empty:
    st.error("The dataset is empty. Please check featured_dataset.csv.")
    st.stop()

# Keep observations in chronological order before the time-based split.
df = df.sort_index().copy()


# =========================================================
# VALIDATE DATASET
# =========================================================

required_columns = FEATURES + ["target", "fwd_return"]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(
        "The dataset is missing required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()


# =========================================================
# CHRONOLOGICAL TRAIN/TEST SPLIT
# =========================================================

# Assumes the dataset is arranged chronologically.
# First 80%: training period
# Final 20%: testing period

split_index = int(len(df) * 0.80)

if split_index <= 0 or split_index >= len(df):
    st.error(
        "Insufficient dataset rows to create an 80/20 train-test split."
    )
    st.stop()

train = df.iloc[:split_index].copy()
test = df.iloc[split_index:].copy()

X_test = test[FEATURES]
y_test = test["target"]


# =========================================================
# HEADER
# =========================================================

st.title("SPY Intraday Direction Dashboard")

st.caption(
    "Microstructure-driven ML system for short-term market direction prediction"
)


# =========================================================
# SIDEBAR CONTROLS
# =========================================================

st.sidebar.header("Controls")

model_name = st.sidebar.selectbox(
    "Select Model",
    list(models.keys()),
    help="Choose which model to evaluate",
)

threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.50,
    max_value=0.90,
    value=0.60,
    step=0.01,
    help="Only execute trades above this confidence level",
)

transaction_cost_bps = st.sidebar.number_input(
    "Round-trip Transaction Cost (bps)",
    min_value=0.0,
    max_value=100.0,
    value=5.0,
    step=0.5,
    help=(
        "Illustrative total entry and exit cost per trade. "
        "Replace with a documented estimate before reporting results."
    ),
)

# =========================================================
# MODEL PREDICTIONS
# =========================================================

model = models[model_name]

scale = model_name in ["LogReg", "SVM"]

try:
    pred, prob = predict(
        model,
        X_test,
        scaler,
        scale,
    )

except Exception as error:
    st.error(f"Prediction failed: {error}")
    st.stop()


# =========================================================
# TABS
# =========================================================

tabs = st.tabs(
    [
        "Overview",
        "Model Diagnostics",
        "Prediction Explorer",
        "Strategy Backtest",
    ]
)


# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tabs[0]:

    st.subheader("Model Performance")

    st.caption("Quick snapshot of predictive performance")

    acc = accuracy_score(y_test, pred)

    f1 = f1_score(
        y_test,
        pred,
        zero_division=0,
    )

    if y_test.nunique() > 1:
        auc = roc_auc_score(y_test, prob)
        auc_display = f"{auc:.2f}"
    else:
        auc_display = "N/A"

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{acc:.2%}",
    )

    col2.metric(
        "F1 Score",
        f"{f1:.2f}",
    )

    col3.metric(
        "ROC-AUC",
        auc_display,
    )

    st.markdown("### Prediction Confidence Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.histplot(
        prob,
        bins=30,
        kde=True,
        color="#6baed6",
        ax=ax,
    )

    ax.set_xlabel("Probability of UP")
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.2)

    st.pyplot(fig)

    plt.close(fig)


# =========================================================
# TAB 2: MODEL DIAGNOSTICS
# =========================================================

with tabs[1]:

    st.subheader("Model Diagnostics")

    st.caption("Understand how the selected model behaves")

    col1, col2 = st.columns(2)

    # -------------------------
    # CONFUSION MATRIX
    # -------------------------

    with col1:

        st.markdown("#### Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            pred,
            labels=[0, 1],
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["DOWN", "UP"],
            yticklabels=["DOWN", "UP"],
            ax=ax,
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)

        plt.close(fig)

    # -------------------------
    # FEATURE IMPORTANCE
    # -------------------------

    with col2:

        st.markdown("#### Feature Importance")

        if model_name == "XGB" and hasattr(
            model,
            "feature_importances_",
        ):

            importance = model.feature_importances_

            if len(importance) == len(FEATURES):

                sorted_idx = importance.argsort()

                fig, ax = plt.subplots(figsize=(7, 5))

                ax.barh(
                    [FEATURES[i] for i in sorted_idx],
                    importance[sorted_idx],
                    color="#74c476",
                )

                ax.set_title("XGBoost Feature Importance")
                ax.set_xlabel("Importance")

                st.pyplot(fig)

                plt.close(fig)

            else:
                st.warning(
                    "Feature importance count does not match "
                    "the configured feature list."
                )

        else:
            st.info(
                "Feature importance is available for the XGBoost model only."
            )


# =========================================================
# TAB 3: PREDICTION EXPLORER
# =========================================================

with tabs[2]:

    st.subheader("Prediction Explorer")

    st.caption(
        "Inspect model predictions for individual observations"
    )

    selected_timestamp = st.selectbox(
        "Select Timestamp",
        options=list(test.index),
        format_func=lambda value: str(value),
    )

    row = test.loc[[selected_timestamp]].iloc[[0]]

    X_row = row[FEATURES]

    pred_row, prob_row = predict(
        model,
        X_row,
        scaler,
        scale,
    )

    actual_value = int(row["target"].iloc[0])

    predicted_value = int(pred_row[0])

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Prediction",
        "UP" if predicted_value == 1 else "DOWN",
    )

    col2.metric(
        "Confidence",
        f"{float(prob_row[0]):.2%}",
    )

    col3.metric(
        "Actual",
        "UP" if actual_value == 1 else "DOWN",
    )

    st.markdown("### Feature Values")

    display_df = (
        row[FEATURES]
        .T
        .rename(columns={row.index[0]: "Value"})
    )

    st.dataframe(display_df)


# =========================================================
# TAB 4: STRATEGY BACKTEST
# =========================================================

with tabs[3]:

    st.subheader("Strategy Backtest")

    st.caption(
        "Long-only strategy simulation with configurable transaction costs"
    )

    try:
        bt_df, total_return, sharpe, drawdown = run_backtest(
            test,
            pred,
            prob,
            threshold,
            transaction_cost_bps,
        )

        trade_count = int((bt_df["trade"] != 0).sum())

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Net Strategy Return",
            f"{total_return:.2%}",
        )

        col2.metric(
            "Annualized Sharpe",
            f"{sharpe:.2f}",
        )

        col3.metric(
            "Maximum Drawdown",
            f"{drawdown:.2%}",
        )

        col4.metric(
            "Executed Trades",
            f"{trade_count}",
        )

        st.caption(
            f"Round-trip transaction cost assumption: "
            f"{transaction_cost_bps:.1f} bps per trade."
        )

        st.markdown("### Equity Curve")

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
            bt_df.index,
            bt_df["equity"],
            color="#2ca25f",
            linewidth=2,
        )

        ax.set_xlabel("Trading Date")
        ax.set_ylabel("Portfolio Value")
        ax.grid(alpha=0.2)

        fig.autofmt_xdate()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("View Detailed Backtest Data"):
            st.dataframe(
                bt_df.tail(50),
                use_container_width=True,
            )

        st.caption(
            "Backtest assumptions: long-only positions, one observation per "
            "trading day, round-trip cost charged per active trade, and an "
            "annualization factor of 252 trading days. Results are simulated, "
            "not live trading performance."
        )

    except Exception as error:
        st.error(
            f"Backtest could not be completed: {error}"
        )
