
import numpy as np
import pandas as pd


def run_backtest(
    df,
    predictions,
    probs,
    threshold=0.5,
    transaction_cost_bps=0.0,
):
    """
    Run a chronological, long-only strategy backtest.

    Assumptions:
    - One observation represents one trading day.
    - fwd_return represents the return from the first
      target-window opening price to the final target-window
      closing price.
    - Positions are long or flat. No short selling.
    - Transaction cost is a round-trip cost per traded observation.
    - Annualized Sharpe assumes 252 trading days and a zero
      risk-free rate.
    """

    result = df.copy()

    # -----------------------------------------------------
    # VALIDATION
    # -----------------------------------------------------

    if result.empty:
        raise ValueError("Cannot backtest an empty dataset.")

    if "fwd_return" not in result.columns:
        raise ValueError(
            "Dataset is missing the required fwd_return column."
        )

    predictions = np.asarray(predictions).reshape(-1)
    probs = np.asarray(probs).reshape(-1)

    if len(result) != len(predictions) or len(result) != len(probs):
        raise ValueError(
            "Dataset, predictions and probabilities "
            "must have equal lengths."
        )

    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1.")

    if not np.isfinite(probs).all():
        raise ValueError("Prediction probabilities contain invalid values.")

    if ((probs < 0) | (probs > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if transaction_cost_bps < 0:
        raise ValueError("Transaction costs cannot be negative.")

    if not np.isfinite(
        result["fwd_return"].to_numpy(dtype=float)
    ).all():
        raise ValueError("Forward returns contain invalid values.")

    # -----------------------------------------------------
    # LONG-ONLY TRADING SIGNAL
    # -----------------------------------------------------

    # Buy only when the model predicts UP and its estimated
    # probability of UP reaches the selected threshold.
    # Otherwise remain in cash.

    long_signal = (
        (predictions == 1)
        & (probs >= threshold)
    )

    result["prediction"] = predictions
    result["prob"] = probs

    result["trade"] = np.where(
        long_signal,
        1,
        0,
    )

    # -----------------------------------------------------
    # STRATEGY RETURNS
    # -----------------------------------------------------

    result["gross_strategy_return"] = (
        result["trade"] * result["fwd_return"]
    )

    # Convert basis points into a decimal return.
    cost_rate = transaction_cost_bps / 10000.0

    # Deduct the round-trip cost only when a position is taken.
    result["transaction_cost"] = np.where(
        result["trade"] != 0,
        cost_rate,
        0.0,
    )

    result["strategy_return"] = (
        result["gross_strategy_return"]
        - result["transaction_cost"]
    )

    if (result["strategy_return"] <= -1).any():
        raise ValueError(
            "A strategy return is at or below -100%. "
            "Equity compounding is not valid."
        )

    # -----------------------------------------------------
    # EQUITY CURVE
    # -----------------------------------------------------

    result["equity"] = (
        1 + result["strategy_return"]
    ).cumprod()

    # -----------------------------------------------------
    # PERFORMANCE METRICS
    # -----------------------------------------------------

    total_return = result["equity"].iloc[-1] - 1

    daily_mean = result["strategy_return"].mean()

    daily_std = result["strategy_return"].std(ddof=1)

    # Annualized Sharpe ratio, assuming 252 trading days
    # and a zero risk-free rate.
    if pd.isna(daily_std) or daily_std == 0:
        sharpe = 0.0
    else:
        sharpe = (
            daily_mean / daily_std
        ) * np.sqrt(252)

    running_peak = result["equity"].cummax()

    drawdown_series = (
        result["equity"] / running_peak
    ) - 1

    max_drawdown = drawdown_series.min()

    result["drawdown"] = drawdown_series

    return (
        result,
        float(total_return),
        float(sharpe),
        float(max_drawdown),
    )
