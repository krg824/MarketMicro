
from pathlib import Path

import joblib
import pandas as pd


# Resolve paths relative to this project, not the terminal's working directory.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "Data"
MODELS_DIR = PROJECT_DIR / "models"

FEATURES = [
    "OFI",
    "Volume_Zscore",
    "Realized_Vol",
    "Amihud",
    "VWAP_Dev",
    "Spread_Pct",
]

MODEL_FILES = {
    "LogReg": "logreg.pkl",
    "RF": "rf.pkl",
    "SVM": "svm.pkl",
    "XGB": "xgb.pkl",
}


def get_missing_research_assets():
    """Return required local data/model files that are unavailable."""
    required_files = [
        DATA_DIR / "featured_dataset.csv",
        *[
            MODELS_DIR / filename
            for filename in MODEL_FILES.values()
        ],
        MODELS_DIR / "scaler.pkl",
    ]

    return [path for path in required_files if not path.is_file()]


def get_missing_asset_labels():
    """Return missing asset paths relative to the project directory."""
    return [
        path.relative_to(PROJECT_DIR).as_posix()
        for path in get_missing_research_assets()
    ]


def load_data():
    dataset_path = DATA_DIR / "featured_dataset.csv"

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Required dataset is missing: {dataset_path}"
        )

    df = pd.read_csv(
        dataset_path,
        index_col=0,
        parse_dates=True,
    )

    required_columns = FEATURES + ["target"]
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Featured dataset is missing columns: {missing_columns}"
        )

    return df.dropna()


def load_models():
    missing = [
        filename
        for filename in MODEL_FILES.values()
        if not (MODELS_DIR / filename).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing trained model files: {missing}"
        )

    return {
        model_name: joblib.load(MODELS_DIR / filename)
        for model_name, filename in MODEL_FILES.items()
    }


def load_scaler():
    scaler_path = MODELS_DIR / "scaler.pkl"

    if not scaler_path.is_file():
        raise FileNotFoundError(
            f"Required scaler is missing: {scaler_path}"
        )

    return joblib.load(scaler_path)


def predict(model, X, scaler=None, scale=False):
    if scale:
        if scaler is None:
            raise ValueError(
                "A fitted scaler is required when scale=True."
            )

        X = scaler.transform(X)

    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]

    return pred, prob
