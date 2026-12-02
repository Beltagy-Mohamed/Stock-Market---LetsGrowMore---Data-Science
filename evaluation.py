"""Same-day Close reconstruction on a chronological holdout; not forecasting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

FEATURES = ("Open", "High", "Low", "Last", "Total Trade Quantity", "Turnover (Lacs)")


def validated_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate one-instrument daily rows, preserving unknown features and labels."""
    required = ["Date", *FEATURES, "Close"]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing stock columns: {', '.join(missing)}")
    result = frame[required].copy()
    try:
        result["Date"] = pd.to_datetime(result["Date"], errors="raise").dt.normalize()
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError(
            "Date must contain consistent parseable trading dates"
        ) from error
    if result["Date"].isna().any() or result["Date"].duplicated().any():
        raise ValueError("Date must contain observed unique trading dates")
    try:
        result[[*FEATURES, "Close"]] = result[[*FEATURES, "Close"]].apply(
            pd.to_numeric, errors="raise"
        )
    except (ValueError, TypeError) as error:
        raise ValueError("Stock prices/quantities and Close must be numeric") from error
    if result["Close"].isna().any():
        raise ValueError("Close labels must be observed, never imputed")
    if np.isinf(result[[*FEATURES, "Close"]].to_numpy(dtype=float)).any():
        raise ValueError("Stock values must be finite or missing features")
    return result.sort_values("Date", kind="stable")


def split_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort ascending and hold out the terminal 20%, with strictly later dates."""
    ordered = validated_data(frame)
    if len(ordered) < 10:
        raise ValueError("Need at least 10 dated rows for a terminal holdout")
    boundary = len(ordered) - max(2, int(np.ceil(len(ordered) * 0.2)))
    return ordered.iloc[:boundary].copy(), ordered.iloc[boundary:].copy()


def regression_metrics(
    observed: pd.Series, predicted: np.ndarray
) -> dict[str, float | int]:
    """Compute price-unit errors and dimensionless R², not classification accuracy."""
    return {
        "mae": float(mean_absolute_error(observed, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(observed, predicted))),
        "r2": float(r2_score(observed, predicted)),
        "test_rows": len(observed),
    }


def evaluate(frame: pd.DataFrame) -> dict[str, object]:
    """Compare fixed reconstruction models and same-day Last on untouched Close."""
    train, test = split_data(frame)
    estimators = {
        "linear": LinearRegression(),
        "tree": DecisionTreeRegressor(random_state=42),
        "forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1),
    }
    models, metrics = {}, {}
    for name, estimator in estimators.items():
        steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if name == "linear":
            steps.append(("scale", StandardScaler()))
        model = Pipeline([*steps, ("model", estimator)])
        model.fit(train[list(FEATURES)], train["Close"])
        models[name] = model
        metrics[name] = regression_metrics(
            test["Close"], model.predict(test[list(FEATURES)])
        )
    # Missing Last uses only its training median, as do the fitted model features.
    baseline = test["Last"].fillna(
        train["Last"].median() if train["Last"].notna().any() else 0.0
    )
    metrics["same_day_last_baseline"] = regression_metrics(
        test["Close"], baseline.to_numpy()
    )
    return {
        "task": "same_day_close_reconstruction",
        "train": train,
        "test": test,
        "train_end": train["Date"].max().isoformat(),
        "test_start": test["Date"].min().isoformat(),
        "models": models,
        "metrics": metrics,
    }


def main() -> None:
    """Read a permitted local CSV and print correctly named reconstruction metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, type=Path, help="Local daily stock CSV; see README"
    )
    args = parser.parse_args()
    try:
        result = evaluate(pd.read_csv(args.data))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    summary = {
        key: result[key] for key in ("task", "train_end", "test_start", "metrics")
    }
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
