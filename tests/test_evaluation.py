"""Same-day reconstruction has a terminal holdout, not forecast accuracy."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal


def notebook():
    return json.loads(
        Path("stock-market-prediction-and-forecasting.ipynb").read_text(
            encoding="utf-8"
        )
    )


def prices():
    rows = 40
    return pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=rows)[::-1],
            "Open": np.arange(rows) + 100.0,
            "High": np.arange(rows) + 103.0,
            "Low": np.arange(rows) + 98.0,
            "Last": np.arange(rows) + 101.0,
            "Close": np.arange(rows) + 101.5,
            "Total Trade Quantity": np.arange(rows) + 1000,
            "Turnover (Lacs)": np.arange(rows) + 200.0,
        }
    )


def test_audited_notebook_keeps_dates_and_never_shuffles_holdout():
    from sklearn.model_selection import train_test_split

    frame = prices()
    namespace = {"df": frame, "pd": pd, "train_test_split": train_test_split}
    exec("".join(notebook()["cells"][10]["source"]), namespace)
    exec("".join(notebook()["cells"][20]["source"]), namespace)

    assert "Date" in namespace["df"].columns
    assert namespace["X_train"].index.max() < namespace["X_test"].index.min()


def test_chronological_split_has_strictly_later_dates_and_untouched_labels():
    from evaluation import split_data

    frame = prices()
    before = frame.copy(deep=True)

    train, test = split_data(frame)

    assert train["Date"].max() < test["Date"].min()
    assert len(test) == 8
    assert set(train.index).isdisjoint(test.index)
    assert_series_equal(test["Close"], frame.loc[test.index, "Close"])
    assert_frame_equal(frame, before)


def test_metrics_are_price_errors_and_r2_not_percentage_accuracy():
    from evaluation import evaluate

    result = evaluate(prices())

    assert result["task"] == "same_day_close_reconstruction"
    assert result["train_end"] < result["test_start"]
    assert set(result["metrics"]) == {
        "linear",
        "tree",
        "forest",
        "same_day_last_baseline",
    }
    for metrics in result["metrics"].values():
        assert set(metrics) == {"mae", "rmse", "r2", "test_rows"}
    assert result["metrics"]["same_day_last_baseline"]["mae"] == 0.5


def test_preprocessing_statistics_exclude_terminal_holdout():
    from evaluation import evaluate, FEATURES

    frame = prices()
    frame.loc[frame["Date"].idxmax(), "Open"] = 1000000
    result = evaluate(frame)

    statistics = result["models"]["linear"].named_steps["impute"].statistics_

    np.testing.assert_allclose(statistics, result["train"][list(FEATURES)].median())


@pytest.mark.parametrize(
    "column,value,message",
    [
        ("Date", "invalid", "Date"),
        ("Close", np.nan, "Close"),
        ("High", np.inf, "finite"),
    ],
)
def test_invalid_source_values_fail_before_fitting(column, value, message):
    from evaluation import evaluate

    frame = prices().astype({column: object})
    frame.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        evaluate(frame)


def test_duplicate_trading_dates_are_rejected():
    from evaluation import split_data

    frame = prices()
    frame.loc[0, "Date"] = frame.loc[1, "Date"]

    with pytest.raises(ValueError, match="unique"):
        split_data(frame)


def test_multiple_timestamps_for_same_trading_day_are_rejected():
    from evaluation import split_data

    frame = prices()
    frame.loc[0, "Date"] = pd.Timestamp("2020-02-09 09:00")
    frame.loc[1, "Date"] = pd.Timestamp("2020-02-09 15:00")

    with pytest.raises(ValueError, match="unique"):
        split_data(frame)


def test_notebook_model_path_calls_the_same_evaluator():
    from evaluation import evaluate, split_data

    namespace = {
        "df": prices(),
        "evaluate": evaluate,
        "split_data": split_data,
        "pd": pd,
    }

    exec("".join(notebook()["cells"][20]["source"]), namespace)

    assert namespace["evaluation"]["task"] == "same_day_close_reconstruction"


def test_notebook_does_not_publish_stale_accuracy_or_fetch_mutable_data():
    contents = notebook()
    sources = "\n".join("".join(cell["source"]) for cell in contents["cells"])

    assert "Accuracy:" not in sources
    assert "raw.githubusercontent.com" not in sources
    assert all(
        not cell.get("outputs") and cell.get("execution_count") is None
        for cell in contents["cells"]
        if cell["cell_type"] == "code"
    )


def test_all_reviewed_notebook_cells_run_on_synthetic_csv(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go

    csv = tmp_path / "synthetic_stock.csv"
    prices().to_csv(csv, index=False)
    monkeypatch.setenv("STOCK_CSV", str(csv))
    monkeypatch.setattr(plt, "show", lambda: None)
    monkeypatch.setattr(go.Figure, "show", lambda self: None)
    namespace = {"__name__": "notebook_synthetic_test"}

    for number, cell in enumerate(notebook()["cells"], 1):
        if cell["cell_type"] == "code":
            exec(
                compile("".join(cell["source"]), f"notebook-cell-{number}", "exec"),
                namespace,
            )
            plt.close("all")

    assert namespace["evaluation"]["metrics"]["linear"]["test_rows"] == 8
    assert namespace["evaluation"]["train_end"] < namespace["evaluation"]["test_start"]


def test_cli_reports_reconstruction_not_forecasting_accuracy(tmp_path):
    csv = tmp_path / "synthetic_stock.csv"
    prices().to_csv(csv, index=False)

    completed = subprocess.run(
        [sys.executable, "evaluation.py", "--data", str(csv)],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout)
    assert report["task"] == "same_day_close_reconstruction"
    assert report["train_end"] < report["test_start"]
    assert "accuracy" not in completed.stdout.lower()


def test_cli_help_needs_no_dataset_and_missing_input_has_no_traceback(tmp_path):
    help_result = subprocess.run(
        [sys.executable, "evaluation.py", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    missing_result = subprocess.run(
        [sys.executable, "evaluation.py", "--data", str(tmp_path / "absent.csv")],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert help_result.returncode == 0
    assert "--data" in help_result.stdout
    assert missing_result.returncode == 2
    assert "Traceback" not in missing_result.stderr
