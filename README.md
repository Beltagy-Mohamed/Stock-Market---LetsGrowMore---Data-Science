# Stock market — same-day close reconstruction

An educational comparison of linear, tree and random-forest regression. **This is contemporaneous reconstruction, not forecasting.** Inputs include the same day's High, Low, Last, full-day quantity and turnover, so predictions are only meaningful after those values are available. There is no future horizon, pre-close cutoff, trading strategy or claim of investment usefulness. The historical notebook filename is retained for compatibility, not as a forecast-performance claim.

## Data contract and provenance

Provide a permitted local CSV with columns:

`Date, Open, High, Low, Last, Close, Total Trade Quantity, Turnover (Lacs)`

Dates must be parseable unique trading dates for one instrument. Timestamps are normalized to their calendar day, so multiple rows within one trading day are rejected too. At least 10 rows are required. Observed `Close` labels must be finite numeric values (never imputed/clipped). Features may have blanks; nonnumeric/infinite values fail. Extra columns are ignored. Values/errors use the source price units; the code does not establish currency, adjustments, corporate-action handling or exchange-calendar completeness.

The original notebook read `mwitiderrick/stockprice`'s `NSE-TATAGLOBAL.csv` from a mutable `master` URL. That identifies the historical reference only: no source snapshot, checksum, data license or permission has been independently verified. The corrected path does **not** download it. Obtain permitted input, review its contents/schema, and retain source/version, permission and SHA-256 with any reported run. Do not infer redistribution rights from a public URL.

## Evaluation

- Sort trading dates ascending and reserve the terminal 20% (at least two rows) as holdout; no shuffled split or model tuning on that holdout.
- Median feature imputation (zero fallback for an all-empty training column) and linear-model scaling fit only training rows. Trees also use train-only imputation. Forest: 100 trees, seed 42, one worker.
- Compare fixed models with a clearly named **same-day Last** baseline on identical observed holdout labels. This is not a forecast/persistence benchmark. No winner is selected for a forecasting claim.
- Report MAE, RMSE (price units), R² (fraction, possibly negative), holdout count and date boundaries. **R² is not percentage-correct accuracy**, directional accuracy, trading returns or proof of future predictive skill.
- A legitimate future-forecast extension would require a new horizon/availability contract, lagged data, training-window-only selection and a future-price baseline. That is out of scope here; future input data was not invented.

## Run (Python 3.11)

From this root in an isolated virtual environment:

```powershell
python -m pip install -r requirements.txt -r requirements-dev.txt
python evaluation.py --help
python evaluation.py --data path/to/NSE-TATAGLOBAL.csv
python -m pytest -q
python -m ruff check evaluation.py tests
```

For interactive EDA install `requirements-notebook.txt`, launch Jupyter from the repository root, set `STOCK_CSV` (default `data/NSE-TATAGLOBAL.csv`) and open `stock-market-prediction-and-forecasting.ipynb`. It calls the canonical `evaluation.py` pipeline. Dates are retained in EDA and the split, not discarded before evaluation.

## Results status and limits

**The corrected notebook has not been rerun on original data.** Invalidated saved outputs and regression-as-accuracy labels were removed. No replacement real-data result, current price, forecast skill or financial advice is claimed. CI uses deterministic synthetic prices to test strict chronology, train-only transforms, untouched labels, metric names and the notebook execution path. No pickle is loaded or produced.

No repository license file was supplied; verify code and data permissions separately before reuse.
