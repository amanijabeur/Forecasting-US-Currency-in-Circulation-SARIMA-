# Forecasting US Currency in Circulation (SARIMA)

## At a glance

| | |
|---|---|
| **Model** | SARIMA(1,1,0)(0,1,1)₁₂ on log currency, estimated by exact maximum likelihood |
| **Accuracy** | 0.51% average error on a year the model never saw |
| **Validation** | Leakage-free rolling backtest from 41 origins, 94.1% interval coverage |
| **Benchmarks** | Holt's linear trend, random walk with drift, naive forecast |
| **Tools** | Python, NumPy, SciPy, pandas, Matplotlib (no forecasting library) |

## The questions

1. Which model fits the data, and does it pass the diagnostic checks?
2. How accurate is it on months it has never seen?
3. Does it beat simpler forecasting methods?

## Data

- **Source:** FRED series [CURRNS](https://fred.stlouisfed.org/series/CURRNS), Currency in Circulation (billions of US$, monthly, not seasonally adjusted)
- **Period:** January 1995 to October 2026 (382 months)
- **Split:** 370 months to fit the model, with the last 12 months (Nov 2025 to Oct 2026) held out for testing

## Method

1. **Transformation:** natural log to stabilise the variance (the Box-Cox profile gives λ ≈ 0.45; the square root is compared in the report).
2. **Stationarity:** first and seasonal differencing, confirmed by ADF (−6.008) and KPSS (0.051) tests.
3. **Identification:** ACF and PACF point to one AR term and one seasonal MA term.
4. **Estimation:** exact maximum likelihood through a Kalman filter, cross-checked with least squares.
5. **Model selection:** 9 candidate models compared. The selected model is the only one with every term significant, white-noise residuals (Ljung-Box at lags 12 to 48) and the lowest BIC.
6. **Evaluation:**
   - 12-month holdout;
   - rolling backtest from 41 origins, with the model re-selected at each origin from past data only (no look-ahead);
   - comparison with Holt's linear trend, a random walk with drift and a naive forecast.
7. **Stability check:** the model re-fitted on pre-COVID data only (to December 2019).

**Selected model:** SARIMA(1,1,0)(0,1,1)₁₂ on log currency

```
(1 − 0.626B)(1 − B)(1 − B¹²) ln Yₜ = (1 − 0.690B¹²) eₜ
```

## Results

| | Result |
|---|---|
| Holdout year (12 unseen months) | 0.51% average error (RMSE 14.25, US$ bn); 12 of 12 actual values inside the 95% interval |
| One-step-ahead updating | 0.09% average error when re-forecasting each month |
| 41-origin backtest, 1 month ahead | RMSE 5.61 for SARIMA vs 5.94 for Holt |
| 41-origin backtest, 12 months ahead | RMSE 70.11 for SARIMA vs 68.15 for Holt |
| 95% interval coverage (backtest) | 94.1% |
| Pre-COVID stability | φ = 0.540, Θ = 0.720: both still significant, residuals still white noise |

Holt's method was more accurate on the single holdout year. Across 41 origins the two are close at 12 months, and SARIMA is better at short horizons. SARIMA is also the only one of the two that gives a monthly seasonal profile (the December peak) and well-calibrated intervals.

## Repository

| File | Content |
|---|---|
| `currency_analysis.py` | The full analysis in one script: tests, identification, estimation, diagnostics, model selection, holdout, backtest and forecasts |
| `CURRNS.csv` | The dataset |
| `Ameni_Jabeur_Report.pdf` | Full report with methodology, results and appendices |
| `How_to_Run_the_Code.pdf` | Step-by-step instructions to run the script |

## How to run

Requires Python 3.9+ with NumPy, pandas, SciPy and Matplotlib.

```bash
pip install numpy pandas scipy matplotlib
python currency_analysis.py
```

Keep `CURRNS.csv` in the same folder as the script. A full run takes about 7 minutes, mostly for the backtest, which fits all 9 candidate models at each of the 41 origins. The script prints its progress as it goes.

Outputs are written to `output/`:

- `figures/`: 12 charts (series, seasonal profile, correlograms, residual diagnostics, holdout, backtest, forecast)
- `tables/`: result tables
- `results.json` and `results_macros.tex`: key numbers (the second is used by the LaTeX report)

To write the outputs to another folder, set the `CURRENCY_OUTPUT_DIR` environment variable.

## Limitations

- Residuals are not normal, because of crisis months (Y2K 1999, Lehman 2008, COVID-19 2020).
- The model is univariate, with no economic drivers such as interest rates or inflation.
- It cannot anticipate a sudden flight to cash.

## Author

**Ameni Jabeur**, Business Analytics, Tunis Business School
Time Series Analysis and Forecasting term project, 2026
