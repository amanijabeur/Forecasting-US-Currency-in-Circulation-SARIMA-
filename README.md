# Forecasting US Currency in Circulation (SARIMA)

## At a glance

| | |
|---|---|
| **Data** | FRED [CURRNS](https://fred.stlouisfed.org/series/CURRNS), monthly, Jan 1995 to Oct 2026 (382 months) |
| **Model** | SARIMA(1,1,0)(0,1,1)₁₂ on log currency, chosen from 9 candidates by BIC and diagnostic checks |
| **Accuracy** | 0.51% average error on a held-out year; 12 of 12 values inside the 95% interval |
| **Validation** | Rolling backtest from 41 origins, model re-selected from past data only; 94.1% interval coverage |
| **Benchmarks** | Holt's linear trend, random walk with drift, naive forecast |
| **Tools** | Python, NumPy, SciPy, pandas, Matplotlib (no forecasting library) |

Holt was more accurate on the single holdout year. Over 41 origins, SARIMA is better at short horizons, close to Holt at 12 months, and the only one of the two to capture the December peak.

## Files

| File | Content |
|---|---|
| `currency_analysis.py` | Full analysis in one script |
| `CURRNS.csv` | Dataset |
| `Ameni_Jabeur_Report.pdf` | Full report: method, results, limitations |

## How to run

```bash
pip install numpy pandas scipy matplotlib
python currency_analysis.py
```

Keep `CURRNS.csv` next to the script. A run takes about 7 minutes. Figures, tables and key results are saved in `output/`.

## Author

**Ameni Jabeur**
