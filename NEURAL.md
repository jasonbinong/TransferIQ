# Can a neural network improve the forecast?

Ridge remains the default. The neural network lowered mean absolute error relative to unchanged prices by EUR 391,000 per player-season, but missed by about EUR 115,000 more than Ridge on average. These are historical estimates, not guaranteed savings.

| June | Players with outcomes | Unchanged | Ridge | Forest | XGBoost | PyTorch |
|---|---:|---:|---:|---:|---:|---:|
| 2022 |104|9.484|8.287|8.470|8.723|**8.138**|
| 2023 |94|11.420|12.108|**10.850**|10.942|11.680|
| 2024 |223|8.394|**8.293**|8.632|8.943|8.465|
| 2025 |244|9.258|**8.216**|8.764|8.987|8.600|
| All |665|9.309|**8.803**|8.968|9.208|8.918|

Errors in millions of euros, lower is better. The pooled result weights each player-season equally. The network beat Ridge in the first two windows, but the later two contain 467 of 665 observations. Both Ridge and the network trailed unchanged in 2023.

## Reproduce

Run from the repository with the same DuckDB snapshot as forecast.py and Python 3.12. Install numpy, pandas, duckdb and torch (CPU build 2.16.0 used here). Run `python neural.py path/to/transfermarkt-datasets.duckdb`. The script checks each test row against forecasts.json before writing [the comparison file](neural.csv). Run test_neural.py to audit the exported rows without the database.

For each test June, train only on earlier cohorts with observed next-year values. Recompute scaling on training data. The 14 inputs encode starting value, minutes, age, scoring contributions, league and position. The model predicts log price growth using one hidden layer of 16 ReLU units and a linear output. AdamW minimizes full-batch squared log error over 100 steps with learning rate 0.01 and seed 17. Convert growth back to prices before calculating absolute errors. No test outcomes enter fitting.

The model is a single fixed experiment on already studied years. Seed sensitivity and future performance remain unknown. The snapshot uses player positions that may have changed since each forecast date. Missing outcomes are excluded. See [the evaluation](EVALUATION.md) for further limitations.

