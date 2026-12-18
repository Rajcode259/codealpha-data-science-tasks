# Task 4 - Sales Prediction using Python

This project builds a multiple linear-regression model to predict sales from TV, radio, and newspaper advertising budgets.

## Run

```powershell
./download_data.ps1
python analysis.py
```

The analysis checks and removes duplicates, makes a reproducible 80/20 split, reports MAE, RMSE, and R-squared, and saves charts plus test-set predictions to `outputs/`.

## Interpretation

Coefficients describe association in this dataset; they should not be treated as causal return-on-investment estimates.

## Data source

`data/raw/advertising.csv` is a local copy of the public Advertising dataset from [Harshita0109/Sales-Prediction](https://github.com/Harshita0109/Sales-Prediction). `download_data.ps1` can retrieve it again.

