# Task 3 - Car Price Prediction with Machine Learning

This project predicts car prices from vehicle specifications using a random-forest regression pipeline. It handles missing data, one-hot encodes categorical variables, engineers a manufacturer feature from the car name, and evaluates predictions on a held-out test set.

## Run

```powershell
./download_data.ps1
python analysis.py
```

Generated artifacts in `outputs/` include model metrics, test predictions, actual-versus-predicted and horsepower plots, plus ranked feature importance.

## Data source

`data/raw/car_prices.csv` is a local copy of the public `CarPrice_Assignment.csv` dataset from [hackassin/Car-Price-Prediction](https://github.com/hackassin/Car-Price-Prediction). The dataset contains 205 vehicles with mechanical, body, fuel-system, and pricing fields.

## Interpretation

The model is for educational price estimation on this dataset. Feature importance shows predictive contribution in the model, not a causal effect on price.

