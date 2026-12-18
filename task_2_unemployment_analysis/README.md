# Task 2 - Unemployment Analysis with Python

This project cleans and analyzes Indian monthly unemployment data, compares the average rate before and during the COVID-19 period, and produces reproducible charts.

## Run

```powershell
./download_data.ps1
python analysis.py
```

Generated artifacts are saved to `outputs/`: national trend, highest-rate regions, a regional monthly heatmap, CSV summaries, and machine-readable findings.

## Notes

The source covers January-October 2020. The COVID comparison is descriptive, not causal: changes cannot be attributed to COVID-19 alone.

## Data source

`data/raw/unemployment_2020.csv` is a local copy of the public `Unemployment_Rate_upto_11_2020.csv` dataset from [saket67/Unemployment-analysis-with-python](https://github.com/saket67/Unemployment-analysis-with-python). `download_data.ps1` can retrieve it again.

