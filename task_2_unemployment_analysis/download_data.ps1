$ErrorActionPreference = 'Stop'
$destination = Join-Path $PSScriptRoot 'data\raw\unemployment_2020.csv'
New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
$url = 'https://raw.githubusercontent.com/saket67/Unemployment-analysis-with-python/master/Unemployment_Rate_upto_11_2020.csv'
Invoke-WebRequest -Uri $url -OutFile $destination
Write-Host "Saved dataset to $destination"

