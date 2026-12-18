$ErrorActionPreference = 'Stop'
$destination = Join-Path $PSScriptRoot 'data\raw\car_prices.csv'
New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
$url = 'https://raw.githubusercontent.com/hackassin/Car-Price-Prediction/main/CarPrice_Assignment.csv'
Invoke-WebRequest -Uri $url -OutFile $destination
Write-Host "Saved dataset to $destination"

