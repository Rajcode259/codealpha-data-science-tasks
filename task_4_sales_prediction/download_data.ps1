$ErrorActionPreference = 'Stop'
$destination = Join-Path $PSScriptRoot 'data\raw\advertising.csv'
New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
$url = 'https://raw.githubusercontent.com/Harshita0109/Sales-Prediction/master/advertising.csv'
Invoke-WebRequest -Uri $url -OutFile $destination
Write-Host "Saved dataset to $destination"

