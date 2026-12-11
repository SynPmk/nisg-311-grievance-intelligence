$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
Set-Location ..

py src/acquire.py --limit 8000
py src/train.py
py -m pytest -q

$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:STREAMLIT_SERVER_HEADLESS = "true"
$process = Start-Process py -ArgumentList "-m streamlit run src/app.py --server.port 8501 --server.address 127.0.0.1" -PassThru
Start-Sleep -Seconds 5
try {
    $response = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8501" -TimeoutSec 15
    if ($response.StatusCode -ne 200) { throw "Streamlit returned HTTP $($response.StatusCode)" }
    Write-Host "Streamlit smoke check passed: HTTP 200"
}
finally {
    if (-not $process.HasExited) { $process.Kill() }
}
