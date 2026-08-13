$ErrorActionPreference = "Stop"

$atlasRoot = Join-Path $env:LOCALAPPDATA "Atlas\MMF-Automation"
$appRoot = Join-Path $atlasRoot "app"
$python = Join-Path $atlasRoot "venv\Scripts\python.exe"
$tokenFile = Join-Path $atlasRoot "config\executor-token"
$stateDatabase = Join-Path $atlasRoot "state\executions.sqlite3"
$runner = Join-Path $appRoot "mmf_worker\run_windows_service.py"
$chrome = "C:\Program Files\Google\Chrome\Application\chrome.exe"
$chromeProfile = Join-Path $env:LOCALAPPDATA "Atlas\MMF-Automation-Chrome"
$boxRoot = Join-Path $env:USERPROFILE "Box"
$boxDatabase = Join-Path $env:LOCALAPPDATA "Box\Box\data\sync.db"
$incomingRoot = "Z:\Atlas Real Time Link Shuttle\Incoming"

foreach ($required in @($python, $tokenFile, $runner, $chrome, $boxRoot, $boxDatabase, $incomingRoot)) {
    if (-not (Test-Path $required)) {
        throw "Required MMF automation path is unavailable: $required"
    }
}

try {
    Invoke-RestMethod -Uri "http://127.0.0.1:9223/json/version" -TimeoutSec 2 | Out-Null
} catch {
    New-Item -ItemType Directory -Force -Path $chromeProfile | Out-Null
    $chromeArguments = @(
        "--remote-debugging-port=9223"
        "--remote-debugging-address=127.0.0.1"
        "--remote-allow-origins=*"
        "--user-data-dir=$chromeProfile"
        "--no-first-run"
        "--no-default-browser-check"
        "https://www.myminifactory.com/settings/groups"
    )
    Start-Process -FilePath $chrome -ArgumentList $chromeArguments | Out-Null
    Start-Sleep -Seconds 3
    Invoke-RestMethod -Uri "http://127.0.0.1:9223/json/version" -TimeoutSec 3 | Out-Null
}

& $python $runner `
    --host 127.0.0.1 `
    --port 18096 `
    --parent-group-id 40725 `
    --token-file $tokenFile `
    --state-db $stateDatabase `
    --cdp-url http://127.0.0.1:9223 `
    --box-root $boxRoot `
    --incoming-root $incomingRoot `
    --box-sync-db $boxDatabase

exit $LASTEXITCODE
