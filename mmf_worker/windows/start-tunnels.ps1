$ErrorActionPreference = "Stop"

$atlasRoot = Join-Path $env:LOCALAPPDATA "Atlas\MMF-Automation"
$ssh = "$env:WINDIR\System32\OpenSSH\ssh.exe"
$devboxKey = Join-Path $atlasRoot "keys\devbox-tunnel"
$dropletKey = Join-Path $atlasRoot "keys\droplet-tunnel"

foreach ($required in @($ssh, $devboxKey, $dropletKey)) {
    if (-not (Test-Path $required)) {
        throw "Required MMF tunnel path is unavailable: $required"
    }
}

$common = @(
    "-N"
    "-o", "BatchMode=yes"
    "-o", "ExitOnForwardFailure=yes"
    "-o", "ServerAliveInterval=30"
    "-o", "ServerAliveCountMax=3"
    "-o", "StrictHostKeyChecking=yes"
)

$devboxArguments = $common + @(
    "-i", $devboxKey
    "-R", "127.0.0.1:18096:127.0.0.1:18096"
    "-L", "127.0.0.1:18097:127.0.0.1:18097"
    "wtatum84-ip"
)
$devbox = Start-Process -FilePath $ssh -ArgumentList $devboxArguments -PassThru -WindowStyle Hidden

$forwardReady = $false
for ($attempt = 0; $attempt -lt 20; $attempt++) {
    if ($devbox.HasExited) {
        throw "The Devbox MMF tunnel exited before becoming ready."
    }
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:18097/health" -TimeoutSec 1 | Out-Null
        $forwardReady = $true
        break
    } catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $forwardReady) {
    $devbox.Kill()
    throw "The Devbox MMF coordinator forward did not become ready."
}

$dropletArguments = $common + @(
    "-i", $dropletKey
    "-R", "127.0.0.1:18097:127.0.0.1:18097"
    "atlas-discord-droplet"
)
$droplet = Start-Process -FilePath $ssh -ArgumentList $dropletArguments -PassThru -WindowStyle Hidden

try {
    while (-not $devbox.HasExited -and -not $droplet.HasExited) {
        Start-Sleep -Seconds 5
        $devbox.Refresh()
        $droplet.Refresh()
    }
    throw "An MMF SSH tunnel exited."
} finally {
    foreach ($process in @($devbox, $droplet)) {
        if ($process -and -not $process.HasExited) {
            $process.Kill()
        }
    }
}
