<#
.SYNOPSIS
  Serve Gemma-4-E4B-Myanmar-Soul-v2 (Q4_K_M GGUF) over local Wi-Fi via llama-server Web UI
  so you can chat from iPhone / iPad Safari or any device on the same Wi-Fi!
.EXAMPLE
  .\scripts\serve_gemma4_soul_v2_wifi.ps1
  .\scripts\serve_gemma4_soul_v2_wifi.ps1 -Port 8080 -CtxSize 8192
#>
param(
    [int]$Port = 8080,
    [string]$HostAddr = "0.0.0.0",
    [int]$CtxSize = 8192,
    [string]$Model = ""
)

[Console]::InputEncoding  = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null

$root = Split-Path -Parent $PSScriptRoot
$srv  = Join-Path $root "dist\llama_bin\llama-server.exe"
if ([string]::IsNullOrWhiteSpace($Model)) {
    $Model = Join-Path $root "dist\gguf\gemma-4-e4b-myanmar-soul-v2-q4_k_m.gguf"
}

if (-not (Test-Path $srv)) {
    Write-Error "Missing llama-server.exe at: $srv"
    exit 1
}
if (-not (Test-Path $Model)) {
    Write-Error "Missing GGUF model at: $Model"
    exit 1
}

$wifiIp = (Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias "Wi-Fi*" -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "169.254.*" } |
    Select-Object -First 1 -ExpandProperty IPAddress)
if (-not $wifiIp) { $wifiIp = "localhost" }

$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = '{"enable_thinking": false}'

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Gemma-4-E4B-Myanmar-Soul-v2 (Q4_K_M) Wi-Fi Chat Server" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Laptop : http://localhost:$Port" -ForegroundColor Green
Write-Host "  iPhone : http://${wifiIp}:$Port   (open in Safari on same Wi-Fi)" -ForegroundColor Yellow
Write-Host "  API    : http://${wifiIp}:$Port/v1/chat/completions" -ForegroundColor Gray
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$argsList = @(
    "-m", $Model,
    "--alias", "Gemma-4-E4B-Myanmar-Soul-v2",
    "--host", $HostAddr,
    "--port", "$Port",
    "-c", "$CtxSize",
    "--fit", "on",
    "--jinja",
    "--reasoning-budget", "0",
    "--temp", "0.7",
    "--top-p", "0.9",
    "--top-k", "40",
    "--repeat-penalty", "1.05"
)

& $srv @argsList
