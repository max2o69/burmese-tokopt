<#
.SYNOPSIS
  Serve Gemma-4-12B-Myanmar-Soul-v2 (Q4_K_M + portable v12 Pure-SFT LoRA GGUF) over local Wi-Fi
  with --reasoning off, auto Natural-Yangon system prompt proxy, and local turn logging!
.EXAMPLE
  .\scripts\serve_gemma4_12b_soul_wifi.ps1
  .\scripts\serve_gemma4_12b_soul_wifi.ps1 -LoraScale 0.55
  .\scripts\serve_gemma4_12b_soul_wifi.ps1 -NoLora
#>
param(
    [int]$Port = 8080,
    [int]$BackendPort = 8081,
    [int]$CtxSize = 4096,
    [double]$LoraScale = 0.55,
    [switch]$NoLora
)

[Console]::InputEncoding  = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null

$root   = Split-Path -Parent $PSScriptRoot
Push-Location $root
$srv    = "dist\llama_bin\llama-server.exe"
$gguf   = "dist\gguf\gemma-4-12b-it-Q4_K_M.gguf"
$lora   = "dist\gguf\gemma-4-12b-myanmar-soul-v2-lora-f16.gguf"
$proxy  = "scripts\wifi_soul_proxy.py"
$python = ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

if (-not (Test-Path $srv))  { Write-Error "Missing llama-server.exe at: $srv"; exit 1 }
if (-not (Test-Path $gguf)) { Write-Error "Missing 12B base GGUF at: $gguf"; exit 1 }

$wifiIp = (Get-NetIPAddress -AddressFamily IPv4 -InterfaceAlias "Wi-Fi*" -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "169.254.*" } |
    Select-Object -First 1 -ExpandProperty IPAddress)
if (-not $wifiIp) { $wifiIp = "localhost" }

$useLora = (-not $NoLora) -and (Test-Path $lora)
$alias = if ($useLora) { "Gemma-4-12B-Myanmar-Soul-v2" } else { "Gemma-4-12B-it (Vanilla)" }

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  $alias — Wi-Fi Chat Server (Reasoning OFF)" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Laptop : http://localhost:$Port" -ForegroundColor Green
Write-Host "  iPhone : http://${wifiIp}:$Port   (open in Safari on same Wi-Fi)" -ForegroundColor Yellow
if ($useLora) {
    Write-Host "  LoRA   : $(Split-Path -Leaf $lora) (scale=$LoraScale)" -ForegroundColor Magenta
}
Write-Host "  Log    : dist\wifi_chat_turns.jsonl (local-only)" -ForegroundColor Gray
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""

$argsList = @(
    "-m", $gguf,
    "--alias", $alias,
    "--host", "127.0.0.1",
    "--port", "$BackendPort",
    "-c", "$CtxSize",
    "--fit", "on",
    "--flash-attn", "on",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--jinja",
    "--reasoning", "off",
    "--temp", "0.45",
    "--top-p", "0.85",
    "--top-k", "40",
    "--repeat-penalty", "1.05"
)
if ($useLora) {
    $argsList += @("--lora-scaled", "${lora}:${LoraScale}")
}

$proxyProc = Start-Process -FilePath $python -ArgumentList @($proxy, "$BackendPort", "$Port") -NoNewWindow -PassThru
try {
    & $srv @argsList
} finally {
    if ($proxyProc -and -not $proxyProc.HasExited) {
        Stop-Process -Id $proxyProc.Id -Force -ErrorAction SilentlyContinue
    }
}
