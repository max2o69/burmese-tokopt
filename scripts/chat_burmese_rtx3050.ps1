<#
.SYNOPSIS
  Launch interactive local Burmese + English chat with Qwen3-4B-Myanmar (Q4_K_M) on RTX 3050 4GB!
.EXAMPLE
  .\scripts\chat_burmese_rtx3050.ps1
  .\scripts\chat_burmese_rtx3050.ps1 -Think
#>
param(
    [switch]$Think
)

[Console]::InputEncoding  = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null

$root = Split-Path -Parent $PSScriptRoot
$cli  = Join-Path $root "dist\llama_bin\llama-cli.exe"
$gguf = Join-Path $root "dist\gguf\qwen3-4b-myanmar-q4_k_m.gguf"

if (-not (Test-Path $gguf)) {
    Write-Error "Missing GGUF model at: $gguf"
    exit 1
}

$temp = if ($Think) { "0.6" } else { "0.7" }
$topp = if ($Think) { "0.95" } else { "0.8" }
$argsList = @(
    "-m", $gguf,
    "-ngl", "99",
    "-c", "4096",
    "--temp", $temp,
    "--top-p", $topp,
    "--top-k", "20",
    "--presence-penalty", "1.5",
    "--repeat-penalty", "1.08",
    "--jinja"
)
if (-not $Think) {
    $argsList += @("--chat-template-kwargs", '{"enable_thinking": false}')
}

Write-Host "Starting Qwen3-4B-Myanmar (Q4_K_M, qwen35 native) on RTX 3050 GPU..." -ForegroundColor Cyan
& $cli @argsList
