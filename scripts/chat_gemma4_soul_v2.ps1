<#
.SYNOPSIS
  Interactive local natural Yangon Burmese chat with Gemma-4-E4B-Myanmar-Soul-v2 (Q4_K_M GGUF)!
.EXAMPLE
  .\scripts\chat_gemma4_soul_v2.ps1
  .\scripts\chat_gemma4_soul_v2.ps1 -SystemPrompt
#>
param(
    [switch]$SystemPrompt,
    [int]$GpuLayers = 24
)

[Console]::InputEncoding  = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null

$root = Split-Path -Parent $PSScriptRoot
$cli  = Join-Path $root "dist\llama_bin\llama-cli.exe"
$gguf = Join-Path $root "dist\gguf\gemma-4-e4b-myanmar-soul-v2-q4_k_m.gguf"

if (-not (Test-Path $gguf)) {
    Write-Error "Missing GGUF model at: $gguf"
    exit 1
}

$env:LLAMA_ARG_CHAT_TEMPLATE_KWARGS = '{"enable_thinking": false}'
$argsList = @(
    "-m", $gguf,
    "-ngl", "$GpuLayers",
    "-c", "4096",
    "--temp", "0.7",
    "--top-p", "0.9",
    "--top-k", "40",
    "--repeat-penalty", "1.05",
    "--jinja"
)
if ($SystemPrompt) {
    $sys = "Reply in natural everyday spoken Yangon Burmese matching the user's tone and pronouns. Keep casual replies concise with zero formal literary prose."
    $argsList += @("-sys", $sys)
}

Write-Host "Starting Gemma-4-E4B-Myanmar-Soul-v2 (Q4_K_M)..." -ForegroundColor Cyan
& $cli @argsList
