# =============================================================================
# run_gsq_k112.ps1 - start llama-server with Qwen4-35B-A3B-ATX-EN-Only-GSQ-IQ2S-K112 (fully VRAM-resident)
#
#   powershell -ExecutionPolicy Bypass -File .\run_gsq_k112.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_gsq_k112.ps1 -Ctx 16384 -Port 8080
#   powershell -ExecutionPolicy Bypass -File .\run_gsq_k112.ps1 -NoMtp
#
# Same settings as the Stage 2 speed gate (118.6 tok/s, peak 7379 MiB at ctx 8192):
#   sm86-custom binary, -ngl 99 --fit off -fitt 300, flash attention, sjkvarn4 KV cache,
#   MTP draft n-max 2 / n-min-adaptive 1, PIPESTOP 0.95 / NMAX 2.
# The model file must keep its -00001-of-00002 suffix; the n-gram table is supplied with --ple.
# Close other GPU apps first: the model needs ~7.4 GB of the 8 GB card at ctx 8192.
# OpenAI-compatible API: http://<Host>:<Port>/v1/chat/completions   Web UI: http://<Host>:<Port>/
# Stop with Ctrl+C.
# =============================================================================
param(
    [int]   $Ctx      = 8192,
    [int]   $Port     = 8080,
    [string]$ListenOn = '127.0.0.1',     # use 0.0.0.0 to serve other machines on the LAN
    [int]   $FitTarget = 300,            # MiB of VRAM left free; raise if loading fails or other apps use the GPU
    [switch]$NoMtp,                      # disable MTP speculative decoding
    [ValidateSet('K108','K112','K116','K120')][string]$K = 'K112',   # K112 = fastest that passes PPL; K120 = best quality (PPL 7.41, ~111 tok/s)
    [string]$ModelDir = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'models'),
    [string[]]$Extra  = @()              # extra llama-server arguments, e.g. -Extra '--reasoning-effort','high'
)
$ErrorActionPreference = 'Stop'
$Root   = $PSScriptRoot
$Server = Join-Path $Root 'bin\sm86\llama-server.exe'
$Model  = Join-Path $ModelDir "Qwen4-35B-A3B-ATX-EN-Only-GSQ-IQ2S-$K-00001-of-00002.gguf"
$Ple    = Join-Path $ModelDir 'qwen4_ple_iq4_nl.gguf'
foreach ($f in $Server, $Model, $Ple) { if (-not (Test-Path $f)) { throw "missing $f" } }

# CUDA runtime DLLs
$cuda = Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory -Filter 'v12.*' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
if ($cuda) { $env:Path = "$($cuda.FullName)\bin;$env:Path" }

$used = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
Write-Host "GPU memory in use before start: $used MiB" -ForegroundColor Cyan
if ($used -gt 900) { Write-Host "WARNING: over 900 MiB already in use - close other GPU apps or the model may not stay resident" -ForegroundColor Yellow }

$a = @('-m', $Model, '--ple', $Ple, '--host', $ListenOn, '--port', "$Port", '-c', "$Ctx", '-np', '1', '-fa', 'on',
       '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4', '-ngl', '99', '--fit', 'off', '-fitt', "$FitTarget")
if ($NoMtp) { $a += @('--spec-type', 'none') }
else {
    $a += @('--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1')
    $env:LLAMA_Q4S_PIPESTOP = '0.95'; $env:LLAMA_Q4S_PIPESTOP_NMAX = '2'
}
$a += $Extra

Write-Host "Starting: $Server $($a -join ' ')" -ForegroundColor Cyan
Write-Host "API: http://$($ListenOn):$Port/v1/chat/completions   (Ctrl+C to stop)" -ForegroundColor Green
& $Server @a
