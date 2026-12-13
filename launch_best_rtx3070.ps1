# =============================================================================
# launch_best_rtx3070.ps1 - RTX 3070 Ti 8GB Launcher (llamAmpere sm86-custom / v0.8.2.2)
#
#   .\launch_best_rtx3070.ps1                 # GSQ-K112 : Dual-gate champion (118.6 tok/s, PPL 8.041, 37/40, 12/12 copy)
#   .\launch_best_rtx3070.ps1 -Mode gsq-k120  # GSQ-K120 : Quality champion   (111.3 tok/s, PPL 7.410, 36/40, 12/12 copy)
#   .\launch_best_rtx3070.ps1 -Mode k112      # K112-AIF20h : Quality-leaning hybrid (110.4 tok/s, PPL 7.907, 8K)
#   .\launch_best_rtx3070.ps1 -Mode k116      # K116-AIF20h : Speed-leaning hybrid   (115.2 tok/s, 36/40 eval, 8K)
#   .\launch_best_rtx3070.ps1 -Mode k108      # K108-v3     : Stock v0.8.2.2 / sm86  (108.55 tok/s, 8K)
#   .\launch_best_rtx3070.ps1 -Mode lossless  # Lossless    : Unpruned 2.9bpw + moe_seed.mcs (40/40, 32K)
#
# OpenAI-compatible API & Web UI: http://127.0.0.1:8080
# =============================================================================
param(
    [ValidateSet('gsq-k112', 'gsq-k120', 'gsq-k116', 'k112', 'k116', 'k108', 'lossless')]
    [string]$Mode = 'gsq-k112',
    [int]$Port = 8080,
    [int]$Ctx = 0
)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot

$ServerCandidates = @(
    (Join-Path $Root 'bin\sm86\llama-server.exe'),
    (Join-Path (Split-Path $Root -Parent) 'llamAmpere-custom\bin\sm86\llama-server.exe'),
    (Join-Path $Root 'bin\v0.8.2.2\llamampere-v0.8.2.2-windows-x86_64-cuda12-server\llama-server.exe'),
    (Join-Path $Root 'bin\v0.8.1.2\llamampere-v0.8.1.2-windows-x86_64-cuda12-server\llama-server.exe')
)
$Server = $ServerCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1

$Ple  = Join-Path $Root 'models\qwen4_ple_iq4_nl.gguf'
$Seed = Join-Path $Root 'prune_en\moe_seed.mcs'
if (-not (Test-Path $Seed)) { $Seed = Join-Path $Root '02-expert-pruning\moe_seed.mcs' }

if (-not $Server)           { throw "Missing llama-server.exe under $Root\bin (build 05-custom-cuda-aif20 for k112/k116 or download v0.8.2.2 for k108/lossless)." }
if (-not (Test-Path $Ple))  { throw "Missing PLE N-gram table: $Ple" }

# Prepend CUDA 12 runtime bin for custom sm_86 builds + System32 for nvidia-smi
$cudaDir = Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory -Filter 'v12.*' -ErrorAction SilentlyContinue |
           Sort-Object Name -Descending | Select-Object -First 1
if ($cudaDir) { $env:PATH = "$($cudaDir.FullName)\bin;$env:PATH" }
$env:PATH = "C:\Windows\Sysnative;C:\Windows\System32;$env:PATH"

try {
    $idleVram = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
    Write-Host "== Server: $Server" -ForegroundColor Gray
    Write-Host "== Idle GPU VRAM before launch: $idleVram MiB" -ForegroundColor Gray
    if ($Mode -in @('gsq-k112', 'gsq-k120', 'gsq-k116', 'k112', 'k116', 'k108') -and $idleVram -gt 750) {
        Write-Warning "Idle VRAM is $idleVram MiB (> 750 MiB). Close browsers/Electron apps so the model stays 100% on GPU."
    }
} catch {
    Write-Warning "Could not query nvidia-smi for idle VRAM check."
}

$savedEnv = @{
    LLAMA_Q4S_PIPESTOP      = $env:LLAMA_Q4S_PIPESTOP
    LLAMA_Q4S_PIPESTOP_NMAX = $env:LLAMA_Q4S_PIPESTOP_NMAX
    LLAMA_MOE_CACHE_SEED    = $env:LLAMA_MOE_CACHE_SEED
}

try {
    switch ($Mode) {
        'gsq-k112' {
            $Model  = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-EN-Only-GSQ-IQ2S-K112-00001-of-00002.gguf'
            $UseCtx = if ($Ctx -gt 0) { $Ctx } else { 8192 }
            $env:LLAMA_Q4S_PIPESTOP      = '0.95'
            $env:LLAMA_Q4S_PIPESTOP_NMAX = '2'
            Remove-Item Env:LLAMA_MOE_CACHE_SEED -ErrorAction SilentlyContinue
            $SrvArgs = @(
                '-m', $Model, '--ple', $Ple,
                '--host', '127.0.0.1', '--port', "$Port",
                '-c', "$UseCtx", '-ngl', '99', '--fit', 'off', '-fitt', '300',
                '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
                '--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1'
            )
            Write-Host "== Launching GSQ-IQ2S-K112 (118.6 tok/s, PPL 8.041, 37/40 eval, 12/12 copy, 100% GPU)" -ForegroundColor Green
        }
        'gsq-k120' {
            $Model  = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-EN-Only-GSQ-IQ2S-K120-00001-of-00002.gguf'
            $UseCtx = if ($Ctx -gt 0) { $Ctx } else { 8192 }
            $env:LLAMA_Q4S_PIPESTOP      = '0.95'
            $env:LLAMA_Q4S_PIPESTOP_NMAX = '2'
            Remove-Item Env:LLAMA_MOE_CACHE_SEED -ErrorAction SilentlyContinue
            $SrvArgs = @(
                '-m', $Model, '--ple', $Ple,
                '--host', '127.0.0.1', '--port', "$Port",
                '-c', "$UseCtx", '-ngl', '99', '--fit', 'off', '-fitt', '300',
                '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
                '--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1'
            )
            Write-Host "== Launching GSQ-IQ2S-K120 (111.3 tok/s, PPL 7.410, KLD 0.904, 36/40 eval, 12/12 copy, 100% GPU)" -ForegroundColor Green
        }
        'gsq-k116' {
            $Model  = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-EN-Only-GSQ-IQ2S-K116-00001-of-00002.gguf'
            $UseCtx = if ($Ctx -gt 0) { $Ctx } else { 8192 }
            $env:LLAMA_Q4S_PIPESTOP      = '0.95'
            $env:LLAMA_Q4S_PIPESTOP_NMAX = '2'
            Remove-Item Env:LLAMA_MOE_CACHE_SEED -ErrorAction SilentlyContinue
            $SrvArgs = @(
                '-m', $Model, '--ple', $Ple,
                '--host', '127.0.0.1', '--port', "$Port",
                '-c', "$UseCtx", '-ngl', '99', '--fit', 'off', '-fitt', '300',
                '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
                '--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1'
            )
            Write-Host "== Launching GSQ-IQ2S-K116 (113.4 tok/s, PPL 7.756, 12/12 copy, 100% GPU)" -ForegroundColor Green
        }
        'k112' {
            $Model  = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-EN-Only-K112-AIF20h.gguf'
            $UseCtx = if ($Ctx -gt 0) { $Ctx } else { 8192 }
            $env:LLAMA_Q4S_PIPESTOP      = '0.95'
            $env:LLAMA_Q4S_PIPESTOP_NMAX = '2'
            Remove-Item Env:LLAMA_MOE_CACHE_SEED -ErrorAction SilentlyContinue
            $SrvArgs = @(
                '-m', $Model, '--ple', $Ple,
                '--host', '127.0.0.1', '--port', "$Port",
                '-c', "$UseCtx", '-ngl', '99', '--fit', 'off', '-fitt', '300',
                '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
                '--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1'
            )
            Write-Host "== Launching K112-AIF20h (13-layer AIF20 hybrid, MTP d=2, ctx $UseCtx | 110.4 tok/s, PPL 7.907, 100% GPU)" -ForegroundColor Green
        }
        'k116' {
            $Model  = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-EN-Only-K116-AIF20h.gguf'
            $UseCtx = if ($Ctx -gt 0) { $Ctx } else { 8192 }
            $env:LLAMA_Q4S_PIPESTOP      = '0.95'
            $env:LLAMA_Q4S_PIPESTOP_NMAX = '2'
            Remove-Item Env:LLAMA_MOE_CACHE_SEED -ErrorAction SilentlyContinue
            $SrvArgs = @(
                '-m', $Model, '--ple', $Ple,
                '--host', '127.0.0.1', '--port', "$Port",
                '-c', "$UseCtx", '-ngl', '99', '--fit', 'off', '-fitt', '300',
                '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
                '--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1'
            )
            Write-Host "== Launching K116-AIF20h (24-layer AIF20 hybrid, MTP d=2, ctx $UseCtx | 115.2 tok/s, 36/40 eval, 100% GPU)" -ForegroundColor Green
        }
        'k108' {
            $Model  = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-EN-Only-K108-v3.gguf'
            $UseCtx = if ($Ctx -gt 0) { $Ctx } else { 8192 }
            $env:LLAMA_Q4S_PIPESTOP      = '0.95'
            $env:LLAMA_Q4S_PIPESTOP_NMAX = '2'
            Remove-Item Env:LLAMA_MOE_CACHE_SEED -ErrorAction SilentlyContinue
            $SrvArgs = @(
                '-m', $Model, '--ple', $Ple,
                '--host', '127.0.0.1', '--port', "$Port",
                '-c', "$UseCtx", '-ngl', '99', '--fit', 'off', '-fitt', '300',
                '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
                '--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1'
            )
            Write-Host "== Launching K108-v3 (Full Top-8, MTP d=2, ctx $UseCtx | 108.55 tok/s, 100% GPU)" -ForegroundColor Green
        }
        'lossless' {
            $Model  = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf'
            $UseCtx = if ($Ctx -gt 0) { $Ctx } else { 32768 }
            Remove-Item Env:LLAMA_Q4S_PIPESTOP, Env:LLAMA_Q4S_PIPESTOP_NMAX -ErrorAction SilentlyContinue
            if (Test-Path $Seed) { $env:LLAMA_MOE_CACHE_SEED = $Seed }
            $SrvArgs = @(
                '-m', $Model, '--ple', $Ple,
                '--host', '127.0.0.1', '--port', "$Port",
                '-c', "$UseCtx", '--cpu-moe', '--moe-cache', 'auto',
                '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
                '--spec-type', 'none'
            )
            Write-Host "== Launching LOSSLESS: Unpruned 2.9bpw + moe_seed.mcs (40/40, ctx $UseCtx, ~62 tok/s)" -ForegroundColor Yellow
        }
    }

    if (-not (Test-Path $Model)) { throw "Missing model file: $Model" }
    Write-Host "   API & Web UI: http://127.0.0.1:$Port" -ForegroundColor Gray
    & $Server @SrvArgs
} finally {
    foreach ($k in $savedEnv.Keys) {
        if ($null -eq $savedEnv[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
        else { Set-Item "Env:$k" $savedEnv[$k] }
    }
}
