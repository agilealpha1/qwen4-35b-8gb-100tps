# =============================================================================
# launch_best_rtx3070.ps1 - RTX 3070 Ti 8GB Launcher (llamAmpere v0.8.2.2)
#
#   .\launch_best_rtx3070.ps1                 # K108-v3  : Full Top-8, MTP d=2, ctx 8192  (108.55 tok/s, 6.76 GB 100% GPU)
#   .\launch_best_rtx3070.ps1 -Mode lossless  # Lossless : Unpruned 2.9bpw + moe_seed.mcs, ctx 32768 (40/40, ~62 tok/s)
#
# OpenAI-compatible API & Web UI: http://127.0.0.1:8080
# =============================================================================
param(
    [ValidateSet('k108', 'lossless')]
    [string]$Mode = 'k108',
    [int]$Port = 8080,
    [int]$Ctx = 0
)
$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
$Server = Join-Path $Root 'bin\v0.8.2.2\llamampere-v0.8.2.2-windows-x86_64-cuda12-server\llama-server.exe'
if (-not (Test-Path $Server)) {
    $Server = Join-Path $Root 'bin\v0.8.1.2\llamampere-v0.8.1.2-windows-x86_64-cuda12-server\llama-server.exe'
}
$Ple  = Join-Path $Root 'models\qwen4_ple_iq4_nl.gguf'
$Seed = Join-Path $Root 'prune_en\moe_seed.mcs'
if (-not (Test-Path $Seed)) { $Seed = Join-Path $Root '02-expert-pruning\moe_seed.mcs' }

if (-not (Test-Path $Server)) { throw "Missing llamAmpere server under $Root\bin" }
if (-not (Test-Path $Ple))    { throw "Missing PLE N-gram table: $Ple" }

# Pre-flight idle VRAM check so K108-v3 stays 100% resident on GPU
$env:PATH = "C:\Windows\Sysnative;C:\Windows\System32;$env:PATH"
try {
    $idleVram = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
    Write-Host "== Server: $Server" -ForegroundColor Gray
    Write-Host "== Idle GPU VRAM before launch: $idleVram MiB" -ForegroundColor Gray
    if ($Mode -eq 'k108' -and $idleVram -gt 750) {
        Write-Warning "Idle VRAM is $idleVram MiB (> 750 MiB). Close browsers/Electron apps so K108-v3 stays 100% on GPU."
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
        'k108' {
            $Model  = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-EN-Only-K108-v3.gguf'
            $UseCtx = if ($Ctx -gt 0) { $Ctx } else { 8192 }
            $env:LLAMA_Q4S_PIPESTOP      = '0.95'
            $env:LLAMA_Q4S_PIPESTOP_NMAX = '2'
            Remove-Item Env:LLAMA_MOE_CACHE_SEED -ErrorAction SilentlyContinue
            $SrvArgs = @(
                '-m', $Model, '--ple', $Ple,
                '--host', '127.0.0.1', '--port', "$Port",
                '-c', "$UseCtx", '-ngl', '99', '--fit', 'off', '-fitt', '500',
                '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
                '--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1'
            )
            Write-Host "== Launching K108-v3 + v0.8.2.2 (Full Top-8, MTP d=2, ctx $UseCtx | 108.55 tok/s, 100% GPU)" -ForegroundColor Green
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
    Write-Host "   API & Web UI: http://127.0.0.1:$Port  (watch startup log for 'keeping routed experts on GPU')" -ForegroundColor Gray
    & $Server @SrvArgs
} finally {
    foreach ($k in $savedEnv.Keys) {
        if ($null -eq $savedEnv[$k]) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
        else { Set-Item "Env:$k" $savedEnv[$k] }
    }
}
