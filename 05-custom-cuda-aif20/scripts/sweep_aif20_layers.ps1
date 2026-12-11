# =============================================================================
# sweep_aif20_layers.ps1 - Stage 2 hybrid: AIF20 sensitivity per layer group
#
#   powershell -ExecutionPolicy Bypass -File .\sweep_aif20_layers.ps1
#   powershell -ExecutionPolicy Bypass -File .\sweep_aif20_layers.ps1 -Groups '4-9','10-15' -Base K112-v3
#
# For each group: llama-quantize AIF20 with LLAMA_AIF20_LAYERS=<group> on the -Base model (only that group's
# routed experts become AIF20, everything else is byte-copied), then quality_harness.py --tf (teacher-forced
# KLD / top-1 / PPL vs the unpruned reference on heldout_passages.json) on bin\sm86\llama-server.exe with the
# Phase 5 quality flags (MTP off, ctx 8192, Top-8, -ngl 99 --fit off -fitt 500). The base model is measured
# with the same binary first ('<Base>_sm86' label). Per-group delta = group run - base run.
# Output: stage2_sweep.txt, logs\sweep_*; the per-group models are deleted after measuring (-KeepModels keeps them).
# =============================================================================
param(
    [string[]]$Groups    = @('4-9', '10-15', '16-21', '22-27', '28-33', '34-39'),
    [string]  $Base      = 'K112-v3',
    [string]  $Imatrix   = 'C:\hackpapers\llamAmpere-custom\data\imatrix_k112_en.gguf',
    [switch]  $KeepModels,
    [int]     $Port      = 8094,
    [string]  $BenchDir  = 'C:\hackpapers\llamAmpere-bench',
    [string]  $Py        = 'C:\hackpapers\Video Projects\tools\windows-production\venv\Scripts\python.exe'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
$Root = $PSScriptRoot
$Logs = Join-Path $Root 'logs'
$Bin  = Join-Path $Root 'bin\sm86'
$Pe   = Join-Path $BenchDir 'prune_en'
$Ple  = Join-Path $BenchDir 'models\qwen4_ple_iq4_nl.gguf'
$cuda = (Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory -Filter 'v12.*' | Sort-Object Name -Descending | Select-Object -First 1).FullName
$env:Path = "$cuda\bin;$env:Path"
function Say($m) { Write-Host "== $m" -ForegroundColor Cyan }
function Model-File([string]$label) { Join-Path $BenchDir ("models\Qwen4-35B-A3B-ATX-EN-Only-{0}.gguf" -f $label) }

function Measure-Tf([string]$file, [string]$label) {
    $a = @('-m', $file, '--ple', $Ple, '--host', '127.0.0.1', '--port', "$Port", '-c', '8192', '-np', '1', '-fa', 'on',
           '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4', '-ngl', '99', '--fit', 'off', '-fitt', '500', '--spec-type', 'none')
    $argLine = ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $out = Join-Path $Logs "sweep_$label.out.log"; $err = Join-Path $Logs "sweep_$label.err.log"
    $p = Start-Process -FilePath (Join-Path $Bin 'llama-server.exe') -ArgumentList $argLine -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
    try {
        $t0 = Get-Date
        while ($true) {
            Start-Sleep -Milliseconds 500
            if ($p.HasExited) { throw "server exited during load: $(((Get-Content $err -Tail 8) -join ' | '))" }
            try { if ((Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5).StatusCode -eq 200) { break } } catch { }
            if (((Get-Date) - $t0).TotalSeconds -gt 900) { throw 'server did not become ready in 15 min' }
        }
        & $Py -I (Join-Path $Pe 'quality_harness.py') --port $Port --label $label --tf
        if ($LASTEXITCODE) { throw "quality_harness.py exited with $LASTEXITCODE" }
    } finally { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; $p.WaitForExit() }
}

Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Root*" } | Stop-Process -Force
$tStart = Get-Date
$baseLabel = "$($Base)_sm86"
if (-not (Test-Path (Join-Path $Pe "quality\tf_$baseLabel.json"))) {
    Say "base $baseLabel"
    Measure-Tf (Model-File $Base) $baseLabel
}
$labels = @()
foreach ($g in $Groups) {
    $label = "$($Base)_a20_$($g)"
    $labels += $label
    if (Test-Path (Join-Path $Pe "quality\tf_$label.json")) { Write-Host "   $label already measured"; continue }
    $dst = Model-File "$($Base)-AIF20sw"
    Say "group $g -> $label"
    $env:LLAMA_AIF20_LAYERS = $g
    $ErrorActionPreference = 'Continue'   # PS 5.1: native stderr must not become a terminating error
    try {
        & (Join-Path $Bin 'llama-quantize.exe') --allow-requantize --imatrix $Imatrix (Model-File $Base) $dst AIF20 14 *>&1 |
            ForEach-Object { "$_" } | Out-File (Join-Path $Logs "sweep_quantize_$g.log") -Encoding utf8
        if ($LASTEXITCODE) { throw "llama-quantize failed for $g" }
    } finally { Remove-Item Env:\LLAMA_AIF20_LAYERS -ErrorAction SilentlyContinue; $ErrorActionPreference = 'Stop' }
    $nconv = @(Select-String -Path (Join-Path $Logs "sweep_quantize_$g.log") -Pattern 'converting to aif20').Count
    Write-Host "   converted $nconv expert tensors"
    Measure-Tf $dst $label
    if (-not $KeepModels) { Remove-Item $dst -Force }
}

# per-group deltas from the tf json files (same metric code as the quality report)
$sumPy = Join-Path $Logs 'sweep_summary.py'
@'
import sys, os
pe, base, labels = sys.argv[1], sys.argv[2], sys.argv[3:]
out = os.popen(f'"{sys.executable}" -I "{os.path.join(pe, "quality_harness.py")}" --report').read().splitlines()
rows = {}
for l in out:
    parts = l.split('|')
    if len(parts) < 3: continue
    c = parts[0].split()
    if len(c) == 4 and c[0] in [base] + labels:
        try: rows[c[0]] = (float(c[1]), float(c[2].rstrip('%')), float(c[3]))
        except ValueError: pass
b = rows.get(base)
print(f"{'label':28s} {'EN KLD':>8s} {'top1':>7s} {'EN PPL':>8s} {'dKLD':>8s} {'dPPL':>8s}")
for k in [base] + labels:
    if k not in rows: print(f"{k:28s} missing"); continue
    r = rows[k]
    d = '' if k == base or not b else f"{r[0]-b[0]:8.4f} {r[2]-b[2]:8.3f}"
    print(f"{k:28s} {r[0]:8.4f} {r[1]:6.1f}% {r[2]:8.3f} {d}")
'@ | Set-Content -Path $sumPy -Encoding ASCII
$sum = @(& $Py -I $sumPy $Pe $baseLabel @labels | ForEach-Object { "$_" })
$L = @("Stage 2 hybrid sweep - AIF20 on one 6-layer group of $Base at a time (imatrix $(Split-Path $Imatrix -Leaf)), sm86 binary, MTP off, ctx 8192",
       "date: $(Get-Date -Format 'yyyy-MM-dd HH:mm')", '') + $sum + @('', ("total time {0:N1} min" -f ((Get-Date) - $tStart).TotalMinutes))
$L | Set-Content -Path (Join-Path $Root 'stage2_sweep.txt') -Encoding UTF8
$L | ForEach-Object { Write-Host $_ }
