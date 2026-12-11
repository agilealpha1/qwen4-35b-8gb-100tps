# =============================================================================
# test_stage2_quality.ps1 - Stage 2 quality gate: EN PPL of the AIF20 model vs K108-v3, same sm86-custom binary
#
#   cd C:\hackpapers\llamAmpere-custom
#   powershell -ExecutionPolicy Bypass -File .\test_stage2_quality.ps1
#
# Same harness and flags as llamAmpere-bench\prune_en\run_phase5.ps1 quality stage: MTP off (--spec-type none),
# ctx 8192, -np 1, -fa on, sjkvarn4 KV, -ngl 99 --fit off -fitt 500, Top-8; quality_harness.py --tf --copy --eval
# (teacher-forced KLD / top-1 / PPL vs the unpruned reference on heldout_passages.json, copy CER, 40 eval items).
# Both models are measured with bin\sm86\llama-server.exe, so the comparison does not mix binaries
# (Phase 5's K108-v3 = 8.085 was measured with v0.8.1.2).
#
# Gate S2Q: AIF20 model resident and EN PPL < 8.08.
# Output: stage2_quality.txt (+ the regenerated prune_en\quality_report.txt; original kept as quality_report.phase5.txt)
# =============================================================================
param(
    [string[]]$Configs   = @('K108-v3_sm86|K108-v3', 'K120-AIF20|K120-AIF20'),
    [double]  $PplMax    = 8.08,
    [switch]  $ReportOnly,               # skip the measurements, rebuild the report from quality\*.json
    [int]     $Port      = 8094,
    [int]     $FitTarget = 500,
    [string]  $BenchDir  = 'C:\hackpapers\llamAmpere-bench',
    [string]  $Py        = 'C:\hackpapers\Video Projects\tools\windows-production\venv\Scripts\python.exe'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
$Root = $PSScriptRoot
$Logs = Join-Path $Root 'logs'; New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$Exe  = Join-Path $Root 'bin\sm86\llama-server.exe'
$Pe   = Join-Path $BenchDir 'prune_en'
$Ple  = Join-Path $BenchDir 'models\qwen4_ple_iq4_nl.gguf'
function Say($m) { Write-Host "== $m" -ForegroundColor Cyan }
function Model-File([string]$label) { Join-Path $BenchDir ("models\Qwen4-35B-A3B-ATX-EN-Only-{0}.gguf" -f $label) }

$rep = Join-Path $Pe 'quality_report.txt'; $bak = Join-Path $Pe 'quality_report.phase5.txt'
if ((Test-Path $rep) -and -not (Test-Path $bak)) { Copy-Item $rep $bak }

Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Root*" } | Stop-Process -Force
$resident = @{}
$tStart = Get-Date
foreach ($c in $(if ($ReportOnly) { @() } else { $Configs })) {
    $label, $model = $c.Split('|')
    $file = Model-File $model
    if (-not (Test-Path $file)) { throw "missing $file" }
    Say "quality: $label ($model) MTP off, ctx 8192, Top-8"
    $a = @('-m', $file, '--ple', $Ple, '--host', '127.0.0.1', '--port', "$Port", '-c', '8192', '-np', '1', '-fa', 'on',
           '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4', '-ngl', '99', '--fit', 'off', '-fitt', "$FitTarget", '--spec-type', 'none')
    $argLine = ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $out = Join-Path $Logs "s2q_$label.out.log"; $err = Join-Path $Logs "s2q_$label.err.log"
    Set-Content -Path (Join-Path $Logs "s2q_$label.cmd.txt") -Value "$Exe $argLine"
    $p = Start-Process -FilePath $Exe -ArgumentList $argLine -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
    try {
        $t0 = Get-Date
        while ($true) {
            Start-Sleep -Milliseconds 500
            if ($p.HasExited) { throw "server exited during load: $(((Get-Content $err -Tail 8) -join ' | '))" }
            try { if ((Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5).StatusCode -eq 200) { break } } catch { }
            if (((Get-Date) - $t0).TotalSeconds -gt 900) { throw 'server did not become ready in 15 min' }
        }
        $log = ((Get-Content $err) + (Get-Content $out)) -join "`n"
        $resident[$label] = -not [bool]($log -match 'load_moe_arena|MoE cache auto-size|EXPERTS NOT PINNED|host experts \d+ MiB|n_cpu_moe\s*=\s*[1-9]')
        Write-Host "   resident: $($resident[$label])"
        & $Py -I (Join-Path $Pe 'quality_harness.py') --port $Port --label $label --tf --copy --eval
        if ($LASTEXITCODE) { throw "quality_harness.py exited with $LASTEXITCODE" }
    } finally { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; $p.WaitForExit() }
}

foreach ($c in $Configs) {   # -ReportOnly: residency from the saved server logs of the measured run
    $label = $c.Split('|')[0]
    if (-not $resident.ContainsKey($label)) {
        $log = ((Get-Content (Join-Path $Logs "s2q_$label.err.log") -ErrorAction SilentlyContinue) + (Get-Content (Join-Path $Logs "s2q_$label.out.log") -ErrorAction SilentlyContinue)) -join "`n"
        $resident[$label] = [bool]$log -and -not [bool]($log -match 'load_moe_arena|MoE cache auto-size|EXPERTS NOT PINNED|host experts \d+ MiB|n_cpu_moe\s*=\s*[1-9]')
    }
}
Say 'report'
$eval = @(& $Py -I (Join-Path $Pe 'grade_eval.py') 2>&1 | ForEach-Object { "$_" })   # eval_scores.json feeds the report
$q = @(& $Py -I (Join-Path $Pe 'quality_harness.py') --report | ForEach-Object { "$_" })
$L = New-Object System.Collections.Generic.List[string]
$L.Add('Stage 2 quality - AIF20 vs K108-v3, both on bin\sm86\llama-server.exe (MTP off, ctx 8192, Top-8, -ngl 99 --fit off)')
$L.Add("date: $(Get-Date -Format 'yyyy-MM-dd HH:mm') | resident: $(($resident.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ', ')")
$L.Add('')
foreach ($qline in $q) { $L.Add($qline) }
$aifLabel = $Configs[-1].Split('|')[0]
$row = $q | Where-Object { $_ -match "^$([regex]::Escape($aifLabel))\s" } | Select-Object -First 1
$ppl = $null
if ($row) { $cols = ($row -split '\|')[0].Trim() -split '\s+'; $ppl = [double]$cols[-1] }
$pass = ($ppl -ne $null) -and ($ppl -lt $PplMax) -and $resident[$aifLabel]
$L.Add('')
$L.Add("S2Q $aifLabel EN PPL = $ppl (gate < $PplMax, resident $($resident[$aifLabel])): $(if ($pass) { 'PASS' } else { 'FAIL' })")
$L.Add(("total time {0:N1} min" -f ((Get-Date) - $tStart).TotalMinutes))
$L | Set-Content -Path (Join-Path $Root 'stage2_quality.txt') -Encoding UTF8
$L | ForEach-Object { Write-Host $_ }
if (-not $pass) { exit 1 }
