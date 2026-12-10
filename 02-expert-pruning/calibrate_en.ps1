# =============================================================================
# calibrate_en.ps1 - record which routed experts Qwen4-35B-A3B actually uses on English + code
#
#   cd C:\hackpapers\llamAmpere-bench\prune_en
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\calibrate_en.ps1
#
# Uses the stock llamAmpere llama-server.exe (no CUDA toolkit) and its built-in expert trace
# (LLAMA_MOE_CACHE_TRACE): every MoE-cache lookup writes the selected expert ids of each layer.
# Lookups only happen for batches of <= 32 tokens, so the server runs in the Phase 1 small-card
# mode (--cpu-moe --moe-cache auto) with -ub 32 -b 32 and the prompt streamer off.
#
#   phase 1  corpus : calib_corpus.json  (~30K tokens of Python, C++ and English docs) -> trace_corpus.bin
#   phase 2  gen    : calib_prompts.json (60 English/code/reasoning prompts, MTP ON)  -> trace_gen.bin
#
# Re-run only the generation phase with the MTP layer traced (needed for blk.40):
#   .\calibrate_en.ps1 -GenOnly -MtpShared -MaxPrompts 20 -GenTrace trace_gen_mtp2.bin
# Phase 3 numbers slice:
#   .\calibrate_en.ps1 -GenOnly -PromptsFile calib_numbers.json -GenTrace trace_gen_num.bin
# (-MtpOnHost alone moves the MTP experts to RAM, but the draft context then computes them on the CPU
#  outside the traced cache; -MtpShared routes them through the target context's cache.)
#
# Outputs (this folder): trace_corpus.bin, trace_gen.bin, calib_gen.jsonl, calib_summary.json, logs\calib_*.log
# Then: python calibrate_en.py  (turns the traces into expert_stats.json)
# =============================================================================
param(
    [int]$Port = 8090,
    [int]$GenTokens = 384,
    [int]$MaxChunks = 0,      # 0 = whole corpus
    [int]$MaxPrompts = 0,     # 0 = all prompts
    [switch]$GenOnly,         # skip the corpus phase (keep the existing trace_corpus.bin)
    [switch]$MtpOnHost,       # LLAMA_MTP_KEEP_GPU=0: MTP layer experts go through the cache, so blk.40 is traced too
    [switch]$MtpShared,       # GGML_MOE_CACHE_MTP_SHARED=1: the MTP draft context borrows the target's MoE cache (traced)
    [string]$GenTrace = 'trace_gen.bin',
    [string]$PromptsFile = 'calib_prompts.json'   # e.g. calib_numbers.json for the Phase 3 numbers slice
)
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
Set-Location $PSScriptRoot
$Here = $PSScriptRoot
$Root = Split-Path $Here -Parent
$Logs = Join-Path $Here 'logs'
New-Item -ItemType Directory -Force -Path $Logs | Out-Null

$Model = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf'
$Ple   = Join-Path $Root 'models\qwen4_ple_iq4_nl.gguf'
$server = Get-ChildItem -Recurse -Filter 'llama-server.exe' (Join-Path $Root 'bin') -ErrorAction SilentlyContinue |
          Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $server) { throw "llama-server.exe not found under $Root\bin" }
foreach ($f in $Model, $Ple, (Join-Path $Here 'calib_corpus.json'), (Join-Path $Here $PromptsFile)) {
    if (-not (Test-Path $f)) { throw "missing $f" }
}
$server = $server.FullName
function Say($m) { Write-Host "== $m" -ForegroundColor Cyan }
Say "server: $server"

$corpus  = (Get-Content -Raw -Encoding UTF8 (Join-Path $Here 'calib_corpus.json')  | ConvertFrom-Json).chunks
$prompts = (Get-Content -Raw -Encoding UTF8 (Join-Path $Here $PromptsFile) | ConvertFrom-Json).prompts
if ($MaxChunks -gt 0)  { $corpus  = @($corpus  | Select-Object -First $MaxChunks) }
if ($MaxPrompts -gt 0) { $prompts = @($prompts | Select-Object -First $MaxPrompts) }

function Post-Json([string]$path, $body, [int]$timeout = 1800) {
    $json = $body | ConvertTo-Json -Depth 8 -Compress
    $r = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$Port$path" -ContentType 'application/json; charset=utf-8' `
                           -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec $timeout
    return ([Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json)
}

function Start-Traced([string]$trace, [string]$tag) {
    Remove-Item $trace -ErrorAction SilentlyContinue
    $env:LLAMA_MOE_CACHE_TRACE = $trace          # inherited by the child process only for this launch
    $env:LLAMA_INK_STREAM      = '0'             # prompts must go through the cache lookups (and the trace)
    if ($MtpOnHost) { $env:LLAMA_MTP_KEEP_GPU = '0' }   # MTP layer experts on the host
    if ($MtpShared) { $env:GGML_MOE_CACHE_MTP_SHARED = '1' }   # ... and looked up through the target's (traced) MoE cache
    $a = @('-m', $Model, '--ple', $Ple, '--host', '127.0.0.1', '--port', "$Port",
           '-c', '8192', '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4',
           '--cpu-moe', '--moe-cache', 'auto', '-ub', '32', '-b', '32')
    $argLine = ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $err = Join-Path $Logs "calib_$tag.err.log"; $out = Join-Path $Logs "calib_$tag.out.log"
    Set-Content -Path (Join-Path $Logs "calib_$tag.cmd.txt") -Value "LLAMA_MOE_CACHE_TRACE=$trace LLAMA_INK_STREAM=0 MtpOnHost=$MtpOnHost MtpShared=$MtpShared $server $argLine"
    $p = Start-Process -FilePath $server -ArgumentList $argLine -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
    Remove-Item Env:\LLAMA_MOE_CACHE_TRACE, Env:\LLAMA_INK_STREAM
    Remove-Item Env:\LLAMA_MTP_KEEP_GPU, Env:\GGML_MOE_CACHE_MTP_SHARED -ErrorAction SilentlyContinue
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Milliseconds 500
        if ($p.HasExited) { throw "server exited during load - see $err`n$((Get-Content $err -Tail 25) -join "`n")" }
        try { if ((Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5).StatusCode -eq 200) { break } } catch { }
        if (((Get-Date) - $t0).TotalSeconds -gt 1200) { Stop-Process -Id $p.Id -Force; throw 'server did not become ready in 20 min' }
    }
    if (-not (Select-String -Path $err -Pattern 'MoE cache auto-size' -Quiet)) {
        Write-Host "   WARNING: no MoE cache in the log - the trace may stay empty" -ForegroundColor Yellow
    }
    Write-Host ("   ready in {0:N0} s" -f ((Get-Date) - $t0).TotalSeconds)
    return $p
}

function Stop-Traced($p) {
    # The trace is flushed by the C runtime as it grows; a hard stop can lose only the last few KiB.
    Stop-Process -Id $p.Id -Force; $p.WaitForExit(); Start-Sleep -Seconds 1
}

Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Root*" } | Stop-Process -Force
$summary = [ordered]@{ started = (Get-Date -Format 's'); server = $server; corpus_chunks = $corpus.Count; prompts = $prompts.Count }
$tAll = Get-Date

# ----------------------------------------------------------------------------- phase 1: corpus (prefill)
if (-not $GenOnly) {
    Say "phase 1/2: corpus prefill, $($corpus.Count) chunks -> trace_corpus.bin"
    $traceC = Join-Path $Here 'trace_corpus.bin'
    $p = Start-Traced $traceC 'corpus'
    $nTok = 0; $t0 = Get-Date; $i = 0
    try {
        foreach ($c in $corpus) {
            $i++
            $r = Post-Json '/completion' @{ prompt = $c.text; n_predict = 1; temperature = 0; cache_prompt = $false }
            $nTok += [int]$r.timings.prompt_n
            if ($i % 10 -eq 0 -or $i -eq $corpus.Count) {
                $el = ((Get-Date) - $t0).TotalSeconds
                Write-Host ("   {0,3}/{1}  {2,6} tokens  {3,6:N1} tok/s  ETA {4:N0} s" -f $i, $corpus.Count, $nTok, ($nTok / $el), ($el / $i * ($corpus.Count - $i)))
            }
        }
    } finally { Stop-Traced $p }
    $summary.corpus_prompt_tokens = $nTok
    $summary.corpus_seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
    $summary.trace_corpus_bytes = (Get-Item $traceC).Length
    $expect = [long]$nTok * 40 * 8 * 4
    Write-Host ("   trace_corpus.bin: {0:N1} MB (about {1:N1} MB expected if every prefill token was traced)" -f ($summary.trace_corpus_bytes / 1e6), ($expect / 1e6))
    if ($summary.trace_corpus_bytes -lt 0.5 * $expect) {
        Write-Host "   WARNING: the corpus trace is much smaller than expected - prefill batches may have bypassed the cache." -ForegroundColor Yellow
    }
}

# ----------------------------------------------------------------------------- phase 2: generation (decode + MTP)
Say "phase 2/2: generation, $($prompts.Count) prompts x $GenTokens tokens (MTP on$(if ($MtpOnHost) { ', MTP layer on the host' })$(if ($MtpShared) { ', MTP experts via the shared cache' })) -> $GenTrace"
$genBase = [IO.Path]::GetFileNameWithoutExtension($GenTrace)
$traceG = Join-Path $Here $GenTrace
$genLog = Join-Path $Here $(if ($GenOnly) { "calib_$genBase.jsonl" } else { 'calib_gen.jsonl' })
Remove-Item $genLog -ErrorAction SilentlyContinue
$p = Start-Traced $traceG $genBase
$nPrompt = 0; $nGen = 0; $nDraft = 0; $nAcc = 0; $t0 = Get-Date; $i = 0
try {
    foreach ($q in $prompts) {
        $i++
        $r = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = $q.text }); max_tokens = $GenTokens
                                                 temperature = 0.7; seed = $(if ($GenOnly) { 1000 + $i } else { $i }); cache_prompt = $false }
        $t = $r.timings
        $nPrompt += [int]$t.prompt_n; $nGen += [int]$t.predicted_n
        if ($t.draft_n) { $nDraft += [int]$t.draft_n; $nAcc += [int]$t.draft_n_accepted }
        $m = $r.choices[0].message
        [pscustomobject]@{ i = $i; kind = $q.kind; prompt_n = $t.prompt_n; predicted_n = $t.predicted_n
                           tok_s = $t.predicted_per_second; reasoning = $m.reasoning_content; content = $m.content } |
            ConvertTo-Json -Compress -Depth 4 | Add-Content -Path $genLog -Encoding UTF8
        $el = ((Get-Date) - $t0).TotalSeconds
        Write-Host ("   {0,2}/{1} {2,-10} {3,4} tok  {4,6:N1} tok/s   ETA {5:N0} s" -f $i, $prompts.Count, $q.kind, $t.predicted_n, $t.predicted_per_second, ($el / $i * ($prompts.Count - $i)))
    }
} finally { Stop-Traced $p }
$summary.gen_prompt_tokens = $nPrompt
$summary.gen_tokens = $nGen
$summary.gen_mtp_acceptance = $(if ($nDraft) { [math]::Round(100.0 * $nAcc / $nDraft, 1) } else { $null })
$summary.gen_seconds = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
$summary.trace_gen_bytes = (Get-Item $traceG).Length
$summary.total_minutes = [math]::Round(((Get-Date) - $tAll).TotalMinutes, 1)
$summary.mtp_on_host = [bool]$MtpOnHost; $summary.mtp_shared = [bool]$MtpShared
$summary | ConvertTo-Json | Set-Content -Path (Join-Path $Here $(if ($GenOnly) { "calib_summary_$genBase.json" } else { 'calib_summary.json' })) -Encoding UTF8

Say "done in $($summary.total_minutes) min"
if (-not $GenOnly) { Write-Host ("   corpus: {0} prefill tokens, trace {1:N1} MB" -f $summary.corpus_prompt_tokens, ($summary.trace_corpus_bytes / 1e6)) }
Write-Host ("   gen   : {0} prompt + {1} generated tokens, MTP acceptance {2}%, trace {3:N1} MB" -f $nPrompt, $nGen, $summary.gen_mtp_acceptance, ($summary.trace_gen_bytes / 1e6))
Write-Host "   next  : tell Claude it finished (or run: python calibrate_en.py)"
