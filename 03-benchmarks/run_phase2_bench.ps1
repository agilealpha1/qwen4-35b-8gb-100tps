# =============================================================================
# run_phase2_bench.ps1 - Phase 2: English-only pruned Qwen4-35B-A3B, 100% resident in 8 GB VRAM
#
#   cd C:\hackpapers\llamAmpere-bench\prune_en
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\run_phase2_bench.ps1                                   # all pruned models found in ..\models
#   .\run_phase2_bench.ps1 -Models K128 -Ctxs 8192           # one model, one context
#   .\run_phase2_bench.ps1 -SkipUnprunedQuality              # skip the unpruned before/after reference
#
# Close Edge / ChatGPT / Electron apps first: the K=128 build needs the desktop's idle VRAM.
#
# 1. Checks once (verbose log) that --override-kv really changes the experts per token and that the
#    pruned file loads with K_keep experts.
# 2. For each model x context x Top-K (8/6/4) x MTP (off/on): llama-server with every weight on the GPU
#    (-ngl 99 --fit off, no --cpu-moe), the exact Phase 1 523-token TTLCache prompt, 256 generated
#    tokens, -Reps runs (median). Peak VRAM from nvidia-smi; any host-expert / MoE-cache line in the log
#    marks the run as NOT fully resident.
# 3. Quality: three greedy prompts (TTLCache review, an English reasoning puzzle with a known answer,
#    a Python task) on each pruned model and on the unpruned Phase 1 setup.
# Output: phase2_results.txt (+ phase2_runs.json, outputs\p2_*.txt, outputs\quality_*.txt, logs\p2_*)
# =============================================================================
param(
    [string[]]$Models = @('K96', 'K128', 'K64'),
    [int[]]   $Ctxs   = @(8192, 32768),
    [int[]]   $TopKs  = @(8, 6, 4),
    [int]     $Reps   = 3,
    [int]     $PromptTokens = 512,
    [int]     $GenTokens = 256,
    [double]  $Temperature = 0.6,
    [int]     $QualityTokens = 1536,
    [switch]  $SkipQuality,
    [switch]  $SkipUnprunedQuality,
    [int]     $Port = 8091
)
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
Set-Location $PSScriptRoot
$Here = $PSScriptRoot
$Root = Split-Path $Here -Parent
$Logs = Join-Path $Here 'logs'; $OutDir = Join-Path $Here 'outputs'
foreach ($d in $Logs, $OutDir) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

$Ple      = Join-Path $Root 'models\qwen4_ple_iq4_nl.gguf'
$Unpruned = Join-Path $Root 'models\Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf'
$server = Get-ChildItem -Recurse -Filter 'llama-server.exe' (Join-Path $Root 'bin') -ErrorAction SilentlyContinue |
          Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $server) { throw "llama-server.exe not found under $Root\bin" }
$server = $server.FullName
function Say($m) { Write-Host "== $m" -ForegroundColor Cyan }

$modelFiles = [ordered]@{}
foreach ($m in $Models) {
    $f = Join-Path $Root ("models\Qwen4-35B-A3B-ATX-EN-Only-{0}.gguf" -f $m)
    if (Test-Path $f) { $modelFiles[$m] = $f } else { Write-Host "   skipping $m - $f not found" -ForegroundColor Yellow }
}
if ($modelFiles.Count -eq 0) { throw 'no pruned models found - run prune_gguf.py first' }

function Gpu-Used { [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()) }
$gpu  = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join '; '
$idle = Gpu-Used
Say "server: $server"
Write-Host "   GPU: $gpu, $idle MiB in use before the runs"
if ($idle -gt 900 -and $modelFiles.Contains('K128')) {
    Write-Host "   WARNING: $idle MiB already in use - K128 probably needs Edge/ChatGPT/Electron apps closed" -ForegroundColor Yellow
}

# ----------------------------------------------------------------------------- helpers
function Post-Json([string]$path, $body, [int]$timeout = 1800) {
    $json = $body | ConvertTo-Json -Depth 8 -Compress
    $r = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$Port$path" -ContentType 'application/json; charset=utf-8' `
                           -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec $timeout
    return ([Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json)
}
function Log-Text($srv) { ((Get-Content $srv.Err -ErrorAction SilentlyContinue) + (Get-Content $srv.Out -ErrorAction SilentlyContinue)) -join "`n" }

function Start-Server([string]$model, [int]$ctx, [int]$k, [bool]$mtp, [string]$tag, [switch]$Lv, [switch]$Phase1) {
    $a = @('-m', $model, '--ple', $Ple, '--host', '127.0.0.1', '--port', "$Port", '-c', "$ctx", '-np', '1', '-fa', 'on',
           '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4')
    if ($Phase1) { $a += @('--cpu-moe', '--moe-cache', 'auto') }          # unpruned reference: Phase 1 small-card mode
    else         { $a += @('-ngl', '99', '--fit', 'off') }               # pruned: every weight on the GPU
    if (-not $mtp)          { $a += @('--spec-type', 'none') }
    if ($k -gt 0 -and $k -ne 8) { $a += @('--override-kv', "qwen4exp.expert_used_count=int:$k") }
    if ($Lv)                { $a += @('-lv', '4') }
    $argLine = ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $out = Join-Path $Logs "p2_$tag.out.log"; $err = Join-Path $Logs "p2_$tag.err.log"
    Set-Content -Path (Join-Path $Logs "p2_$tag.cmd.txt") -Value "$server $argLine"
    $p = Start-Process -FilePath $server -ArgumentList $argLine -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Milliseconds 500
        if ($p.HasExited) { return @{ Proc = $null; Err = $err; Out = $out } }
        try { if ((Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5).StatusCode -eq 200) { break } } catch { }
        if (((Get-Date) - $t0).TotalSeconds -gt 900) { Stop-Process -Id $p.Id -Force; throw 'server did not become ready in 15 min' }
    }
    return @{ Proc = $p; Err = $err; Out = $out; LoadSec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1) }
}
function Stop-Server($srv) { if ($srv -and $srv.Proc) { Stop-Process -Id $srv.Proc.Id -Force -ErrorAction SilentlyContinue; $srv.Proc.WaitForExit() } }

function Start-Sampler([string]$file) {
    Start-Job -ArgumentList $file -ScriptBlock {
        param($file)
        while ($true) {
            $v = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()
            Add-Content -Path $file -Value $v
            Start-Sleep -Milliseconds 300
        }
    }
}
function Median([double[]]$x) { $s = @($x | Sort-Object); $n = $s.Count; if ($n -eq 0) { return [double]::NaN }; if ($n % 2) { $s[[int][math]::Floor($n/2)] } else { ($s[$n/2-1] + $s[$n/2]) / 2 } }

# ----------------------------------------------------------------------------- the exact Phase 1 prompt (copied from run_baseline.ps1)
$intro = @'
You are reviewing code for a small team. Read the short design note and the Python module below, then answer.

Design note: the service caches the results of slow database lookups in memory. Entries expire after a fixed time to live, the cache has a maximum size, and when it is full the least recently used entry is evicted. Several worker threads share one cache, so every public method must be thread safe. The team also wants simple statistics: hits, misses and evictions, so they can tune the size limit in production.
'@
$codeLines = @(
    'import threading', 'import time', 'from collections import OrderedDict', '', '',
    'class TTLCache:', '    """Thread-safe LRU cache with a per-entry time to live."""', '',
    '    def __init__(self, max_size=1024, ttl=60.0, clock=time.monotonic):',
    '        self.max_size = max_size', '        self.ttl = ttl', '        self.clock = clock',
    '        self._data = OrderedDict()', '        self._lock = threading.Lock()',
    '        self.hits = self.misses = self.evictions = 0', '',
    '    def get(self, key, default=None):', '        with self._lock:', '            item = self._data.get(key)',
    '            if item is None:', '                self.misses += 1', '                return default',
    '            value, expires = item', '            if expires < self.clock():', '                del self._data[key]',
    '                self.misses += 1', '                return default', '            self.hits += 1', '            return value', '',
    '    def put(self, key, value):', '        with self._lock:', '            if key in self._data:',
    '                self._data.move_to_end(key)', '            self._data[key] = (value, self.clock() + self.ttl)',
    '            while len(self._data) > self.max_size:', '                self._data.popitem(last=True)',
    '                self.evictions += 1', '',
    '    def get_or_load(self, key, loader):', '        value = self.get(key)', '        if value is None:',
    '            value = loader(key)', '            self.put(key, value)', '        return value', '',
    '    def stats(self):', '        total = self.hits + self.misses',
    '        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions,',
    '                "hit_rate": self.hits / total if total else 0.0}', '', '',
    'def purge_expired(cache):', '    now = cache.clock()', '    for key, (value, expires) in list(cache._data.items()):',
    '        if expires < now:', '            del cache._data[key]', '', '',
    'class SlowRepository:', '    def __init__(self, delay=0.05):', '        self.delay = delay', '        self.calls = 0', '',
    '    def load_user(self, user_id):', '        self.calls += 1', '        time.sleep(self.delay)',
    '        return {"id": user_id, "name": f"user-{user_id}"}', '', '',
    'def main():', '    repo = SlowRepository()', '    cache = TTLCache(max_size=3, ttl=0.5)',
    '    for user_id in [1, 2, 3, 1, 4, 1, 2, 5, 1]:', '        cache.get_or_load(user_id, repo.load_user)',
    '    time.sleep(0.6)', '    purge_expired(cache)', '    print(cache.stats(), "repository calls:", repo.calls)', '', '',
    'if __name__ == "__main__":', '    main()'
)
$task = @'

Questions:
1. Explain in plain English what this module does and how the TTL and LRU policies interact.
2. Find every bug or thread-safety problem (there are at least three) and explain why each one is wrong.
3. Write a corrected version of the class and two pytest tests that would have caught the bugs.
'@
$prompt = $null; $promptN = 0
function Build-Prompt {
    $n = 20
    while ($true) {
        $content = $intro + "`n`n" + (($codeLines | Select-Object -First $n) -join "`n") + "`n" + $task
        $tpl = Post-Json '/apply-template' @{ messages = @(@{ role = 'user'; content = $content }) }
        $cnt = @((Post-Json '/tokenize' @{ content = $tpl.prompt }).tokens).Count
        if ($cnt -ge $PromptTokens -or $n -ge $codeLines.Count) { return @($content, $cnt) }
        $n += 2
    }
}

# ----------------------------------------------------------------------------- quality prompts (greedy)
$quality = [ordered]@{
    ttlcache  = $null   # filled with the Phase 1 prompt
    reasoning = 'Alice is twice as old as Bob was when Alice was as old as Bob is now. Alice is 24 years old. How old is Bob? Solve it step by step and end with a line of the form "Answer: <number>".'
    python    = 'Write a Python function longest_palindrome(s: str) -> str that returns the longest palindromic substring of s in O(n^2) time or better. Explain the algorithm briefly and include three assert statements that test it, including an empty string.'
}
function Run-Quality([string]$label) {
    $res = [ordered]@{}
    foreach ($q in $quality.Keys) {
        $text = $quality[$q]; if ($q -eq 'ttlcache') { $text = $prompt }
        $r = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = $text }); max_tokens = $QualityTokens
                                                 temperature = 0; seed = 1; cache_prompt = $false }
        $m = $r.choices[0].message
        $body = "--- reasoning ---`n$($m.reasoning_content)`n--- answer ---`n$($m.content)"
        Set-Content -Path (Join-Path $OutDir "quality_${label}_$q.txt") -Value $body -Encoding UTF8
        $ok = $null
        if ($q -eq 'reasoning') { $ok = [bool]("$($m.content)" -match 'Answer:[^\n]*\b18\b') }
        $res[$q] = [ordered]@{ tokens = $r.timings.predicted_n; finish = $r.choices[0].finish_reason; correct = $ok
                               excerpt = (("$($m.content)" -replace '\s+', ' ').Trim()) }
        Write-Host ("   quality {0,-10} {1,5} tokens  finish={2}{3}" -f $q, $r.timings.predicted_n, $r.choices[0].finish_reason,
                    $(if ($ok -ne $null) { "  correct=$ok" } else { '' }))
    }
    return $res
}

Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Root*" } | Stop-Process -Force
$rows = @(); $runs = @(); $qual = [ordered]@{}; $checks = [ordered]@{}
$tStart = Get-Date

# ----------------------------------------------------------------------------- 1. load + override check (verbose, no timing)
foreach ($name in $modelFiles.Keys) {
    Say "check ${name}: loads fully on the GPU, and --override-kv changes the experts per token"
    $srv = Start-Server $modelFiles[$name] $Ctxs[0] 4 $false "check_$name" -Lv
    $log = Log-Text $srv
    $c = [ordered]@{ loaded = [bool]$srv.Proc }
    $c.n_expert      = $(if ($log -match 'n_expert\s*=\s*(\d+)') { [int]$Matches[1] } else { $null })
    $c.n_expert_used = $(if ($log -match 'n_expert_used\s*=\s*(\d+)') { [int]$Matches[1] } else { $null })
    $c.override_line = [bool]($log -match 'metadata override.*expert_used_count')
    $c.host_experts  = [bool]($log -match 'load_moe_arena|MoE cache auto-size')
    if ($srv.Proc) {
        if (-not $prompt) { $pp = Build-Prompt; $prompt = $pp[0]; $promptN = $pp[1]; Write-Host "   prompt: $promptN tokens (Phase 1: 523)" }
    } else {
        $c.error = ((($log -split "`n") | Select-Object -Last 15) -join "`n")
    }
    Stop-Server $srv
    $checks[$name] = $c
    Write-Host ("   loaded={0}  n_expert={1}  n_expert_used={2} (asked 4)  override logged={3}  host experts={4}" -f
                $c.loaded, $c.n_expert, $c.n_expert_used, $c.override_line, $c.host_experts)
    if (-not $c.loaded) { Write-Host "   $name did not load at ctx $($Ctxs[0]):`n$($c.error)" -ForegroundColor Red }
}
if (-not $prompt) { throw 'no pruned model loaded - see logs\p2_check_*.err.log' }

# ----------------------------------------------------------------------------- 2. unpruned quality reference (Phase 1 mode)
if (-not $SkipQuality -and -not $SkipUnprunedQuality) {
    Say 'quality reference: unpruned model, Phase 1 mode (--cpu-moe), Top-8, MTP off'
    $srv = Start-Server $Unpruned 8192 8 $false 'quality_unpruned' -Phase1
    if ($srv.Proc) { try { $qual['unpruned'] = Run-Quality 'unpruned' } finally { Stop-Server $srv } }
    else { Write-Host '   unpruned server did not start - skipping the reference' -ForegroundColor Yellow }
}

# ----------------------------------------------------------------------------- 3. benchmark matrix
foreach ($name in $modelFiles.Keys) {
    if (-not $checks[$name].loaded) { continue }
    foreach ($ctx in $Ctxs) {
        foreach ($k in $TopKs) {
            foreach ($mtp in @($false, $true)) {
                $id = "{0}_c{1}_k{2}_mtp{3}" -f $name, $ctx, $k, [int]$mtp
                Say "$id"
                $sample = Join-Path $Logs "p2_sample_$id.csv"; Remove-Item $sample -ErrorAction SilentlyContinue
                $job = Start-Sampler $sample
                $row = [ordered]@{ Model = $name; Ctx = $ctx; TopK = $k; Mtp = $mtp; Status = 'ok' }
                $srv = $null
                try {
                    $srv = Start-Server $modelFiles[$name] $ctx $k $mtp $id
                    if (-not $srv.Proc) { throw "server exited during load: $(((Log-Text $srv) -split "`n" | Select-Object -Last 6) -join ' | ')" }
                    $log = Log-Text $srv
                    $row.Resident = [bool]($log -match 'keeping routed experts on GPU') -and -not [bool]($log -match 'load_moe_arena|MoE cache auto-size')
                    $row.LoadSec = $srv.LoadSec
                    $body = @{ messages = @(@{ role = 'user'; content = $prompt }); max_tokens = $GenTokens; temperature = $Temperature
                               seed = 42; cache_prompt = $false; stream = $false }
                    $null = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = 'Say hello.' }); max_tokens = 16 }
                    $pp = @(); $tg = @(); $acc = @(); $text = ''
                    for ($i = 1; $i -le $Reps; $i++) {
                        $r = Post-Json '/v1/chat/completions' $body
                        $t = $r.timings
                        $pp += [double]$t.prompt_per_second; $tg += [double]$t.predicted_per_second
                        if ($mtp -and $t.draft_n) { $acc += 100.0 * [double]$t.draft_n_accepted / [double]$t.draft_n }
                        $m = $r.choices[0].message
                        $text = "--- reasoning ---`n$($m.reasoning_content)`n--- answer ---`n$($m.content)"
                        $runs += [pscustomobject]@{ id = $id; rep = $i; timings = $t }
                        Write-Host ("   rep {0}: prefill {1,8:N1}  decode {2,7:N2} tok/s{3}" -f $i, $t.prompt_per_second, $t.predicted_per_second,
                                    $(if ($mtp -and $t.draft_n) { "  MTP accept {0:N1}%" -f (100.0 * $t.draft_n_accepted / $t.draft_n) } else { '' }))
                    }
                    Set-Content -Path (Join-Path $OutDir "p2_$id.txt") -Value $text -Encoding UTF8
                    $row.Prefill = Median $pp; $row.Decode = Median $tg; $row.Accept = $(if ($acc.Count) { Median $acc } else { $null })
                    if (-not $SkipQuality -and $ctx -eq $Ctxs[0] -and $k -eq 8 -and -not $mtp -and -not $qual.Contains($name)) {
                        $qual[$name] = Run-Quality $name
                    }
                } catch {
                    $row.Status = "FAILED: $($_.Exception.Message)"
                    Write-Host "   $($row.Status)" -ForegroundColor Red
                } finally {
                    Stop-Server $srv
                    Stop-Job $job; Remove-Job $job -Force
                    $s = @(Get-Content $sample -ErrorAction SilentlyContinue | Where-Object { $_ -match '^\d+$' } | ForEach-Object { [int]$_ })
                    if ($s.Count) { $row.PeakVram = ($s | Measure-Object -Maximum).Maximum }
                }
                $rows += [pscustomobject]$row
            }
        }
    }
}

# ----------------------------------------------------------------------------- 4. report
$runs | ConvertTo-Json -Depth 8 | Set-Content -Path (Join-Path $Here 'phase2_runs.json') -Encoding UTF8
@{ checks = $checks; quality = $qual } | ConvertTo-Json -Depth 8 | Set-Content -Path (Join-Path $Here 'phase2_checks.json') -Encoding UTF8

$base = @{}
$bf = Join-Path $Root 'baseline_results.txt'
if (Test-Path $bf) {
    foreach ($l in Get-Content $bf) { if ($l -match '^(k0_mtp[01])\s+\S+\s+(on|off)\s+([\d.]+)\s+([\d.]+)\s+(\S+)') { $base[$Matches[1]] = @{ dec = [double]$Matches[4]; acc = $Matches[5] } } }
}
function F($v, $fmt) { if ($v -eq $null -or [double]::IsNaN([double]$v)) { '-' } else { $fmt -f $v } }

$L = New-Object System.Collections.Generic.List[string]
$L.Add('Phase 2 - English-only pruned Qwen4-35B-A3B (direct expert slicing, no re-quantization), 100% GPU')
$L.Add("date     : $(Get-Date -Format 'yyyy-MM-dd HH:mm')   server: $server")
$L.Add("hardware : $gpu | idle GPU memory before the runs: $idle MiB")
$L.Add("workload : $promptN-token TTLCache prompt (Phase 1), $GenTokens generated tokens, temperature $Temperature, seed 42, median of $Reps, prompt cache off")
$L.Add("flags    : -ngl 99 --fit off -np 1 -fa on -ctk sjkvarn4 -ctv sjkvarn4 --ple qwen4_ple_iq4_nl.gguf [--spec-type none] [--override-kv qwen4exp.expert_used_count=int:K]")
$L.Add('')
$L.Add('Load checks (verbose log, Top-4 override requested):')
foreach ($n in $checks.Keys) { $c = $checks[$n]; $L.Add(("  {0,-5} loaded={1} n_expert={2} n_expert_used={3} override-line={4} host-experts={5}" -f $n, $c.loaded, $c.n_expert, $c.n_expert_used, $c.override_line, $c.host_experts)) }
$L.Add('')
$hdr = "{0,-6} {1,6} {2,5} {3,4} {4,11} {5,10} {6,9} {7,12} {8,9}  {9}"
$L.Add(($hdr -f 'model', 'ctx', 'top-k', 'MTP', 'prefill t/s', 'decode t/s', 'accept %', 'peakVRAM MiB', 'resident', 'status'))
$L.Add(('-' * 104))
foreach ($r in $rows) {
    $L.Add(($hdr -f $r.Model, $r.Ctx, $r.TopK, $(if ($r.Mtp) { 'on' } else { 'off' }), (F $r.Prefill '{0:N1}'), (F $r.Decode '{0:N2}'),
            (F $r.Accept '{0:N1}'), (F $r.PeakVram '{0}'), $(if ($r.Resident -eq $null) { '-' } elseif ($r.Resident) { 'yes' } else { 'NO' }), $r.Status))
}

$L.Add('')
$L.Add('ROOFLINE / TIER SUMMARY  (decode tok/s, Top-8 unless noted; 1.9 GB of 4-bit weights per token for the CPU tiers)')
$L.Add(('-' * 104))
$L.Add(('{0,-58} {1,10}' -f '1 NVMe direct I/O stream + ASM AVX2 GEMV (projection)', '1.86'))
$L.Add(('{0,-58} {1,10}' -f '2 DDR5 20-thread ASM AVX2 GEMV (projection)', '33.37'))
$L.Add(('{0,-58} {1,10}' -f '3 llamAmpere unpruned, 8 GB GPU + RAM experts, MTP off', $(if ($base.k0_mtp0) { '{0:N2}' -f $base.k0_mtp0.dec } else { '-' })))
$L.Add(('{0,-58} {1,10}' -f '3 llamAmpere unpruned, 8 GB GPU + RAM experts, MTP on', $(if ($base.k0_mtp1) { '{0:N2}' -f $base.k0_mtp1.dec } else { '-' })))
foreach ($n in $modelFiles.Keys) {
    foreach ($mtp in @($false, $true)) {
        $r = $rows | Where-Object { $_.Model -eq $n -and $_.TopK -eq 8 -and $_.Mtp -eq $mtp -and $_.Decode } | Sort-Object Ctx | Select-Object -First 1
        $label = "4 English-only {0} 100% VRAM (ctx {1}), MTP {2}" -f $n, $(if ($r) { $r.Ctx } else { '-' }), $(if ($mtp) { 'on' } else { 'off' })
        $L.Add(('{0,-58} {1,10}' -f $label, $(if ($r) { '{0:N2}' -f $r.Decode } else { '-' })))
    }
}
$best = $rows | Where-Object { $_.Decode } | Sort-Object Decode -Descending | Select-Object -First 1
if ($best) { $L.Add(('{0,-58} {1,10}' -f ("5 fastest pruned config: {0} ctx {1} Top-{2} MTP {3}" -f $best.Model, $best.Ctx, $best.TopK, $(if ($best.Mtp) { 'on' } else { 'off' })), ('{0:N2}' -f $best.Decode))) }

if ($qual.Count) {
    $L.Add('')
    $L.Add("QUALITY (greedy, up to $QualityTokens tokens; full text in outputs\quality_<model>_<prompt>.txt)")
    $L.Add(('-' * 104))
    foreach ($n in $qual.Keys) {
        $q = $qual[$n]
        $L.Add(("{0,-9} reasoning correct (18): {1,-5} | tokens ttlcache {2} / reasoning {3} / python {4} | finish {5}/{6}/{7}" -f $n,
                $q.reasoning.correct, $q.ttlcache.tokens, $q.reasoning.tokens, $q.python.tokens, $q.ttlcache.finish, $q.reasoning.finish, $q.python.finish))
        foreach ($k in $q.Keys) { $e = $q[$k].excerpt; if ($e) { $L.Add(("    [{0}] {1}" -f $k, $e.Substring(0, [math]::Min(300, $e.Length)))) } }
    }
}
$L.Add('')
$L.Add(("total time {0:N1} min" -f ((Get-Date) - $tStart).TotalMinutes))
$L | Set-Content -Path (Join-Path $Here 'phase2_results.txt') -Encoding UTF8
Say 'done - phase2_results.txt'
$L | ForEach-Object { Write-Host $_ }
