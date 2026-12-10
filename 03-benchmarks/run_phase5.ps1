# =============================================================================
# run_phase5.ps1 - Phase 5: v3 prose calibration builds, multi-genre quality harness, like-for-like v0.8.2.2, ctx 16384
#
#   cd C:\hackpapers\llamAmpere-bench\prune_en
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\run_phase5.ps1                         # build + quality + speed  (~75-90 min)
#   .\run_phase5.ps1 -Stages quality         # only the quality matrix (then quality_report.txt)
#   .\run_phase5.ps1 -Stages speed           # only the like-for-like speed / ctx 16384 runs
#
# Close Edge / ChatGPT / Electron apps first.
#
# build   : prunes K108-v3 and K112-v3 from expert_stats_v3.json with -Py (skips files that already exist).
# quality : for each -QualityConfigs entry "label|model|top-k|tasks" starts the server (pruned: v0.8.1.2 -ngl 99
#           --fit off; unpruned: Phase 1 mode), MTP off, ctx 8192, and runs quality_harness.py:
#             tf   = teacher-forced next-token distributions on heldout_passages.json (about 5.4K tokens)
#             copy = verbatim-copy test (copy_test.json, character error rate)
#             eval = the 40 held-out items (outputs\eval_<label>.jsonl)
#           then quality_harness.py --report -> quality_report.txt (KLD / top-1 / PPL vs unpruned, CER, eval, McNemar).
# speed   : identical flags on both servers (-ngl 99 --fit off -fitt 500): K108 and K112 (v3 builds if present),
#           Top-8 MTP off and Top-8 MTP depth 2 / PIPESTOP 0.95, ctx 8192; plus K108 at ctx 16384.
# Output  : phase5_results.txt, quality_report.txt, quality\*.json, phase5_speed.json, logs\p5_*
# =============================================================================
param(
    [string[]]$Stages = @('build', 'quality', 'speed'),
    [string[]]$QualityConfigs = @(
        'unpruned|unpruned|8|tf,copy',          # reference distribution (its 40-item eval already exists: 40/40)
        'K108-v2|K108-v2|8|tf,copy',            # eval exists (37/40)
        'K112-v2|K112-v2|8|tf,copy',            # eval exists (36/40)
        'K108-v3|K108-v3|8|tf,copy,eval',
        'K112-v3|K112-v3|8|tf,copy,eval',
        'K108-v3_top6|K108-v3|6|tf,copy,eval',
        'K108-v2_top6|K108-v2|6|tf,copy,eval'
    ),
    [int[]]   $SpeedCtxs = @(8192),
    [int]     $LongCtx   = 16384,
    [int]     $FitTarget = 500,
    [int]     $SpeedTokens = 256,
    [string]  $Py   = 'C:\hackpapers\Video Projects\tools\windows-production\venv\Scripts\python.exe',
    [int]     $Port = 8094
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
if (-not (Test-Path $Py)) { throw "Python not found at $Py (pass -Py <path to python.exe>)" }
function Say($m) { Write-Host "== $m" -ForegroundColor Cyan }
function Model-File([string]$label) {
    if ($label -eq 'unpruned') { return $Unpruned }
    return (Join-Path $Root ("models\Qwen4-35B-A3B-ATX-EN-Only-{0}.gguf" -f $label))
}
function Server-Exe([string]$tag) {
    $e = Get-ChildItem -Recurse -Filter 'llama-server.exe' (Join-Path $Root "bin\$tag") -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($e) { return $e.FullName } else { return $null }
}
$gpu  = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join '; '
$idle = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
Write-Host "   GPU: $gpu, $idle MiB in use before the runs"
if ($idle -gt 700) { Write-Host "   WARNING: $idle MiB of VRAM already in use - close more apps (K112 + MTP needs it)" -ForegroundColor Yellow }

# ----------------------------------------------------------------------------- stage: build
if ($Stages -contains 'build') {
    $stats = Join-Path $Here 'expert_stats_v3.json'
    if (-not (Test-Path $stats)) { throw 'expert_stats_v3.json not found - ask Claude to build the v3 statistics from trace_gen_prose.bin first' }
    foreach ($k in 108, 112) {
        if (Test-Path (Model-File "K$k-v3")) { Write-Host "   have K$k-v3"; continue }
        Say "building K$k-v3 (prune_gguf.py, about 1.5 min)"
        & $Py (Join-Path $Here 'prune_gguf.py') --k $k --stats $stats --name 'Qwen4-35B-A3B-ATX-EN-Only-K{k}-v3.gguf'
        if ($LASTEXITCODE) { throw "prune_gguf.py failed for K$k-v3" }
    }
}

# ----------------------------------------------------------------------------- helpers
function Post-Json([string]$path, $body, [int]$timeout = 1800) {
    $json = $body | ConvertTo-Json -Depth 8 -Compress
    $r = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$Port$path" -ContentType 'application/json; charset=utf-8' `
                           -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec $timeout
    return ([Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json)
}
function Log-Text($srv) { ((Get-Content $srv.Err -ErrorAction SilentlyContinue) + (Get-Content $srv.Out -ErrorAction SilentlyContinue)) -join "`n" }

# o: Model, Server, Ctx, TopK, Mtp, Depth, PipeStop, Tag
function Start-Server([hashtable]$o) {
    $exe = Server-Exe $o.Server
    if (-not $exe) { throw "llama-server.exe for $($o.Server) not found under $Root\bin\$($o.Server)" }
    $file = Model-File $o.Model
    if (-not (Test-Path $file)) { throw "model file not found: $file" }
    $a = @('-m', $file, '--ple', $Ple, '--host', '127.0.0.1', '--port', "$Port", '-c', "$($o.Ctx)", '-np', '1', '-fa', 'on',
           '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4')
    if ($o.Model -eq 'unpruned') { $a += @('--cpu-moe', '--moe-cache', 'auto') }
    else                         { $a += @('-ngl', '99', '--fit', 'off', '-fitt', "$FitTarget") }
    if (-not $o.Mtp) { $a += @('--spec-type', 'none') }
    elseif ($o.Depth) { $a += @('--spec-draft-n-max', "$($o.Depth)", '--spec-draft-n-min-adaptive', "$([math]::Max(1, $o.Depth - 1))") }
    if ($o.TopK -and $o.TopK -ne 8) { $a += @('--override-kv', "qwen4exp.expert_used_count=int:$($o.TopK)") }
    $argLine = ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $out = Join-Path $Logs "p5_$($o.Tag).out.log"; $err = Join-Path $Logs "p5_$($o.Tag).err.log"
    $envs = @{}
    if ($o.Mtp -and $o.Depth)    { $envs['LLAMA_Q4S_PIPESTOP_NMAX'] = "$($o.Depth)" }
    if ($o.Mtp -and $o.PipeStop) { $envs['LLAMA_Q4S_PIPESTOP'] = "$($o.PipeStop)" }
    Set-Content -Path (Join-Path $Logs "p5_$($o.Tag).cmd.txt") -Value ((($envs.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ') + " $exe $argLine")
    foreach ($k in $envs.Keys) { Set-Item -Path "Env:\$k" -Value $envs[$k] }
    try {
        $p = Start-Process -FilePath $exe -ArgumentList $argLine -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
    } finally { foreach ($k in $envs.Keys) { Remove-Item -Path "Env:\$k" -ErrorAction SilentlyContinue } }
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Milliseconds 500
        if ($p.HasExited) { throw "server exited during load: $(((Get-Content $err -Tail 8) -join ' | '))" }
        try { if ((Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5).StatusCode -eq 200) { break } } catch { }
        if (((Get-Date) - $t0).TotalSeconds -gt 900) { Stop-Process -Id $p.Id -Force; throw 'server did not become ready in 15 min' }
    }
    $srv = @{ Proc = $p; Err = $err; Out = $out }
    $log = Log-Text $srv
    $srv.Resident = -not [bool]($log -match 'load_moe_arena|MoE cache auto-size|EXPERTS NOT PINNED|host experts \d+ MiB|n_cpu_moe\s*=\s*[1-9]')
    $srv.FitLine  = $(if ($log -match 'needs (\d+ MiB at ctx \d+ \[[^\]]*\][^)]*)') { $Matches[1] } else { '' })
    $srv.CtxUsed  = $(if ($log -match 'n_ctx(?:_slot)?\s*=\s*(\d+)') { [int]$Matches[1] } else { $null })
    if ($o.Model -ne 'unpruned' -and -not $srv.Resident) {
        Write-Host "   WARNING: $($o.Model) is NOT fully on the GPU - results are not resident numbers" -ForegroundColor Yellow
    }
    return $srv
}
function Stop-Server($srv) { if ($srv -and $srv.Proc) { Stop-Process -Id $srv.Proc.Id -Force -ErrorAction SilentlyContinue; $srv.Proc.WaitForExit() } }
function Start-Sampler([string]$file) {
    Start-Job -ArgumentList $file -ScriptBlock {
        param($file)
        while ($true) {
            Add-Content -Path $file -Value ((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
            Start-Sleep -Milliseconds 300
        }
    }
}

# ----------------------------------------------------------------------------- speed prompts (same 6 as Phases 3-4)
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
function Build-Prompt {
    $n = 20
    while ($true) {
        $content = $intro + "`n`n" + (($codeLines | Select-Object -First $n) -join "`n") + "`n" + $task
        $tpl = Post-Json '/apply-template' @{ messages = @(@{ role = 'user'; content = $content }) }
        $cnt = @((Post-Json '/tokenize' @{ content = $tpl.prompt }).tokens).Count
        if ($cnt -ge 512 -or $n -ge $codeLines.Count) { return $content }
        $n += 2
    }
}
$speedPrompts = @(
    $null,
    'Explain how a hash map handles collisions, comparing separate chaining and open addressing, with a short Python example of each.',
    'Write a Python function that validates an email address with a regular expression and explain the pattern piece by piece.',
    'Summarize the causes and consequences of the 2008 financial crisis in plain English for a general audience.',
    'Write a C++ class for a fixed-size ring buffer with push, pop and size methods, and explain its time complexity.',
    'A farmer has 120 metres of fencing to enclose a rectangular field along a straight river; no fence is needed on the river side. What dimensions maximize the area? Explain step by step.'
)
function Measure-Speed([bool]$mtp) {
    if (-not $speedPrompts[0]) { $speedPrompts[0] = Build-Prompt }
    $null = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = 'Say hello.' }); max_tokens = 16 }
    $n = 0; $ms = 0.0; $pn = 0; $pms = 0.0; $dr = 0; $ac = 0; $per = @()
    foreach ($q in $speedPrompts) {
        $r = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = $q }); max_tokens = $SpeedTokens
                                                 temperature = 0.6; seed = 42; cache_prompt = $false }
        $t = $r.timings
        $n += [int]$t.predicted_n; $ms += [double]$t.predicted_ms; $pn += [int]$t.prompt_n; $pms += [double]$t.prompt_ms
        if ($mtp -and $t.draft_n) { $dr += [int]$t.draft_n; $ac += [int]$t.draft_n_accepted }
        $per += [math]::Round([double]$t.predicted_per_second, 1)
    }
    return [ordered]@{ decode = [math]::Round($n / ($ms / 1000.0), 2); prefill = [math]::Round($pn / ($pms / 1000.0), 1)
                       accept = $(if ($dr) { [math]::Round(100.0 * $ac / $dr, 1) } else { $null }); per_prompt = ($per -join '/') }
}

Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Root*" } | Stop-Process -Force
$tStart = Get-Date
$report = New-Object System.Collections.Generic.List[string]
$report.Add('Phase 5 - v3 prose calibration, multi-genre quality harness, like-for-like v0.8.2.2, ctx 16384')
$report.Add("date     : $(Get-Date -Format 'yyyy-MM-dd HH:mm') | $gpu | idle GPU memory before the runs: $idle MiB")
$report.Add('')

# ----------------------------------------------------------------------------- stage: quality
if ($Stages -contains 'quality') {
    $i = 0
    foreach ($cfgLine in $QualityConfigs) {
        $i++
        $parts = $cfgLine.Split('|'); $label = $parts[0]; $model = $parts[1]; $topk = [int]$parts[2]; $tasks = $parts[3].Split(',')
        if (-not (Test-Path (Model-File $model))) { Write-Host "   skipping $label - $(Model-File $model) not found" -ForegroundColor Yellow; continue }
        Say ("quality {0}/{1}: {2}  (model {3}, Top-{4}, tasks {5})" -f $i, $QualityConfigs.Count, $label, $model, $topk, ($tasks -join '+'))
        $srv = $null
        try {
            $srv = Start-Server @{ Model = $model; Server = 'v0.8.1.2'; Ctx = 8192; TopK = $topk; Mtp = $false; Tag = "quality_$label" }
            $hargs = @((Join-Path $Here 'quality_harness.py'), '--port', "$Port", '--label', $label)
            foreach ($t in $tasks) { $hargs += "--$($t.Trim())" }
            & $Py @hargs
            if ($LASTEXITCODE) { throw "quality_harness.py exited with $LASTEXITCODE" }
        } catch {
            Write-Host "   FAILED: $($_.Exception.Message)" -ForegroundColor Red
        } finally { Stop-Server $srv }
    }
    Say 'quality report'
    $q = @(& $Py (Join-Path $Here 'quality_harness.py') --report | ForEach-Object { "$_" })
    foreach ($l in $q) { $report.Add($l) }
    $report.Add('')
}

# ----------------------------------------------------------------------------- stage: speed
if ($Stages -contains 'speed') {
    $k108 = $(if (Test-Path (Model-File 'K108-v3')) { 'K108-v3' } else { 'K108-v2' })
    $k112 = $(if (Test-Path (Model-File 'K112-v3')) { 'K112-v3' } else { 'K112-v2' })
    $cfgs = @(@{ TopK = 8; Mtp = $false }, @{ TopK = 8; Mtp = $true; Depth = 2; PipeStop = '0.95' })
    $runs = @()
    foreach ($m in @($k108, $k112)) { foreach ($s in @('v0.8.2.2', 'v0.8.1.2')) { foreach ($ctx in $SpeedCtxs) { foreach ($c in $cfgs) { $runs += ,@($m, $s, $ctx, $c) } } } }
    foreach ($s in @('v0.8.2.2', 'v0.8.1.2')) { foreach ($c in $cfgs) { $runs += ,@($k108, $s, $LongCtx, $c) } }
    $rows = @(); $i = 0
    foreach ($r in $runs) {
        $i++
        $m = $r[0]; $s = $r[1]; $ctx = $r[2]; $c = $r[3]
        $cname = $(if ($c.Mtp) { "top$($c.TopK)_d$($c.Depth)_ps$($c.PipeStop)" } else { "top$($c.TopK)_mtp0" })
        $tag = "speed_{0}_{1}_c{2}_{3}" -f $m, $s, $ctx, $cname
        Say ("speed {0}/{1}: {2}  {3} (-ngl 99 --fit off)  ctx {4}  {5}" -f $i, $runs.Count, $m, $s, $ctx, $cname)
        $sample = Join-Path $Logs "p5_sample_$tag.csv"; Remove-Item $sample -ErrorAction SilentlyContinue
        $job = Start-Sampler $sample
        $row = [ordered]@{ model = $m; server = $s; ctx = $ctx; config = $cname; status = 'ok' }
        $srv = $null
        try {
            $srv = Start-Server (@{ Model = $m; Server = $s; Ctx = $ctx; Tag = $tag } + $c)
            $row.resident = $srv.Resident; $row.ctx_used = $srv.CtxUsed; $row.fit = $srv.FitLine
            $res = Measure-Speed $c.Mtp
            foreach ($k in $res.Keys) { $row[$k] = $res[$k] }
            Write-Host ("   resident {0}  decode {1} tok/s  prefill {2}  accept {3}%  ctx used {4}" -f $srv.Resident, $res.decode, $res.prefill, $res.accept, $srv.CtxUsed)
        } catch {
            $row.status = "FAILED: $($_.Exception.Message)"; Write-Host "   $($row.status)" -ForegroundColor Red
        } finally {
            Stop-Server $srv
            Stop-Job $job; Remove-Job $job -Force
            $smp = @(Get-Content $sample -ErrorAction SilentlyContinue | Where-Object { $_ -match '^\d+$' } | ForEach-Object { [int]$_ })
            if ($smp.Count) { $row.peak_vram = ($smp | Measure-Object -Maximum).Maximum }
        }
        $rows += [pscustomobject]$row
    }
    $rows | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $Here 'phase5_speed.json') -Encoding UTF8
    $fmt = "{0,-8} {1,-9} {2,6} {3,-20} {4,8} {5,10} {6,8} {7,7} {8,9} {9,8}  {10}"
    $report.Add('SPEED: identical flags on both servers (-ngl 99 --fit off -fitt ' + $FitTarget + '), 6 prompts x ' + $SpeedTokens + ' tokens')
    $report.Add(('-' * 120))
    $report.Add(($fmt -f 'model', 'server', 'ctx', 'config', 'resident', 'decode t/s', 'prefill', 'accept%', 'peakVRAM', 'ctx used', 'fit line / status'))
    foreach ($r in $rows) {
        $report.Add(($fmt -f $r.model, $r.server, $r.ctx, $r.config, $r.resident, $(if ($r.decode) { $r.decode } else { '-' }), $(if ($r.prefill) { $r.prefill } else { '-' }),
                     $(if ($r.accept -ne $null) { $r.accept } else { '-' }), $(if ($r.peak_vram) { $r.peak_vram } else { '-' }), $(if ($r.ctx_used) { $r.ctx_used } else { '-' }),
                     $(if ($r.status -ne 'ok') { $r.status } else { $r.fit })))
    }
    $report.Add('')
}

$report.Add(("total time {0:N1} min" -f ((Get-Date) - $tStart).TotalMinutes))
$report | Set-Content -Path (Join-Path $Here 'phase5_results.txt') -Encoding UTF8
Say 'done - phase5_results.txt'
$report | ForEach-Object { Write-Host $_ }
