# =============================================================================
# run_phase3.ps1 - Phase 3: quality vs K / calibration, MTP depth tuning, lossless seeded baseline
#
#   cd C:\hackpapers\llamAmpere-bench\prune_en
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\run_phase3.ps1                                  # all stages: eval, speed, seed  (~45 min)
#   .\run_phase3.ps1 -Stages eval                     # only the 40-item evaluation
#   .\run_phase3.ps1 -Stages speed -SpeedModel K112   # MTP sweep on another build
#
# Close Edge / ChatGPT / Electron apps first (K112 needs the VRAM).
#
# eval  : eval_en.json (40 items, greedy, Top-8, MTP off, ctx 8192) on each of -EvalModels:
#         unpruned (Phase 1 mode), K96 (= v1 stats), K112 (v1 stats), K112-v2 (stats with the numbers slice).
#         Graded by grade_eval.py (numbers / copy / Python asserts) with -Py.
# speed : on -SpeedModel, 6 varied prompts per config: Top-K {8,6} x [MTP off | MTP on x depth {2,3,4,5}
#         x LLAMA_Q4S_PIPESTOP {0.80,0.88,0.95}]. Depth sets --spec-draft-n-max and LLAMA_Q4S_PIPESTOP_NMAX.
# seed  : unpruned model in Phase 1 mode with and without LLAMA_MOE_CACHE_SEED=moe_seed.mcs, MTP off/on.
# Output: phase3_results.txt, eval_report.txt, outputs\eval_<model>.jsonl, phase3_speed.json, logs\p3_*
# =============================================================================
param(
    [string[]]$Stages     = @('eval', 'speed', 'seed'),
    [string[]]$EvalModels = @('unpruned', 'K96', 'K112', 'K112-v2'),
    [string]  $SpeedModel = 'K112-v2',
    [int[]]   $SpeedTopKs = @(8, 6),
    [int[]]   $Depths     = @(2, 3, 4, 5),
    [string[]]$PipeStops  = @('0.80', '0.88', '0.95'),
    [int]     $Ctx        = 8192,
    [int]     $FitTarget  = 500,
    [int]     $EvalTokens = 2048,
    [int]     $SpeedTokens = 256,
    [string]  $SeedFile   = 'moe_seed.mcs',
    [string]  $Py         = 'C:\hackpapers\Video Projects\tools\windows-production\venv\Scripts\python.exe',
    [int]     $Port       = 8092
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
if (-not (Test-Path $Py)) { throw "Python not found at $Py (pass -Py <path to python.exe>)" }
function Say($m) { Write-Host "== $m" -ForegroundColor Cyan }

function Model-File([string]$label) {
    if ($label -eq 'unpruned') { return $Unpruned }
    return (Join-Path $Root ("models\Qwen4-35B-A3B-ATX-EN-Only-{0}.gguf" -f $label))
}
$gpu  = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join '; '
$idle = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
Say "server: $server"
Write-Host "   GPU: $gpu, $idle MiB in use before the runs; python: $Py"

# ----------------------------------------------------------------------------- helpers
function Post-Json([string]$path, $body, [int]$timeout = 1800) {
    $json = $body | ConvertTo-Json -Depth 8 -Compress
    $r = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$Port$path" -ContentType 'application/json; charset=utf-8' `
                           -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec $timeout
    return ([Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json)
}
function Log-Text($srv) { ((Get-Content $srv.Err -ErrorAction SilentlyContinue) + (Get-Content $srv.Out -ErrorAction SilentlyContinue)) -join "`n" }

# o: hashtable with Model (label), TopK, Mtp, Depth, PipeStop, Seed, Tag
function Start-Server([hashtable]$o) {
    $file = Model-File $o.Model
    if (-not (Test-Path $file)) { throw "model file not found: $file" }
    $a = @('-m', $file, '--ple', $Ple, '--host', '127.0.0.1', '--port', "$Port", '-c', "$Ctx", '-np', '1', '-fa', 'on',
           '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4')
    if ($o.Model -eq 'unpruned') { $a += @('--cpu-moe', '--moe-cache', 'auto') }            # Phase 1 small-card mode
    else                         { $a += @('-ngl', '99', '--fit', 'off', '-fitt', "$FitTarget") }
    if (-not $o.Mtp) { $a += @('--spec-type', 'none') }
    elseif ($o.Depth) { $a += @('--spec-draft-n-max', "$($o.Depth)", '--spec-draft-n-min-adaptive', "$([math]::Max(1, $o.Depth - 1))") }
    if ($o.TopK -and $o.TopK -ne 8) { $a += @('--override-kv', "qwen4exp.expert_used_count=int:$($o.TopK)") }
    $argLine = ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $out = Join-Path $Logs "p3_$($o.Tag).out.log"; $err = Join-Path $Logs "p3_$($o.Tag).err.log"
    $envs = @{}
    if ($o.Mtp -and $o.Depth)    { $envs['LLAMA_Q4S_PIPESTOP_NMAX'] = "$($o.Depth)" }
    if ($o.Mtp -and $o.PipeStop) { $envs['LLAMA_Q4S_PIPESTOP'] = "$($o.PipeStop)" }
    if ($o.Seed)                 { $envs['LLAMA_MOE_CACHE_SEED'] = $o.Seed }
    Set-Content -Path (Join-Path $Logs "p3_$($o.Tag).cmd.txt") -Value ((($envs.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ') + " $server $argLine")
    foreach ($k in $envs.Keys) { Set-Item -Path "Env:\$k" -Value $envs[$k] }
    $p = Start-Process -FilePath $server -ArgumentList $argLine -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
    foreach ($k in $envs.Keys) { Remove-Item -Path "Env:\$k" -ErrorAction SilentlyContinue }
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Milliseconds 500
        if ($p.HasExited) { throw "server exited during load: $(((Get-Content $err -Tail 8) -join ' | '))" }
        try { if ((Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5).StatusCode -eq 200) { break } } catch { }
        if (((Get-Date) - $t0).TotalSeconds -gt 900) { Stop-Process -Id $p.Id -Force; throw 'server did not become ready in 15 min' }
    }
    $srv = @{ Proc = $p; Err = $err; Out = $out; LoadSec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1) }
    $log = Log-Text $srv
    $srv.Resident = [bool]($log -match 'keeping routed experts on GPU') -and -not [bool]($log -match 'load_moe_arena|MoE cache auto-size')
    $srv.Seeded   = $(if ($log -match '\[MCSEED\] (\d+) experts seeded') { [int]$Matches[1] } else { 0 })
    if ($o.Model -ne 'unpruned' -and -not $srv.Resident) {
        Write-Host "   WARNING: $($o.Model) is NOT fully on the GPU (experts in RAM) - speeds below are not resident numbers" -ForegroundColor Yellow
    }
    return $srv
}
function Stop-Server($srv) { if ($srv -and $srv.Proc) { Stop-Process -Id $srv.Proc.Id -Force -ErrorAction SilentlyContinue; $srv.Proc.WaitForExit() } }

# ----------------------------------------------------------------------------- prompts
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
    $null,   # the Phase 1/2 TTLCache prompt, built once a server is up
    'Explain how a hash map handles collisions, comparing separate chaining and open addressing, with a short Python example of each.',
    'Write a Python function that validates an email address with a regular expression and explain the pattern piece by piece.',
    'Summarize the causes and consequences of the 2008 financial crisis in plain English for a general audience.',
    'Write a C++ class for a fixed-size ring buffer with push, pop and size methods, and explain its time complexity.',
    'A farmer has 120 metres of fencing to enclose a rectangular field along a straight river; no fence is needed on the river side. What dimensions maximize the area? Explain step by step.'
)

# Runs every speed prompt once; returns token-weighted decode speed, prefill speed and MTP acceptance.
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
$report.Add('Phase 3 - quality vs K / calibration, MTP depth tuning, lossless seeded baseline')
$report.Add("date     : $(Get-Date -Format 'yyyy-MM-dd HH:mm')   server: $server")
$report.Add("hardware : $gpu | idle GPU memory before the runs: $idle MiB | ctx $Ctx, -fitt $FitTarget for pruned builds")
$report.Add('')

# ----------------------------------------------------------------------------- stage: eval
if ($Stages -contains 'eval') {
    $items = (Get-Content -Raw -Encoding UTF8 (Join-Path $Here 'eval_en.json') | ConvertFrom-Json).items
    $files = @()
    foreach ($m in $EvalModels) {
        Say "eval $m : $($items.Count) items, greedy, Top-8, MTP off, up to $EvalTokens tokens"
        $f = Join-Path $OutDir "eval_$m.jsonl"; Remove-Item $f -ErrorAction SilentlyContinue
        $srv = $null
        try {
            $srv = Start-Server @{ Model = $m; TopK = 8; Mtp = $false; Tag = "eval_$m" }
            Write-Host ("   loaded in {0} s, resident on GPU: {1}" -f $srv.LoadSec, $(if ($m -eq 'unpruned') { 'n/a (Phase 1 mode)' } else { $srv.Resident }))
            $t0 = Get-Date; $i = 0
            foreach ($it in $items) {
                $i++
                $r = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = $it.prompt }); max_tokens = $EvalTokens
                                                         temperature = 0; seed = 1; cache_prompt = $false }
                $msg = $r.choices[0].message
                [pscustomobject]@{ id = $it.id; content = $msg.content; reasoning = $msg.reasoning_content; tokens = $r.timings.predicted_n
                                   finish = $r.choices[0].finish_reason; tok_s = $r.timings.predicted_per_second } |
                    ConvertTo-Json -Compress -Depth 4 | Add-Content -Path $f -Encoding UTF8
                if ($i % 5 -eq 0 -or $i -eq $items.Count) {
                    $el = ((Get-Date) - $t0).TotalSeconds
                    Write-Host ("   {0,2}/{1}  last: {2} {3} tokens ({4})  ETA {5:N0} s" -f $i, $items.Count, $it.id, $r.timings.predicted_n,
                                $r.choices[0].finish_reason, ($el / $i * ($items.Count - $i)))
                }
            }
            $files += $f
        } catch {
            Write-Host "   FAILED: $($_.Exception.Message)" -ForegroundColor Red
        } finally { Stop-Server $srv }
    }
    if ($files.Count) {
        Say 'grading'
        $g = @(& $Py (Join-Path $Here 'grade_eval.py') @files | ForEach-Object { "$_" })
        $g | ForEach-Object { Write-Host $_ }
        $report.Add("EVAL (40 held-out items, greedy, Top-8, MTP off; details in eval_report.txt)")
        $report.Add(('-' * 100))
        foreach ($l in ($g | Select-Object -First ($EvalModels.Count + 1))) { $report.Add($l) }
        $report.Add('')
    }
}

# ----------------------------------------------------------------------------- stage: speed
$speedRows = @()
if ($Stages -contains 'speed') {
    $cfgs = @()
    foreach ($k in $SpeedTopKs) {
        $cfgs += @{ TopK = $k; Mtp = $false }
        foreach ($d in $Depths) { foreach ($ps in $PipeStops) { $cfgs += @{ TopK = $k; Mtp = $true; Depth = $d; PipeStop = $ps } } }
    }
    $i = 0
    foreach ($c in $cfgs) {
        $i++
        $tag = "speed_{0}_k{1}_{2}" -f $SpeedModel, $c.TopK, $(if ($c.Mtp) { "d$($c.Depth)_ps$($c.PipeStop)" } else { 'mtp0' })
        Say ("speed {0}/{1}: {2} Top-{3} {4}" -f $i, $cfgs.Count, $SpeedModel, $c.TopK, $(if ($c.Mtp) { "MTP depth $($c.Depth), PIPESTOP $($c.PipeStop)" } else { 'MTP off' }))
        $row = [ordered]@{ topk = $c.TopK; mtp = $c.Mtp; depth = $c.Depth; pipestop = $c.PipeStop; status = 'ok' }
        $srv = $null
        try {
            $o = @{ Model = $SpeedModel; Tag = $tag } + $c
            $srv = Start-Server $o
            $row.resident = $srv.Resident
            $m = Measure-Speed $c.Mtp
            foreach ($k in $m.Keys) { $row[$k] = $m[$k] }
            Write-Host ("   decode {0} tok/s  prefill {1}  accept {2}%  per prompt {3}" -f $m.decode, $m.prefill, $m.accept, $m.per_prompt)
        } catch {
            $row.status = "FAILED: $($_.Exception.Message)"; Write-Host "   $($row.status)" -ForegroundColor Red
        } finally { Stop-Server $srv }
        $speedRows += [pscustomobject]$row
    }
    $speedRows | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $Here 'phase3_speed.json') -Encoding UTF8
    $report.Add("SPEED SWEEP on $SpeedModel (ctx $Ctx, 6 prompts x $SpeedTokens tokens, token-weighted decode; sorted fastest first)")
    $report.Add(('-' * 100))
    $report.Add(("{0,5} {1,4} {2,6} {3,9} {4,11} {5,10} {6,9} {7,9}  {8}" -f 'top-k', 'MTP', 'depth', 'pipestop', 'decode t/s', 'prefill', 'accept%', 'resident', 'per prompt'))
    foreach ($r in ($speedRows | Sort-Object { if ($_.decode) { -[double]$_.decode } else { 0 } })) {
        $report.Add(("{0,5} {1,4} {2,6} {3,9} {4,11} {5,10} {6,9} {7,9}  {8}" -f $r.topk, $(if ($r.mtp) { 'on' } else { 'off' }), $(if ($r.depth) { $r.depth } else { '-' }),
                     $(if ($r.pipestop) { $r.pipestop } else { '-' }), $(if ($r.decode) { $r.decode } else { '-' }), $(if ($r.prefill) { $r.prefill } else { '-' }),
                     $(if ($r.accept -ne $null) { $r.accept } else { '-' }), $r.resident, $(if ($r.status -eq 'ok') { $r.per_prompt } else { $r.status })))
    }
    $report.Add('')
}

# ----------------------------------------------------------------------------- stage: seed (lossless)
if ($Stages -contains 'seed') {
    $seedPath = Join-Path $Here $SeedFile
    if (-not (Test-Path $seedPath)) { Write-Host "   no $SeedFile - skipping the seed stage" -ForegroundColor Yellow }
    else {
        $report.Add('LOSSLESS BASELINE: unpruned model, Phase 1 mode (--cpu-moe --moe-cache auto), Top-8, 6 prompts')
        $report.Add(('-' * 100))
        $report.Add(("{0,-10} {1,4} {2,11} {3,10} {4,9} {5,9}  {6}" -f 'cache', 'MTP', 'decode t/s', 'prefill', 'accept%', 'seeded', 'per prompt'))
        foreach ($seed in @($false, $true)) {
            foreach ($mtp in @($false, $true)) {
                $tag = "seed_{0}_mtp{1}" -f $(if ($seed) { 'on' } else { 'off' }), [int]$mtp
                Say "lossless: unpruned, cache seed $(if ($seed) { 'ON' } else { 'off' }), MTP $(if ($mtp) { 'on' } else { 'off' })"
                $srv = $null
                try {
                    $o = @{ Model = 'unpruned'; TopK = 8; Mtp = $mtp; Tag = $tag }
                    if ($seed) { $o.Seed = $seedPath }
                    $srv = Start-Server $o
                    $m = Measure-Speed $mtp
                    Write-Host ("   decode {0} tok/s  prefill {1}  accept {2}%  seeded experts {3}" -f $m.decode, $m.prefill, $m.accept, $srv.Seeded)
                    $report.Add(("{0,-10} {1,4} {2,11} {3,10} {4,9} {5,9}  {6}" -f $(if ($seed) { 'seeded' } else { 'cold LRU' }), $(if ($mtp) { 'on' } else { 'off' }),
                                 $m.decode, $m.prefill, $(if ($m.accept -ne $null) { $m.accept } else { '-' }), $srv.Seeded, $m.per_prompt))
                } catch {
                    Write-Host "   FAILED: $($_.Exception.Message)" -ForegroundColor Red
                    $report.Add("$tag FAILED: $($_.Exception.Message)")
                } finally { Stop-Server $srv }
            }
        }
        $report.Add('')
    }
}

$report.Add(("total time {0:N1} min" -f ((Get-Date) - $tStart).TotalMinutes))
$report | Set-Content -Path (Join-Path $Here 'phase3_results.txt') -Encoding UTF8
Say 'done - phase3_results.txt'
$report | ForEach-Object { Write-Host $_ }
