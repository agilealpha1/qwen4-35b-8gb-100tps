# =============================================================================
# run_phase4.ps1 - Phase 4 step 1: zero-compile quick wins (llamAmpere v0.8.2.2 + K108-v2)
#
#   cd C:\hackpapers\llamAmpere-bench\prune_en
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\run_phase4.ps1                                   # setup + matrix + eval  (~40 min after the 1.26 GB download)
#   .\run_phase4.ps1 -Stages matrix                    # only the residency/speed matrix
#
# Close Edge / ChatGPT / Electron apps first: every MiB of idle VRAM counts here.
#
# setup  : downloads llamampere-v0.8.2.2-windows-x86_64-cuda12-server.zip (1.26 GB, SHA-256 checked) into ..\bin\v0.8.2.2,
#          builds models\Qwen4-35B-A3B-ATX-EN-Only-K108-v2.gguf with prune_gguf.py if it is missing.
# matrix : K112-v2 and K108-v2  x  server {v0.8.2.2 with --fit on (MTP draft-window step-down can engage),
#          v0.8.1.2 with -ngl 99 --fit off}  x  ctx {8192, 4096}  x  {Top-8 MTP off, Top-8 MTP d2 PIPESTOP 0.95,
#          Top-6 MTP d2 PIPESTOP 0.80}; 6 prompts each. Logs whether every expert stayed on the GPU, the fit's
#          VRAM line, the context it actually used, and any draft-window step-down.
# eval   : the 40 held-out items on K108-v2 (v0.8.1.2, comparable with Phase 3) and on K112-v2 under v0.8.2.2
#          (checks that the new kernels do not change quality), then grades every eval_*.jsonl.
# Output : phase4_results.txt, phase4_matrix.json, outputs\eval_K108-v2.jsonl, outputs\eval_K112-v2_v0822.jsonl, logs\p4_*
# =============================================================================
param(
    [string[]]$Stages  = @('setup', 'matrix', 'eval'),
    [string[]]$Models  = @('K112-v2', 'K108-v2'),
    [string[]]$Servers = @('v0.8.2.2', 'v0.8.1.2'),
    [int[]]   $Ctxs    = @(8192, 4096),
    [int]     $FitTarget = 500,
    [int]     $EvalTokens = 2048,
    [int]     $SpeedTokens = 256,
    [string]  $Py      = 'C:\hackpapers\Video Projects\tools\windows-production\venv\Scripts\python.exe',
    [int]     $Port    = 8093
)
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Set-Location $PSScriptRoot
$Here = $PSScriptRoot
$Root = Split-Path $Here -Parent
$Logs = Join-Path $Here 'logs'; $OutDir = Join-Path $Here 'outputs'; $Dl = Join-Path $Root 'downloads'
foreach ($d in $Logs, $OutDir, $Dl) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
$Ple = Join-Path $Root 'models\qwen4_ple_iq4_nl.gguf'
if (-not (Test-Path $Py)) { throw "Python not found at $Py (pass -Py <path to python.exe>)" }
function Say($m) { Write-Host "== $m" -ForegroundColor Cyan }
function Model-File([string]$label) { Join-Path $Root ("models\Qwen4-35B-A3B-ATX-EN-Only-{0}.gguf" -f $label) }
function Server-Exe([string]$tag) {
    $e = Get-ChildItem -Recurse -Filter 'llama-server.exe' (Join-Path $Root "bin\$tag") -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($e) { return $e.FullName } else { return $null }
}

# ----------------------------------------------------------------------------- stage: setup
if ($Stages -contains 'setup') {
    if (-not (Server-Exe 'v0.8.2.2')) {
        Say 'downloading llamAmpere v0.8.2.2 for Windows'
        $rel = Invoke-RestMethod 'https://api.github.com/repos/JakeATX/llamAmpere/releases/tags/v0.8.2.2' -Headers @{ 'User-Agent' = 'run_phase4' }
        $zip = @($rel.assets | Where-Object { $_.name -match '(?i)windows.*cuda.*\.zip$' })[0]
        $sha = @($rel.assets | Where-Object { $_.name -eq ($zip.name + '.sha256') })[0]
        if (-not $zip) { throw "v0.8.2.2 has no Windows zip. Assets: $(($rel.assets | ForEach-Object name) -join ', ')" }
        $zipPath = Join-Path $Dl $zip.name
        Write-Host "   $($zip.name) ($([math]::Round($zip.size / 1e6)) MB)"
        & curl.exe -L --fail --retry 10 --retry-delay 5 -C - -o $zipPath $zip.browser_download_url
        if ($LASTEXITCODE) { throw "download failed ($LASTEXITCODE)" }
        if ((Get-Item $zipPath).Length -ne $zip.size) { throw "$zipPath is incomplete - rerun to resume" }
        if ($sha) {
            $raw  = (& curl.exe -sL --fail $sha.browser_download_url) -join ' '
            $want = ($raw.Trim() -split '\s+')[0].ToLower()
            $got = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLower()
            if ($got -ne $want) { throw "SHA-256 mismatch for $($zip.name): $got vs $want" }
            Write-Host '   SHA-256 verified'
        }
        Expand-Archive -Force -Path $zipPath -DestinationPath (Join-Path $Root 'bin\v0.8.2.2')
    }
    Write-Host "   v0.8.2.2: $(Server-Exe 'v0.8.2.2')"
    if (-not (Test-Path (Model-File 'K108-v2'))) {
        Say 'building K108-v2 (prune_gguf.py, about 1.5 min)'
        & $Py (Join-Path $Here 'prune_gguf.py') --k 108 --stats (Join-Path $Here 'expert_stats_v2.json') --name 'Qwen4-35B-A3B-ATX-EN-Only-K{k}-v2.gguf'
        if ($LASTEXITCODE) { throw 'prune_gguf.py failed' }
    }
}
foreach ($s in $Servers) { if (-not (Server-Exe $s)) { throw "llama-server.exe for $s not found under $Root\bin\$s - run the setup stage" } }
foreach ($m in $Models)  { if (-not (Test-Path (Model-File $m))) { throw "missing $(Model-File $m)" } }

$gpu  = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join '; '
$idle = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
Write-Host "   GPU: $gpu, $idle MiB in use before the runs"
if ($idle -gt 700) { Write-Host "   WARNING: $idle MiB of VRAM already in use - close more apps for K112-v2 + MTP" -ForegroundColor Yellow }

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
    $a = @('-m', (Model-File $o.Model), '--ple', $Ple, '--host', '127.0.0.1', '--port', "$Port", '-c', "$($o.Ctx)", '-np', '1', '-fa', 'on',
           '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4')
    if ($o.Server -eq 'v0.8.1.2') { $a += @('-ngl', '99', '--fit', 'off', '-fitt', "$FitTarget") }   # Phase 3 settings
    else                          { $a += @('--fit', 'on', '-fitt', "$FitTarget") }                  # let v0.8.2.2's fit step the draft window down
    if (-not $o.Mtp) { $a += @('--spec-type', 'none') }
    elseif ($o.Depth) { $a += @('--spec-draft-n-max', "$($o.Depth)", '--spec-draft-n-min-adaptive', "$([math]::Max(1, $o.Depth - 1))") }
    if ($o.TopK -and $o.TopK -ne 8) { $a += @('--override-kv', "qwen4exp.expert_used_count=int:$($o.TopK)") }
    $argLine = ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $out = Join-Path $Logs "p4_$($o.Tag).out.log"; $err = Join-Path $Logs "p4_$($o.Tag).err.log"
    $envs = @{}
    if ($o.Mtp -and $o.Depth)    { $envs['LLAMA_Q4S_PIPESTOP_NMAX'] = "$($o.Depth)" }
    if ($o.Mtp -and $o.PipeStop) { $envs['LLAMA_Q4S_PIPESTOP'] = "$($o.PipeStop)" }
    Set-Content -Path (Join-Path $Logs "p4_$($o.Tag).cmd.txt") -Value ((($envs.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ') + " $exe $argLine")
    foreach ($k in $envs.Keys) { Set-Item -Path "Env:\$k" -Value $envs[$k] }
    $p = Start-Process -FilePath $exe -ArgumentList $argLine -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err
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
    # any of these means routed experts live in system RAM (all of them, or some layers via --n-cpu-moe)
    $srv.Resident = -not [bool]($log -match 'load_moe_arena|MoE cache auto-size|EXPERTS NOT PINNED|host experts \d+ MiB|n_cpu_moe\s*=\s*[1-9]|n-cpu-moe [1-9]')
    $srv.FitLine  = $(if ($log -match 'needs (\d+ MiB at ctx \d+ \[[^\]]*\][^)]*)') { $Matches[1] } else { '' })
    $srv.CtxUsed  = $(if ($log -match 'n_ctx(?:_slot)?\s*=\s*(\d+)') { [int]$Matches[1] } else { $null })
    $srv.Window   = (($log -split "`n") | Where-Object { $_ -match '(?i)draft' -and $_ -match '(?i)window|sinks' } | Select-Object -First 2 | ForEach-Object { ($_ -replace '^\S+\s+\S+\s+', '').Trim() }) -join ' || '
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

# ----------------------------------------------------------------------------- prompts (same 6 as Phase 3)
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
$report.Add('Phase 4 step 1 - zero-compile quick wins: llamAmpere v0.8.2.2 and K108-v2')
$report.Add("date     : $(Get-Date -Format 'yyyy-MM-dd HH:mm') | $gpu | idle GPU memory before the runs: $idle MiB")
$report.Add("servers  : v0.8.2.2 = --fit on -fitt $FitTarget ; v0.8.1.2 = -ngl 99 --fit off -fitt $FitTarget (Phase 3 settings)")
$report.Add('')

# ----------------------------------------------------------------------------- stage: matrix
$rows = @()
if ($Stages -contains 'matrix') {
    $cfgs = @(@{ TopK = 8; Mtp = $false }, @{ TopK = 8; Mtp = $true; Depth = 2; PipeStop = '0.95' }, @{ TopK = 6; Mtp = $true; Depth = 2; PipeStop = '0.80' })
    $total = $Models.Count * $Servers.Count * $Ctxs.Count * $cfgs.Count; $i = 0
    foreach ($m in $Models) { foreach ($s in $Servers) { foreach ($ctx in $Ctxs) { foreach ($c in $cfgs) {
        $i++
        $cname = $(if ($c.Mtp) { "top$($c.TopK)_d$($c.Depth)_ps$($c.PipeStop)" } else { "top$($c.TopK)_mtp0" })
        $tag = "{0}_{1}_c{2}_{3}" -f $m, $s, $ctx, $cname
        Say ("{0}/{1}: {2}  {3}  ctx {4}  {5}" -f $i, $total, $m, $s, $ctx, $cname)
        $sample = Join-Path $Logs "p4_sample_$tag.csv"; Remove-Item $sample -ErrorAction SilentlyContinue
        $job = Start-Sampler $sample
        $row = [ordered]@{ model = $m; server = $s; ctx = $ctx; config = $cname; status = 'ok' }
        $srv = $null
        try {
            $srv = Start-Server (@{ Model = $m; Server = $s; Ctx = $ctx; Tag = $tag } + $c)
            $row.resident = $srv.Resident; $row.ctx_used = $srv.CtxUsed; $row.fit = $srv.FitLine; $row.window = $srv.Window
            $r = Measure-Speed $c.Mtp
            foreach ($k in $r.Keys) { $row[$k] = $r[$k] }
            Write-Host ("   resident {0}  decode {1} tok/s  prefill {2}  accept {3}%  ctx used {4}" -f $srv.Resident, $r.decode, $r.prefill, $r.accept, $srv.CtxUsed)
            if ($srv.Window) { Write-Host "   draft window: $($srv.Window)" }
        } catch {
            $row.status = "FAILED: $($_.Exception.Message)"; Write-Host "   $($row.status)" -ForegroundColor Red
        } finally {
            Stop-Server $srv
            Stop-Job $job; Remove-Job $job -Force
            $smp = @(Get-Content $sample -ErrorAction SilentlyContinue | Where-Object { $_ -match '^\d+$' } | ForEach-Object { [int]$_ })
            if ($smp.Count) { $row.peak_vram = ($smp | Measure-Object -Maximum).Maximum }
        }
        $rows += [pscustomobject]$row
    } } } }
    $rows | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $Here 'phase4_matrix.json') -Encoding UTF8
    $fmt = "{0,-8} {1,-9} {2,5} {3,-20} {4,8} {5,10} {6,8} {7,7} {8,9} {9,8}  {10}"
    $report.Add('RESIDENCY / SPEED MATRIX (6 prompts x 256 tokens, token-weighted decode)')
    $report.Add(('-' * 120))
    $report.Add(($fmt -f 'model', 'server', 'ctx', 'config', 'resident', 'decode t/s', 'prefill', 'accept%', 'peakVRAM', 'ctx used', 'fit line / status'))
    foreach ($r in $rows) {
        $report.Add(($fmt -f $r.model, $r.server, $r.ctx, $r.config, $r.resident, $(if ($r.decode) { $r.decode } else { '-' }), $(if ($r.prefill) { $r.prefill } else { '-' }),
                     $(if ($r.accept -ne $null) { $r.accept } else { '-' }), $(if ($r.peak_vram) { $r.peak_vram } else { '-' }), $(if ($r.ctx_used) { $r.ctx_used } else { '-' }),
                     $(if ($r.status -ne 'ok') { $r.status } else { $r.fit })))
    }
    $win = $rows | Where-Object { $_.window } | Select-Object -First 3
    foreach ($w in $win) { $report.Add("  draft window [$($w.model) $($w.server) ctx $($w.ctx) $($w.config)]: $($w.window)") }
    $best = $rows | Where-Object { $_.resident -and $_.decode } | Sort-Object { -[double]$_.decode } | Select-Object -First 1
    if ($best) { $report.Add(("fastest fully-resident config: {0} {1} ctx {2} {3} -> {4} tok/s (MTP accept {5}%)" -f $best.model, $best.server, $best.ctx, $best.config, $best.decode, $best.accept)) }
    $report.Add('')
}

# ----------------------------------------------------------------------------- stage: eval
if ($Stages -contains 'eval') {
    $items = (Get-Content -Raw -Encoding UTF8 (Join-Path $Here 'eval_en.json') | ConvertFrom-Json).items
    $evals = @(@{ Model = 'K108-v2'; Server = 'v0.8.1.2'; Label = 'K108-v2' }, @{ Model = 'K112-v2'; Server = 'v0.8.2.2'; Label = 'K112-v2_v0822' })
    foreach ($e in $evals) {
        Say "eval $($e.Label): $($items.Count) items, greedy, Top-8, MTP off, ctx 8192 ($($e.Server))"
        $f = Join-Path $OutDir "eval_$($e.Label).jsonl"; Remove-Item $f -ErrorAction SilentlyContinue
        $srv = $null
        try {
            $srv = Start-Server @{ Model = $e.Model; Server = $e.Server; Ctx = 8192; TopK = 8; Mtp = $false; Tag = "eval_$($e.Label)" }
            Write-Host "   resident on GPU: $($srv.Resident)"
            $t0 = Get-Date; $i = 0
            foreach ($it in $items) {
                $i++
                $r = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = $it.prompt }); max_tokens = $EvalTokens
                                                         temperature = 0; seed = 1; cache_prompt = $false }
                $msg = $r.choices[0].message
                [pscustomobject]@{ id = $it.id; content = $msg.content; reasoning = $msg.reasoning_content; tokens = $r.timings.predicted_n
                                   finish = $r.choices[0].finish_reason; tok_s = $r.timings.predicted_per_second } |
                    ConvertTo-Json -Compress -Depth 4 | Add-Content -Path $f -Encoding UTF8
                if ($i % 10 -eq 0) { Write-Host ("   {0,2}/{1}  ETA {2:N0} s" -f $i, $items.Count, (((Get-Date) - $t0).TotalSeconds / $i * ($items.Count - $i))) }
            }
        } catch { Write-Host "   FAILED: $($_.Exception.Message)" -ForegroundColor Red } finally { Stop-Server $srv }
    }
    Say 'grading every eval_*.jsonl'
    $files = @(Get-ChildItem (Join-Path $OutDir 'eval_*.jsonl') | ForEach-Object FullName)
    $g = @(& $Py (Join-Path $Here 'grade_eval.py') @files | ForEach-Object { "$_" })
    $g | Select-Object -First ($files.Count + 1) | ForEach-Object { Write-Host $_ }
    $report.Add('EVAL (40 held-out items, greedy, Top-8, MTP off; grader takes all code blocks if the last one fails)')
    $report.Add(('-' * 120))
    foreach ($l in ($g | Select-Object -First ($files.Count + 1))) { $report.Add($l) }
    $report.Add('')
}

$report.Add(("total time {0:N1} min" -f ((Get-Date) - $tStart).TotalMinutes))
$report | Set-Content -Path (Join-Path $Here 'phase4_results.txt') -Encoding UTF8
Say 'done - phase4_results.txt'
$report | ForEach-Object { Write-Host $_ }
