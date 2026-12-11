# =============================================================================
# test_stage0.ps1 - Stage 0 gate: sm_86 custom build + 01_vram_floor.patch
#
#   cd 05-custom-cuda-aif20\scripts
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\test_stage0.ps1                 # 3 gated runs with bin\sm86\llama-server.exe  (~15 min)
#   .\test_stage0.ps1 -Control        # also run the same 3 configs on the stock v0.8.2.2 release (A/B)
#
# Close Edge / Chrome / Electron apps first: idle VRAM should be <= ~700 MiB.
#
# Same 6-prompt speed test as prune_en\run_phase5.ps1 (Top-8, MTP depth 2, PIPESTOP 0.95, NMAX 2,
# --spec-draft-n-min-adaptive 1, -ngl 99 --fit off), but -fitt 300 instead of 500.
#
# Gates (all must pass):
#   G0  log shows "[sm86-custom]" and no "target margin 800 MiB" for any run
#   G1  K108-v3 ctx  8192: resident=True, decode >= 108   tok/s
#   G2  K108-v3 ctx 16384: resident=True, decode >  100   tok/s
#   G3  K112-v3 ctx  8192: resident=True, decode >  105   tok/s
# Output: stage0_results.txt, stage0_runs.json, logs\s0_*
# =============================================================================
param(
    [switch]$Control,
    [switch]$AbTopk,                    # Stage 1 A/B: same binary with GGML_CUDA_TOPK_MASKED=0 (unfused top-k)
    [switch]$Stage2,                    # Stage 2 gate: K108-v3 baseline vs AIF20 model (S2: resident, > 115 tok/s and > baseline)
    [string]$Stage2Model = 'K120-AIF20',
    [int]   $Stage2Ctx   = 8192,
    [int]   $Rounds      = 1,           # 6-prompt rounds per server load; gates use the median decode of the rounds
    [int]   $FitTarget   = 300,
    [int]   $SpeedTokens = 256,
    [int]   $Port        = 8095,
    [string]$ModelDir    = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'models'),
    [string]$StockServer = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'bin\v0.8.2.2\llamampere-v0.8.2.2-windows-x86_64-cuda12-server\llama-server.exe')
)
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'
$Root = $PSScriptRoot
$Logs = Join-Path $Root 'logs'; New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$Custom = Join-Path $Root 'bin\sm86\llama-server.exe'
$Ple = Join-Path $ModelDir 'qwen4_ple_iq4_nl.gguf'
function Say($m) { Write-Host "== $m" -ForegroundColor Cyan }
function Model-File([string]$label) { Join-Path $ModelDir ("Qwen4-35B-A3B-ATX-EN-Only-{0}.gguf" -f $label) }
$Prefix = $(if ($Stage2) { 'stage2' } else { 'stage0' })
$need = @($Custom, $Ple, (Model-File 'K108-v3')) + $(if ($Stage2) { @(Model-File $Stage2Model) } else { @(Model-File 'K112-v3') })
foreach ($f in $need) { if (-not (Test-Path $f)) { throw "missing $f (run .\setup_and_build.ps1 first for the server)" } }
if ($Control -and -not (Test-Path $StockServer)) { throw "stock server not found: $StockServer" }

$gpu  = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join '; '
$idle = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())
Write-Host "   GPU: $gpu, $idle MiB in use before the runs"
if ($idle -gt 750) { Write-Host "   WARNING: $idle MiB VRAM already in use - close apps; K112 + MTP needs the headroom" -ForegroundColor Yellow }

# ----------------------------------------------------------------------------- helpers
function Post-Json([string]$path, $body, [int]$timeout = 1800) {
    $json = $body | ConvertTo-Json -Depth 8 -Compress
    $r = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$Port$path" -ContentType 'application/json; charset=utf-8' `
                           -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec $timeout
    return ([Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json)
}
function Log-Text($srv) { ((Get-Content $srv.Err -ErrorAction SilentlyContinue) + (Get-Content $srv.Out -ErrorAction SilentlyContinue)) -join "`n" }

function Start-Server([string]$exe, [string]$model, [int]$ctx, [string]$tag, [hashtable]$extraEnv = @{}) {
    $a = @('-m', (Model-File $model), '--ple', $Ple, '--host', '127.0.0.1', '--port', "$Port", '-c', "$ctx", '-np', '1', '-fa', 'on',
           '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4', '-ngl', '99', '--fit', 'off', '-fitt', "$FitTarget",
           '--spec-draft-n-max', '2', '--spec-draft-n-min-adaptive', '1')
    $argLine = ($a | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' '
    $out = Join-Path $Logs "s0_$tag.out.log"; $err = Join-Path $Logs "s0_$tag.err.log"
    $envs = @{ LLAMA_Q4S_PIPESTOP = '0.95'; LLAMA_Q4S_PIPESTOP_NMAX = '2' }
    foreach ($k in $extraEnv.Keys) { $envs[$k] = $extraEnv[$k] }
    Set-Content -Path (Join-Path $Logs "s0_$tag.cmd.txt") -Value ((($envs.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' ') + " $exe $argLine")
    foreach ($k in $envs.Keys) { Set-Item -Path "Env:\$k" -Value $envs[$k] }
    try { $p = Start-Process -FilePath $exe -ArgumentList $argLine -PassThru -NoNewWindow -RedirectStandardOutput $out -RedirectStandardError $err }
    finally { foreach ($k in $envs.Keys) { Remove-Item -Path "Env:\$k" -ErrorAction SilentlyContinue } }
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Milliseconds 500
        if ($p.HasExited) { throw "server exited during load: $(((Get-Content $err -Tail 8) -join ' | '))" }
        try { if ((Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5).StatusCode -eq 200) { break } } catch { }
        if (((Get-Date) - $t0).TotalSeconds -gt 900) { Stop-Process -Id $p.Id -Force; throw 'server did not become ready in 15 min' }
    }
    $srv = @{ Proc = $p; Err = $err; Out = $out }
    $log = Log-Text $srv
    # identical residency rule to run_phase5.ps1
    $srv.Resident = -not [bool]($log -match 'load_moe_arena|MoE cache auto-size|EXPERTS NOT PINNED|host experts \d+ MiB|n_cpu_moe\s*=\s*[1-9]')
    $srv.FitLine  = $(if ($log -match 'needs (\d+ MiB at ctx \d+ \[[^\]]*\][^)]*)') { $Matches[1] } else { '' })
    $srv.Margins  = (@([regex]::Matches($log, 'target margin (\d+) MiB') | ForEach-Object { [int]$_.Groups[1].Value }) | Sort-Object -Unique) -join ','
    $srv.Banner   = [bool]($log -match '\[sm86-custom\] llamAmpere')
    $srv.TopkFused = [bool]($log -match 'topk_moe_cuda_masked128 active')
    $srv.CtxUsed  = $(if ($log -match 'n_ctx(?:_slot)?\s*=\s*(\d+)') { [int]$Matches[1] } else { $null })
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

# ----------------------------------------------------------------------------- the same 6 prompts as Phases 3-5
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
function Measure-Speed {
    if (-not $speedPrompts[0]) { $speedPrompts[0] = Build-Prompt }
    $null = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = 'Say hello.' }); max_tokens = 16 }
    $n = 0; $ms = 0.0; $pn = 0; $pms = 0.0; $dr = 0; $ac = 0; $per = @()
    foreach ($q in $speedPrompts) {
        $r = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = $q }); max_tokens = $SpeedTokens
                                                 temperature = 0.6; seed = 42; cache_prompt = $false }
        $t = $r.timings
        $n += [int]$t.predicted_n; $ms += [double]$t.predicted_ms; $pn += [int]$t.prompt_n; $pms += [double]$t.prompt_ms
        if ($t.draft_n) { $dr += [int]$t.draft_n; $ac += [int]$t.draft_n_accepted }
        $per += [math]::Round([double]$t.predicted_per_second, 1)
    }
    return [ordered]@{ decode = [math]::Round($n / ($ms / 1000.0), 2); prefill = [math]::Round($pn / ($pms / 1000.0), 1)
                       accept = $(if ($dr) { [math]::Round(100.0 * $ac / $dr, 1) } else { $null }); per_prompt = ($per -join '/') }
}

# ----------------------------------------------------------------------------- run matrix
$gates = @(
    @{ Gate = 'G1'; Model = 'K108-v3'; Ctx = 8192;  Min = 108.0; Strict = $false },
    @{ Gate = 'G2'; Model = 'K108-v3'; Ctx = 16384; Min = 100.0; Strict = $true  },
    @{ Gate = 'G3'; Model = 'K112-v3'; Ctx = 8192;  Min = 105.0; Strict = $true  }
)
if ($Stage2) {
    $gates = @(
        @{ Gate = 'B';  Model = 'K108-v3';    Ctx = $Stage2Ctx; Min = 0.0;   Strict = $false },
        @{ Gate = 'S2'; Model = $Stage2Model; Ctx = $Stage2Ctx; Min = 115.0; Strict = $true  }
    )
}
$servers = @(@{ Name = 'sm86-custom'; Exe = $Custom; Env = @{} })
if ($AbTopk)  { $servers += @{ Name = 'sm86-noTopK'; Exe = $Custom; Env = @{ GGML_CUDA_TOPK_MASKED = '0' } } }
if ($Control) { $servers += @{ Name = 'stock-v0822'; Exe = $StockServer; Env = @{} } }

Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Root*" } | Stop-Process -Force
$tStart = Get-Date
$rows = @(); $i = 0; $total = $gates.Count * $servers.Count
foreach ($s in $servers) {
    foreach ($g in $gates) {
        $i++
        $tag = "{0}_{1}_c{2}" -f $s.Name, $g.Model, $g.Ctx
        Say ("run {0}/{1}: {2}  {3}  ctx {4}  (-fitt {5}, Top-8, MTP d2, PIPESTOP 0.95)" -f $i, $total, $s.Name, $g.Model, $g.Ctx, $FitTarget)
        $sample = Join-Path $Logs "s0_sample_$tag.csv"; Remove-Item $sample -ErrorAction SilentlyContinue
        $job = Start-Sampler $sample
        $row = [ordered]@{ server = $s.Name; gate = $g.Gate; model = $g.Model; ctx = $g.Ctx; status = 'ok' }
        $srv = $null
        try {
            $srv = Start-Server $s.Exe $g.Model $g.Ctx $tag $s.Env
            $row.resident = $srv.Resident; $row.banner = $srv.Banner; $row.margins = $srv.Margins; $row.fit = $srv.FitLine; $row.ctx_used = $srv.CtxUsed
            $rs = @()
            for ($k = 1; $k -le $Rounds; $k++) {
                $rs += ,(Measure-Speed)
                Write-Host ("   round {0}/{1}: decode {2} tok/s  prefill {3}  accept {4}%" -f $k, $Rounds, $rs[-1].decode, $rs[-1].prefill, $rs[-1].accept)
            }
            $med = { param($v) $s = @($v | Sort-Object); $n = $s.Count; if ($n % 2) { $s[[int][math]::Floor($n / 2)] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }
            $dec = @($rs | ForEach-Object { [double]$_.decode })
            $row.decode  = [math]::Round((& $med $dec), 2)
            $row.prefill = [math]::Round((& $med @($rs | ForEach-Object { [double]$_.prefill })), 1)
            $acc = @($rs | Where-Object { $_.accept -ne $null } | ForEach-Object { [double]$_.accept })
            $row.accept  = $(if ($acc.Count) { [math]::Round((& $med $acc), 1) } else { $null })
            $row.per_prompt = $(if ($Rounds -gt 1) { "rounds " + ($dec -join '/') + (" (min {0} max {1})" -f ($dec | Measure-Object -Minimum).Minimum, ($dec | Measure-Object -Maximum).Maximum) } else { $rs[0].per_prompt })
            $row.topk_fused = [bool]((Log-Text $srv) -match 'topk_moe_cuda_masked128 active')
            Write-Host ("   fused top-k (masked128): {0}" -f $row.topk_fused)
            Write-Host ("   resident {0}  median decode {1} tok/s  prefill {2}  accept {3}%  margins [{4}]  banner {5}" -f $srv.Resident, $row.decode, $row.prefill, $row.accept, $srv.Margins, $srv.Banner)
        } catch {
            $row.status = "FAILED: $($_.Exception.Message)"; Write-Host "   $($row.status)" -ForegroundColor Red
        } finally {
            Stop-Server $srv
            Stop-Job $job; Remove-Job $job -Force
            $smp = @(Get-Content $sample -ErrorAction SilentlyContinue | Where-Object { $_ -match '^\d+$' } | ForEach-Object { [int]$_ })
            if ($smp.Count) { $row.peak_vram = ($smp | Measure-Object -Maximum).Maximum }
        }
        if ($s.Name -eq 'sm86-custom') {
            $speedOk = $row.decode -and $(if ($g.Strict) { $row.decode -gt $g.Min } else { $row.decode -ge $g.Min })
            $row.pass = ($row.status -eq 'ok') -and ($row.resident -eq $true) -and $speedOk
            if ($Stage2 -and $g.Gate -eq 'S2') {
                $base = $rows | Where-Object { $_.server -eq 'sm86-custom' -and $_.gate -eq 'B' } | Select-Object -First 1
                $row.beats_baseline = [bool]($base -and $base.decode -and $row.decode -gt $base.decode)
                $row.pass = $row.pass -and $row.beats_baseline
            }
        }
        $rows += [pscustomobject]$row
    }
}

# ----------------------------------------------------------------------------- report
$custom = @($rows | Where-Object { $_.server -eq 'sm86-custom' })
$g0 = (@($custom | Where-Object { -not $_.banner }).Count -eq 0) -and (@($custom | Where-Object { ",$($_.margins)," -match ',800,' }).Count -eq 0)
$allPass = $g0 -and (@($custom | Where-Object { -not $_.pass }).Count -eq 0)

$rows | ConvertTo-Json -Depth 4 | Set-Content -Path (Join-Path $Root "$($Prefix)_runs.json") -Encoding UTF8
$L = New-Object System.Collections.Generic.List[string]
$L.Add('Stage 0 - llamAmpere v0.8.2.2 sm_86 custom build + 01_vram_floor.patch')
$L.Add("date     : $(Get-Date -Format 'yyyy-MM-dd HH:mm') | $gpu | idle GPU memory before the runs: $idle MiB")
$L.Add("build    : $(if (Test-Path (Join-Path $Root 'bin\sm86\BUILD_INFO.txt')) { (Get-Content (Join-Path $Root 'bin\sm86\BUILD_INFO.txt') -TotalCount 2) -join ' | ' } else { '?' })")
$L.Add("workload : $Rounds round(s) of 6 prompts x $SpeedTokens tokens per server load (decode/prefill/accept = median of rounds), temp 0.6, seed 42 | -ngl 99 --fit off -fitt $FitTarget | Top-8 | MTP d=2 (n-min-adaptive 1) | PIPESTOP 0.95 NMAX 2")
$L.Add('')
$fmt = "{0,-4} {1,-12} {2,-8} {3,6} {4,8} {5,6} {6,10} {7,8} {8,7} {9,9} {10,-9} {11,-5}  {12}"
$L.Add(($fmt -f 'gate', 'server', 'model', 'ctx', 'resident', 'topkF', 'decode t/s', 'prefill', 'accept%', 'peakVRAM', 'margins', 'PASS', 'per-prompt decode / status'))
$L.Add(('-' * 138))
foreach ($r in $rows) {
    $L.Add(($fmt -f $r.gate, $r.server, $r.model, $r.ctx, $r.resident, $r.topk_fused, $(if ($r.decode) { $r.decode } else { '-' }), $(if ($r.prefill) { $r.prefill } else { '-' }),
            $(if ($r.accept -ne $null) { $r.accept } else { '-' }), $(if ($r.peak_vram) { $r.peak_vram } else { '-' }), $r.margins,
            $(if ($r.server -eq 'sm86-custom') { $(if ($r.pass) { 'PASS' } else { 'FAIL' }) } else { 'ctrl' }),
            $(if ($r.status -ne 'ok') { $r.status } elseif ($r.fit) { "$($r.per_prompt) | $($r.fit)" } else { $r.per_prompt })))
}
$L.Add('')
if ($AbTopk) {
    foreach ($g in $gates) {
        $on  = $rows | Where-Object { $_.server -eq 'sm86-custom' -and $_.gate -eq $g.Gate } | Select-Object -First 1
        $off = $rows | Where-Object { $_.server -eq 'sm86-noTopK' -and $_.gate -eq $g.Gate } | Select-Object -First 1
        if ($on.decode -and $off.decode) {
            $L.Add(("Stage 1 A/B {0} {1} c{2}: fused top-k {3} vs unfused {4} tok/s -> {5:+0.0;-0.0}% decode, prefill {6} vs {7}" -f
                $g.Gate, $g.Model, $g.Ctx, $on.decode, $off.decode, (100.0 * ($on.decode / $off.decode - 1)), $on.prefill, $off.prefill))
        }
    }
    $L.Add('')
}
$L.Add("G0 [sm86-custom] banner present and no 800 MiB margin: $(if ($g0) { 'PASS' } else { 'FAIL' })")
if ($Stage2) {
    $L[0] = "Stage 2 - AIF20 2.25 bpw MoE experts ($Stage2Model) vs K108-v3 (AIF25_V3), same sm86-custom binary"
    $L.Add("B K108-v3 c$Stage2Ctx baseline (resident) | S2 $Stage2Model c$Stage2Ctx resident & > 115 tok/s & > baseline")
    $L.Add("STAGE 2 SPEED GATE: $(if ($allPass) { 'PASS' } else { 'FAIL' })")
} else {
    $L.Add('G1 K108-v3 c8192 resident & >= 108 tok/s | G2 K108-v3 c16384 resident & > 100 | G3 K112-v3 c8192 resident & > 105')
    $L.Add("STAGE 0 OVERALL: $(if ($allPass) { 'PASS' } else { 'FAIL' })")
}
$L.Add(("total time {0:N1} min" -f ((Get-Date) - $tStart).TotalMinutes))
$L | Set-Content -Path (Join-Path $Root "$($Prefix)_results.txt") -Encoding UTF8
Say "done - $($Prefix)_results.txt"
$L | ForEach-Object { Write-Host $_ }
if (-not $allPass) { exit 1 }
