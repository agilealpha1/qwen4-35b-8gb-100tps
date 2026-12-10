# =============================================================================
# run_baseline.ps1 - Phase 1: unpruned llamAmpere baseline for Qwen4-35B-A3B on an 8 GB Ampere laptop GPU
#
#   cd C:\hackpapers\llamAmpere-bench
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\run_baseline.ps1                      # download (resumable) + benchmark -> baseline_results.txt
#   .\run_baseline.ps1 -SkipDownload        # benchmark only
#   .\run_baseline.ps1 -Ctx 0               # use the preset's own context (212,992) instead of 32,768
#
# Steps
#   1. Download the llamAmpere Windows release zip (GitHub API), the 12.93 GB ATX 8 GB model and the
#      11.52 GB 4-bit N-gram table (curl.exe, resumable), verify sizes and the model's SHA-256.
#   2. For each config (Top-K = file default / 6 / 4, MTP OFF / ON) start llama-server, send the same
#      ~512-token English + Python prompt, generate 256 tokens, repeat -Reps times (median reported).
#   3. Sample peak VRAM (nvidia-smi) and RAM while each server runs; write baseline_results.txt,
#      baseline_runs.json and the generated text for each config under outputs\.
# =============================================================================
param(
    [switch]$SkipDownload,
    [string]$Tag        = 'v0.8.2',
    [int]   $Ctx        = 32768,     # 0 = keep the preset's context
    [int]   $Reps       = 3,
    [int]   $PromptTokens = 512,
    [int]   $GenTokens  = 256,
    [double]$Temperature = 0.6,
    [int]   $Port       = 8089
)
$ErrorActionPreference = 'Stop'
$ProgressPreference    = 'SilentlyContinue'      # PS 5.1 progress bars slow down web cmdlets a lot
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Set-Location $PSScriptRoot

$Root   = $PSScriptRoot
$Models = Join-Path $Root 'models'
$Dl     = Join-Path $Root 'downloads'
$BinDir = Join-Path $Root "bin\$Tag"
$OutDir = Join-Path $Root 'outputs'
$Logs   = Join-Path $Root 'logs'
foreach ($d in $Models, $Dl, $OutDir, $Logs) { New-Item -ItemType Directory -Force -Path $d | Out-Null }

$ModelFile = Join-Path $Models 'Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf'
$ModelUrl  = 'https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-8GB-2.9bpw-GGUF/resolve/main/Qwen4-35B-A3B-ATX-8GB-2.9bpw.gguf'
$ModelSize = 12926726496
$ModelSha  = 'd94fcf33c9fb27fe6fccf00e5da463231943e1e921acfbcd15045b8ed5e5865d'
$PleFile   = Join-Path $Models 'qwen4_ple_iq4_nl.gguf'
$PleUrl    = 'https://huggingface.co/jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF/resolve/main/qwen4_ple_iq4_nl.gguf'
$PleSize   = 11520260928

function Say($msg) { Write-Host "== $msg" -ForegroundColor Cyan }

# ----------------------------------------------------------------------------- 1. downloads
function Get-Big([string]$url, [string]$dst, [long]$size) {
    if ((Test-Path $dst) -and (Get-Item $dst).Length -eq $size) { Write-Host "   have $(Split-Path $dst -Leaf)"; return }
    Write-Host "   downloading $(Split-Path $dst -Leaf) ($([math]::Round($size/1e9,2)) GB, resumable)"
    & curl.exe -L --fail --retry 10 --retry-delay 5 -C - -o $dst $url
    if ($LASTEXITCODE) { throw "download failed ($LASTEXITCODE): $url" }
    $got = (Get-Item $dst).Length
    if ($got -ne $size) { throw "$dst is $got bytes, expected $size - rerun to resume" }
}

if (-not $SkipDownload) {
    Say "disk space"
    $free = (Get-PSDrive -Name ($Root.Substring(0,1))).Free
    Write-Host ("   {0:N1} GB free" -f ($free/1e9))
    if ($free -lt 30e9) { throw "need ~30 GB free for the model, N-gram table and release zip" }

    Say "llamAmpere $Tag Windows release"
    try   { $rel = Invoke-RestMethod "https://api.github.com/repos/JakeATX/llamAmpere/releases/tags/$Tag" -Headers @{ 'User-Agent' = 'run_baseline' } }
    catch { Write-Host "   $Tag not found, using the latest release"; $rel = Invoke-RestMethod 'https://api.github.com/repos/JakeATX/llamAmpere/releases/latest' -Headers @{ 'User-Agent' = 'run_baseline' } }
    $zips = @($rel.assets | Where-Object { $_.name -match '(?i)win' -and $_.name -match '(?i)\.zip$' })
    if ($zips.Count -eq 0) { throw "release $($rel.tag_name) has no Windows zip. Assets: $(($rel.assets | ForEach-Object name) -join ', ')" }
    $zip = @($zips | Where-Object { $_.name -match '(?i)x64|cuda' })[0]; if (-not $zip) { $zip = $zips[0] }
    $Tag = $rel.tag_name; $BinDir = Join-Path $Root "bin\$Tag"
    Write-Host "   $($rel.tag_name): $($zip.name) ($([math]::Round($zip.size/1e6)) MB)"
    $zipPath = Join-Path $Dl $zip.name
    Get-Big $zip.browser_download_url $zipPath $zip.size
    if (-not (Test-Path (Join-Path $BinDir '.ok'))) {
        Expand-Archive -Force -Path $zipPath -DestinationPath $BinDir
        New-Item -ItemType File -Force -Path (Join-Path $BinDir '.ok') | Out-Null
    }

    Say "model + N-gram table (~24.4 GB total)"
    Get-Big $ModelUrl $ModelFile $ModelSize
    Get-Big $PleUrl   $PleFile   $PleSize
    $okMark = "$ModelFile.sha256.ok"
    if (-not (Test-Path $okMark)) {
        Write-Host "   verifying model SHA-256 (about a minute)"
        $h = (Get-FileHash -Algorithm SHA256 $ModelFile).Hash.ToLower()
        if ($h -ne $ModelSha) { throw "SHA-256 mismatch for $ModelFile : $h" }
        Set-Content -Path $okMark -Value $h
    }
}

# ----------------------------------------------------------------------------- 2. locate server, system info
$server = Get-ChildItem -Recurse -Filter 'llama-server.exe' (Join-Path $Root 'bin') -ErrorAction SilentlyContinue |
          Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $server) { throw "llama-server.exe not found under bin\ - run without -SkipDownload first" }
foreach ($f in $ModelFile, $PleFile) { if (-not (Test-Path $f)) { throw "missing $f" } }
$server = $server.FullName
Say "server: $server"

$gpu  = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader) -join '; '
$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
$cpu  = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
Write-Host "   GPU: $gpu`n   CPU: $cpu`n   RAM: $ramGB GiB"

# ----------------------------------------------------------------------------- helpers: server + HTTP
function Post-Json([string]$path, $body, [int]$timeout = 1800) {
    $json = $body | ConvertTo-Json -Depth 8 -Compress
    $r = Invoke-WebRequest -UseBasicParsing -Method Post -Uri "http://127.0.0.1:$Port$path" -ContentType 'application/json; charset=utf-8' `
                           -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec $timeout
    return ([Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json)
}

function Q([string]$a) { if ($a -match '\s') { '"' + $a + '"' } else { $a } }

function Start-Server([hashtable]$cfg, [bool]$usePreset) {
    $a = @('-m', $ModelFile, '--ple', $PleFile, '--host', '127.0.0.1', '--port', "$Port")
    if ($usePreset) { $a += @('--preset', '8qwen4') }
    else            { $a += @('-c', '212992', '-np', '1', '-fa', 'on', '-ctk', 'sjkvarn4', '-ctv', 'sjkvarn4', '--cpu-moe', '--moe-cache', 'auto') }
    if ($Ctx -gt 0)       { $a += @('-c', "$Ctx") }                       # explicit flags win over the preset
    if (-not $cfg.Mtp)    { $a += @('--spec-type', 'none') }
    if ($cfg.K -gt 0)     { $a += @('--override-kv', "qwen4exp.expert_used_count=int:$($cfg.K)") }
    $tag = $cfg.Id
    $out = Join-Path $Logs "server_$tag.out.log"; $err = Join-Path $Logs "server_$tag.err.log"
    $argLine = ($a | ForEach-Object { Q $_ }) -join ' '
    Set-Content -Path (Join-Path $Logs "server_$tag.cmd.txt") -Value "$server $argLine"
    $p = Start-Process -FilePath $server -ArgumentList $argLine -PassThru -NoNewWindow `
                       -RedirectStandardOutput $out -RedirectStandardError $err
    $t0 = Get-Date
    while ($true) {
        Start-Sleep -Milliseconds 500
        if ($p.HasExited) { return @{ Proc = $null; Err = $err; Out = $out } }
        try {
            $h = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 5
            if ($h.StatusCode -eq 200) { break }
        } catch { }
        if (((Get-Date) - $t0).TotalSeconds -gt 1200) { Stop-Process -Id $p.Id -Force; throw "server did not become ready in 20 min" }
    }
    return @{ Proc = $p; Err = $err; Out = $out; LoadSec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1) }
}

function Log-Text($srv) { ((Get-Content $srv.Err -ErrorAction SilentlyContinue) + (Get-Content $srv.Out -ErrorAction SilentlyContinue)) -join "`n" }

# Background sampler: peak GPU memory (whole card) and minimum available system RAM.
function Start-Sampler([string]$file) {
    Start-Job -ArgumentList $file -ScriptBlock {
        param($file)
        while ($true) {
            $v = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim()
            $m = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2)
            Add-Content -Path $file -Value "$v,$m"
            Start-Sleep -Milliseconds 400
        }
    }
}

function Median([double[]]$x) { $s = @($x | Sort-Object); $n = $s.Count; if ($n -eq 0) { return [double]::NaN }; if ($n % 2) { $s[[int][math]::Floor($n/2)] } else { ($s[$n/2-1] + $s[$n/2]) / 2 } }

# ----------------------------------------------------------------------------- 3. prompt (~512 tokens, English + Python)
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

# ----------------------------------------------------------------------------- 4. benchmark matrix
$configs = @(
    @{ Id = 'k0_mtp0'; K = 0; Mtp = $false }, @{ Id = 'k0_mtp1'; K = 0; Mtp = $true },
    @{ Id = 'k6_mtp0'; K = 6; Mtp = $false }, @{ Id = 'k6_mtp1'; K = 6; Mtp = $true },
    @{ Id = 'k4_mtp0'; K = 4; Mtp = $false }, @{ Id = 'k4_mtp1'; K = 4; Mtp = $true }
)
Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Root*" } | Stop-Process -Force

$usePreset = $true
$prompt = $null; $promptN = 0
$rows = @(); $runs = @()
$idle = [int]((& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | Select-Object -First 1).Trim())

foreach ($cfg in $configs) {
    Say "config $($cfg.Id)  (Top-K $(if ($cfg.K) { $cfg.K } else { 'file default' }), MTP $(if ($cfg.Mtp) { 'ON' } else { 'OFF' }))"
    $sampleFile = Join-Path $Logs "sample_$($cfg.Id).csv"; Remove-Item $sampleFile -ErrorAction SilentlyContinue
    $job = Start-Sampler $sampleFile
    $row = [ordered]@{ Config = $cfg.Id; K = $cfg.K; Mtp = $cfg.Mtp; Status = 'ok' }
    try {
        $srv = Start-Server $cfg $usePreset
        if (-not $srv.Proc -and $usePreset -and ((Log-Text $srv) -match 'unknown card preset')) {
            Write-Host "   this build has no 8qwen4 preset - using the model card's explicit 8 GB flags" -ForegroundColor Yellow
            $usePreset = $false; $srv = Start-Server $cfg $usePreset
        }
        if (-not $srv.Proc) { throw "server exited during load:`n$(((Log-Text $srv) -split "`n" | Select-Object -Last 25) -join "`n")" }
        $log = Log-Text $srv
        $used = if ($log -match 'n_expert_used\s*=\s*(\d+)') { [int]$Matches[1] } else { $null }
        $row.ExpertsUsed = $used; $row.LoadSec = $srv.LoadSec
        if ($cfg.K -gt 0 -and $used -ne $cfg.K) { $row.Status = "override ignored (n_expert_used=$used)" }

        if (-not $prompt) {   # build the ~512-token prompt once, with the model's own chat template + tokenizer
            $n = 20
            while ($true) {
                $content = $intro + "`n`n" + (($codeLines | Select-Object -First $n) -join "`n") + "`n" + $task
                $tpl = Post-Json '/apply-template' @{ messages = @(@{ role = 'user'; content = $content }) }
                $promptN = @((Post-Json '/tokenize' @{ content = $tpl.prompt }).tokens).Count
                if ($promptN -ge $PromptTokens -or $n -ge $codeLines.Count) { break }
                $n += 2
            }
            $prompt = $content
            Set-Content -Path (Join-Path $OutDir 'prompt.txt') -Value $prompt -Encoding UTF8
            Write-Host "   prompt: $promptN tokens (target $PromptTokens)"
        }

        $body = @{ messages = @(@{ role = 'user'; content = $prompt }); max_tokens = $GenTokens; temperature = $Temperature
                   seed = 42; cache_prompt = $false; stream = $false }
        $null = Post-Json '/v1/chat/completions' @{ messages = @(@{ role = 'user'; content = 'Say hello.' }); max_tokens = 16 }  # warm-up
        $pp = @(); $tg = @(); $acc = @(); $gen = @(); $text = ''
        for ($i = 1; $i -le $Reps; $i++) {
            $r = Post-Json '/v1/chat/completions' $body
            $t = $r.timings
            $pp += [double]$t.prompt_per_second; $tg += [double]$t.predicted_per_second; $gen += [int]$t.predicted_n
            if ($cfg.Mtp -and $t.draft_n) { $acc += 100.0 * [double]$t.draft_n_accepted / [double]$t.draft_n }
            $msg = $r.choices[0].message
            $text = "--- reasoning ---`n$($msg.reasoning_content)`n--- answer ---`n$($msg.content)"
            $runs += [pscustomobject]@{ config = $cfg.Id; rep = $i; timings = $t }
            Write-Host ("   rep {0}: prefill {1,8:N1} tok/s   decode {2,7:N2} tok/s   gen {3}{4}" -f $i, $t.prompt_per_second, $t.predicted_per_second, $t.predicted_n,
                        $(if ($cfg.Mtp -and $t.draft_n) { "   MTP accept {0:N1}%" -f (100.0 * $t.draft_n_accepted / $t.draft_n) } else { '' }))
        }
        Set-Content -Path (Join-Path $OutDir "gen_$($cfg.Id).txt") -Value $text -Encoding UTF8
        $row.Prefill = Median $pp; $row.Decode = Median $tg; $row.Accept = $(if ($acc.Count) { Median $acc } else { $null })
        $row.Gen = Median $gen; $row.Excerpt = (($text -replace '\s+', ' ').Trim())
        $srv.Proc.Refresh()
        $row.PeakWsGB  = [math]::Round($srv.Proc.PeakWorkingSet64 / 1GB, 2)
        $row.PeakPrivGB = [math]::Round($srv.Proc.PeakPagedMemorySize64 / 1GB, 2)
        Stop-Process -Id $srv.Proc.Id -Force; $srv.Proc.WaitForExit()
    } catch {
        $row.Status = "FAILED: $($_.Exception.Message)"
        Write-Host "   $($row.Status)" -ForegroundColor Red
        Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$Root*" } | Stop-Process -Force
    } finally {
        Stop-Job $job; Remove-Job $job -Force
        $s = @(Get-Content $sampleFile -ErrorAction SilentlyContinue | Where-Object { $_ -match '^\d+,' })
        if ($s.Count) {
            $row.PeakVramMiB = ($s | ForEach-Object { [int]($_.Split(',')[0]) } | Measure-Object -Maximum).Maximum
            $row.MinFreeRamGB = ($s | ForEach-Object { [double]($_.Split(',')[1]) } | Measure-Object -Minimum).Minimum
        }
    }
    $rows += [pscustomobject]$row
}

# ----------------------------------------------------------------------------- 5. report
$runs | ConvertTo-Json -Depth 8 | Set-Content -Path (Join-Path $Root 'baseline_runs.json') -Encoding UTF8
$L = New-Object System.Collections.Generic.List[string]
$L.Add("llamAmpere unpruned GPU baseline - Qwen4-35B-A3B-ATX-8GB-2.9bpw + qwen4_ple_iq4_nl")
$L.Add("date      : $(Get-Date -Format 'yyyy-MM-dd HH:mm')   llamAmpere: $Tag  ($(if ($usePreset) { '--preset 8qwen4' } else { 'explicit 8 GB flags' }), ctx $(if ($Ctx -gt 0) { $Ctx } else { 'preset default' }))")
$L.Add("hardware  : $gpu | $cpu | $ramGB GiB RAM | idle GPU memory before runs: $idle MiB")
$L.Add("workload  : $promptN-token English+Python prompt, $GenTokens generated tokens, temperature $Temperature, seed 42, median of $Reps runs, prompt cache off")
$L.Add("")
$L.Add(("{0,-9} {1,6} {2,4} {3,11} {4,10} {5,9} {6,5} {7,11} {8,10} {9,10} {10,9}  {11}" -f 'config', 'top-k', 'MTP', 'prefill t/s', 'decode t/s', 'accept %', 'gen', 'peakVRAM MiB', 'peak WS GB', 'peak priv', 'min free', 'status'))
$L.Add(('-' * 120))
foreach ($r in $rows) {
    $L.Add(("{0,-9} {1,6} {2,4} {3,11} {4,10} {5,9} {6,5} {7,11} {8,10} {9,10} {10,9}  {11}" -f $r.Config,
        $(if ($r.ExpertsUsed) { $r.ExpertsUsed } else { '?' }), $(if ($r.Mtp) { 'on' } else { 'off' }),
        $(if ($r.Prefill) { '{0:N1}' -f $r.Prefill } else { '-' }), $(if ($r.Decode) { '{0:N2}' -f $r.Decode } else { '-' }),
        $(if ($r.Accept -ne $null) { '{0:N1}' -f $r.Accept } else { '-' }), $(if ($r.Gen) { $r.Gen } else { '-' }),
        $(if ($r.PeakVramMiB) { $r.PeakVramMiB } else { '-' }), $(if ($r.PeakWsGB) { $r.PeakWsGB } else { '-' }),
        $(if ($r.PeakPrivGB) { $r.PeakPrivGB } else { '-' }), $(if ($r.MinFreeRamGB -ne $null) { '{0:N2}' -f $r.MinFreeRamGB } else { '-' }), $r.Status))
}
$L.Add("")
$L.Add("peakVRAM = whole-card nvidia-smi maximum (includes desktop; idle above). peak WS = llama-server peak working set")
$L.Add("(includes memory-mapped model pages); peak priv = peak private commit; min free = lowest free physical RAM seen (GB).")
$L.Add("")
$L.Add("Output excerpts (first 400 chars; full text in outputs\gen_<config>.txt):")
foreach ($r in $rows) { if ($r.Excerpt) { $L.Add("[$($r.Config)] " + $r.Excerpt.Substring(0, [math]::Min(400, $r.Excerpt.Length))) } }
$L | Set-Content -Path (Join-Path $Root 'baseline_results.txt') -Encoding UTF8
Say "done - baseline_results.txt"
$L | ForEach-Object { Write-Host $_ }
