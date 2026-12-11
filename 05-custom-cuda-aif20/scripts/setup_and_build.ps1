# =============================================================================
# setup_and_build.ps1 - Stage 0: minimal Windows sm_86 toolchain + llamAmpere v0.8.2.2 + 01_vram_floor.patch
#
#   cd C:\hackpapers\llamAmpere-custom
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\setup_and_build.ps1 -Install        # once: VS 2022 Build Tools (VC only), CUDA 12.9, CMake, Ninja (UAC prompts)
#   .\setup_and_build.ps1                 # clone (if missing) + patch + configure + build sm_86 only (-j 4)
#   .\setup_and_build.ps1 -Clean          # wipe build-sm86 first
#
# Output: bin\sm86\llama-server.exe, llama-quantize.exe, llama-bench.exe (+ CUDA runtime DLLs), logs\build_*.log
#
# RAM rule: 16 GB host -> never more than -j 4 (mmvq.cu / fattn instances each take 2-3 GB in cicc/ptxas).
# =============================================================================
param(
    [switch]$Install,
    [switch]$Clean,
    [switch]$Tests,                      # also build test-backend-ops (CUDA vs CPU op checks)
    [string]$Tag         = 'v0.8.2.2',
    [string]$CudaVersion = '12.9',       # newest 12.x on winget; 12.8 also fine (-CudaVersion 12.8)
    [int]   $Jobs        = 4
)
# 'Continue': PS 5.1 turns native stderr under 2>&1 into terminating errors with 'Stop'; every step checks $LASTEXITCODE.
$ErrorActionPreference = 'Continue'
$ProgressPreference    = 'SilentlyContinue'
$Root    = $PSScriptRoot
$Src     = Join-Path $Root 'src'
$Build   = Join-Path $Src  'build-sm86'
$BinOut  = Join-Path $Root 'bin\sm86'
$Logs    = Join-Path $Root 'logs'
$Patches = @((Join-Path $Root 'patches\01_vram_floor.patch'), (Join-Path $Root 'patches\02_topk_moe_masked128.patch'), (Join-Path $Root 'patches\03_aif20.patch'))
$Targets = @('llama-server', 'llama-quantize', 'llama-bench', 'llama-imatrix', 'llama-perplexity')
if ($Tests) { $Targets += 'test-backend-ops', 'test-aif20' }
foreach ($d in $Logs, $BinOut) { New-Item -ItemType Directory -Force -Path $d | Out-Null }
if ($Jobs -gt 4) { Write-Host "   -Jobs $Jobs is unsafe with 16 GB RAM (mmvq.cu OOM) - clamping to 4" -ForegroundColor Yellow; $Jobs = 4 }

function Say($m)  { Write-Host "== $m" -ForegroundColor Cyan }
function Fail($m) { Write-Host "FAIL: $m" -ForegroundColor Red; exit 1 }
function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
    $env:CUDA_PATH = [Environment]::GetEnvironmentVariable('CUDA_PATH', 'Machine')
}
$Git = 'C:\Program Files\Git\cmd\git.exe'
if (-not (Test-Path $Git)) { $Git = (Get-Command git -ErrorAction SilentlyContinue).Source }
if (-not $Git) { Fail 'git not found' }

# ----------------------------------------------------------------------------- 1. toolchain (-Install)
function Winget-Install([string]$id, [string[]]$extra) {
    Write-Host "   winget install $id $($extra -join ' ')"
    & winget install --id $id -e --accept-package-agreements --accept-source-agreements --disable-interactivity @extra
    # 0 = ok, -1978335189 (0x8A15002B) = already installed / no newer version
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne -1978335189) { Fail "winget install $id exited $LASTEXITCODE" }
}
if ($Install) {
    Say 'installing minimal toolchain (UAC prompts expected; no VS IDE)'
    Winget-Install 'Microsoft.VisualStudio.2022.BuildTools' @('--override',
        '--quiet --wait --norestart --nocache --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended')
    # CUDA: toolkit components only (no display driver - keep 621.24). nsight_compute is for the Stage 2 ncu gate.
    $v = $CudaVersion
    $comps = @('nvcc', 'cudart', 'cublas', 'cublas_dev', 'thrust', 'nvrtc', 'nvrtc_dev', 'nvml_dev', 'nvtx',
               'cuobjdump', 'nvdisasm', 'nvprune', 'cupti', 'cuda_profiler_api', 'nsight_compute') | ForEach-Object { "${_}_$v" }
    Winget-Install 'Nvidia.CUDA' @('--version', $v, '--override', ('-s ' + ($comps -join ' ')))
    Winget-Install 'Kitware.CMake' @()
    Winget-Install 'Ninja-build.Ninja' @()
    Refresh-Path
}
Refresh-Path

# ----------------------------------------------------------------------------- 2. locate MSVC + import VsDevCmd env
Say 'locating MSVC (vswhere)'
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Fail 'vswhere.exe not found - run .\setup_and_build.ps1 -Install first' }
$vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsPath) { Fail 'no VS 2022 install with VC x64 tools - run -Install' }
$vsDev = Join-Path $vsPath 'Common7\Tools\VsDevCmd.bat'
$vcvars = Join-Path $vsPath 'VC\Auxiliary\Build\vcvars64.bat'
$envBat = $(if (Test-Path $vsDev) { "`"$vsDev`" -arch=amd64 -host_arch=amd64 -no_logo" } elseif (Test-Path $vcvars) { "`"$vcvars`"" } else { $null })
if (-not $envBat) { Fail "neither VsDevCmd.bat nor vcvars64.bat under $vsPath" }
Write-Host "   $vsPath"
$envDump = & cmd.exe /s /c "call $envBat >nul 2>&1 && set"
foreach ($line in $envDump) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:\$($Matches[1])" -Value $Matches[2] } }
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { Fail 'cl.exe not on PATH after VsDevCmd' }

# ----------------------------------------------------------------------------- 3. locate CUDA, cmake, ninja
$cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v$CudaVersion"
if (-not (Test-Path "$cudaRoot\bin\nvcc.exe")) {
    $cand = Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory -Filter 'v12.*' -ErrorAction SilentlyContinue |
            Where-Object { Test-Path "$($_.FullName)\bin\nvcc.exe" } | Sort-Object { [version]($_.Name.TrimStart('v')) } -Descending | Select-Object -First 1
    if (-not $cand) { Fail 'no CUDA 12.x nvcc found - run -Install' }
    $cudaRoot = $cand.FullName
}
$env:CUDA_PATH = $cudaRoot
$env:Path = "$cudaRoot\bin;$env:Path"
$nvcc = "$cudaRoot\bin\nvcc.exe"
foreach ($t in 'cmake', 'ninja') { if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { Fail "$t not on PATH - run -Install (or open a new shell)" } }
$nvccVer = ((& $nvcc --version) | Select-String 'release').ToString().Trim()
$clVer   = ((& cl.exe 2>&1) | Select-Object -First 1).ToString().Trim()
Write-Host "   nvcc : $nvccVer`n   cl   : $clVer`n   cmake: $((& cmake --version)[0])`n   ninja: $(& ninja --version)"

# MSVC newer than this nvcc supports? Probe with a 1-line .cu; add -allow-unsupported-compiler only if needed.
Say 'probing nvcc <-> MSVC compatibility'
$probeDir = Join-Path $Logs 'nvcc_probe'; New-Item -ItemType Directory -Force -Path $probeDir | Out-Null
Set-Content -Path "$probeDir\p.cu" -Value '__global__ void k(float *x) { x[threadIdx.x] *= 2.0f; }' -Encoding ascii
$probe = & $nvcc -c -arch=sm_86 -o "$probeDir\p.obj" "$probeDir\p.cu" 2>&1 | Out-String
$allowUnsupported = $false
if ($LASTEXITCODE -ne 0) {
    if ($probe -match 'unsupported Microsoft Visual Studio version') { $allowUnsupported = $true; Write-Host '   MSVC is newer than nvcc supports -> adding -allow-unsupported-compiler' -ForegroundColor Yellow }
    else { Fail "nvcc probe failed:`n$probe" }
} else { Write-Host '   nvcc accepts this MSVC as-is' }

# ----------------------------------------------------------------------------- 4. source + patches
if (-not (Test-Path (Join-Path $Src '.git'))) {
    Say "cloning JakeATX/llamAmpere $Tag"
    & $Git clone --depth 1 --branch $Tag https://github.com/JakeATX/llamAmpere.git $Src
    if ($LASTEXITCODE) { Fail 'git clone failed' }
}
$head = (& $Git -C $Src rev-parse HEAD).Trim()
$tagCommit = (& $Git -C $Src rev-parse "$Tag^{commit}" 2>$null)
Write-Host "   HEAD $head ($Tag -> $tagCommit)"
foreach ($p in $Patches) {
    $name = Split-Path $p -Leaf
    & $Git -C $Src apply --ignore-whitespace --reverse --check $p 2>$null
    if ($LASTEXITCODE -eq 0) { Write-Host "   $name already applied"; continue }
    & $Git -C $Src apply --ignore-whitespace --check $p
    if ($LASTEXITCODE) { Fail "$name does not apply to $Tag" }
    & $Git -C $Src apply --ignore-whitespace $p
    Write-Host "   applied $name"
}

# ----------------------------------------------------------------------------- 5. configure + build (sm_86 only)
if ($Clean -and (Test-Path $Build)) { Say 'cleaning build-sm86'; Remove-Item -Recurse -Force $Build }
$cudaFlags = '-Xcompiler=/bigobj -Xcompiler=/Zm200 -Wno-deprecated-gpu-targets'
if ($allowUnsupported) { $cudaFlags += ' -allow-unsupported-compiler' }
Say "configure (CUDA flags: $cudaFlags)"
$cfgLog = Join-Path $Logs 'build_configure.log'
$cmakeArgs = @('-S', $Src, '-B', $Build, '-G', 'Ninja',
    '-DCMAKE_BUILD_TYPE=Release', '-DGGML_CUDA=ON', '-DCMAKE_CUDA_ARCHITECTURES=86',
    '-DLLAMA_CURL=OFF', '-DLLAMA_OPENSSL=OFF', '-DBUILD_SHARED_LIBS=OFF',
    "-DLLAMA_BUILD_TESTS=$(if ($Tests) { 'ON' } else { 'OFF' })", '-DLLAMA_BUILD_EXAMPLES=OFF',
    "-DCMAKE_CUDA_COMPILER=$($nvcc -replace '\\','/')",
    "-DCMAKE_CUDA_FLAGS=$cudaFlags")
& cmake @cmakeArgs 2>&1 | Tee-Object -FilePath $cfgLog
if ($LASTEXITCODE) { Fail "cmake configure failed - see $cfgLog" }

Say "build $($Targets -join ', ') with -j $Jobs (first build ~45-90 min)"
$bLog = Join-Path $Logs 'build_compile.log'
$t0 = Get-Date
& cmake --build $Build --config Release --target @Targets -j $Jobs 2>&1 | Tee-Object -FilePath $bLog
if ($LASTEXITCODE) { Fail "build failed - see $bLog (if cicc/ptxas died with no message it is RAM: retry with -Jobs 2)" }
Write-Host ("   build time {0:N1} min" -f ((Get-Date) - $t0).TotalMinutes)

# ----------------------------------------------------------------------------- 6. collect + smoke check
Say "collecting binaries -> $BinOut"
foreach ($t in $Targets) {
    $exe = Get-ChildItem -Recurse -Filter "$t.exe" (Join-Path $Build 'bin') -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $exe) { Fail "$t.exe not produced" }
    Copy-Item $exe.FullName $BinOut -Force
}
Get-ChildItem "$cudaRoot\bin" -Filter '*.dll' | Where-Object { $_.Name -match '^(cudart64|cublas64|cublasLt64)_' } | Copy-Item -Destination $BinOut -Force
$ver = & (Join-Path $BinOut 'llama-server.exe') --version 2>&1 | Out-String
Write-Host $ver.Trim()
if ($ver -notmatch 'CUDA') { Write-Host '   WARNING: --version does not mention CUDA' -ForegroundColor Yellow }
Set-Content -Path (Join-Path $BinOut 'BUILD_INFO.txt') -Value @(
    "llamAmpere $Tag ($head) + $((($Patches | ForEach-Object { Split-Path $_ -Leaf }) -join ', '))",
    "built $(Get-Date -Format 'yyyy-MM-dd HH:mm') | sm_86 only | -j $Jobs | $nvccVer | $clVer",
    "CMAKE_CUDA_FLAGS=$cudaFlags", $ver.Trim())
Say "PASS: Stage 0 build complete -> $BinOut  (next: .\test_stage0.ps1)"
