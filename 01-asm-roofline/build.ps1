# =============================================================================
# build.ps1 - one-command build & run for the Q4_0 GEMV roofline benchmark
#
#   powershell -ExecutionPolicy Bypass -File .\build.ps1            # build + run
#   powershell -ExecutionPolicy Bypass -File .\build.ps1 -Install   # winget-install NASM + LLVM-MinGW first
#   powershell -ExecutionPolicy Bypass -File .\build.ps1 -NoRun     # build only
#
# Toolchain: NASM (win64 COFF) + clang from LLVM-MinGW (self-contained headers,
# libs and linker - no Visual Studio).  Falls back to MinGW-w64 gcc.
# =============================================================================
param([switch]$Install, [switch]$NoRun)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$pkgs = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages"

function Find-Tool([string]$name, [string[]]$globs, [scriptblock]$ok = { $true }) {
    $cands = @()
    $cmd = Get-Command $name -ErrorAction SilentlyContinue
    if ($cmd) { $cands += $cmd.Source }
    foreach ($g in $globs) { $cands += (Get-ChildItem $g -ErrorAction SilentlyContinue | ForEach-Object FullName) }
    foreach ($c in $cands) { if (& $ok $c) { return $c } }
    return $null
}
# clang must target MinGW (windows-gnu); an MSVC-target clang would need Visual Studio's libs.
$isMingwClang = { param($p) (& $p --version | Out-String) -match 'windows-gnu|mingw' }

function Find-All {
    $script:nasm  = Find-Tool 'nasm'  @("$env:ProgramFiles\NASM\nasm.exe", "$env:LOCALAPPDATA\bin\NASM\nasm.exe", "$pkgs\*NASM*\*\nasm.exe")
    $script:clang = Find-Tool 'clang' @("$pkgs\MartinStorsjo.LLVM-MinGW*\*\bin\clang.exe") $isMingwClang
    $script:gcc   = Find-Tool 'gcc'   @("$pkgs\BrechtSanders.WinLibs*\mingw64\bin\gcc.exe", "C:\msys64\ucrt64\bin\gcc.exe")
}
Find-All

if ($Install -and (-not $nasm -or -not ($clang -or $gcc))) {
    $wg = @('-e', '--silent', '--accept-source-agreements', '--accept-package-agreements')
    if (-not $nasm)             { winget install --id NASM.NASM @wg }
    if (-not ($clang -or $gcc)) { winget install --id MartinStorsjo.LLVM-MinGW.UCRT @wg }
    Find-All
}
if (-not $nasm)             { throw "nasm not found - rerun with -Install (or: winget install NASM.NASM)" }
if (-not ($clang -or $gcc)) { throw "no MinGW clang/gcc found - rerun with -Install (or: winget install MartinStorsjo.LLVM-MinGW.UCRT)" }

# Put the compiler's bin dir first so it finds its own linker / runtime DLLs.
$cc = if ($clang) { $clang } else { $gcc }
$env:PATH = (Split-Path $cc) + ';' + $env:PATH

Write-Host "== toolchain" -ForegroundColor Cyan
& $nasm -v
& $cc --version | Select-Object -First 1

Write-Host "== assemble q4_gemv.asm" -ForegroundColor Cyan
& $nasm -f win64 -o q4_gemv.obj q4_gemv.asm
if ($LASTEXITCODE) { throw "nasm failed" }

# Auto-vectorisation is disabled so the scalar C reference really is scalar;
# all SIMD in this benchmark lives in the hand-written assembly.
$novec = if ($clang) { @('-fno-vectorize', '-fno-slp-vectorize') } else { @('-fno-tree-vectorize') }
Write-Host "== compile bench.c + link" -ForegroundColor Cyan
& $cc -std=c99 -O3 @novec -Wall -Wextra -o bench.exe bench.c q4_gemv.obj
if ($LASTEXITCODE) { throw "compile/link failed" }
Write-Host "built bench.exe" -ForegroundColor Green

if (-not $NoRun) {
    Write-Host "== run (takes ~1 minute; output also saved to results.txt)" -ForegroundColor Cyan
    & .\bench.exe | Tee-Object -Variable out
    $code = $LASTEXITCODE
    $out | Set-Content -Encoding ascii results.txt
    if ($code) { throw "bench.exe exited with code $code" }
}
