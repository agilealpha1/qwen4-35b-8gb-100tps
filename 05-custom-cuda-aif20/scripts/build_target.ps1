# build_target.ps1 - incremental build of chosen targets in src\build-sm86 (MSVC env + CUDA, ALWAYS -j <= 4)
#   .\build_target.ps1 ggml-base                     # fast C-only check
#   .\build_target.ps1 llama-quantize,test-aif20
param([Parameter(Position = 0, Mandatory = $true)][string[]]$Targets, [int]$Jobs = 4, [string]$Log = "")
$ErrorActionPreference = 'Continue'
if ($Jobs -gt 4) { $Jobs = 4 }   # mmvq.cu OOMs 16 GB RAM above -j 4
$Root  = $PSScriptRoot
$Build = Join-Path $Root 'src\build-sm86'
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath  = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$envDump = & cmd.exe /s /c "call `"$vsPath\Common7\Tools\VsDevCmd.bat`" -arch=amd64 -host_arch=amd64 -no_logo >nul 2>&1 && set"
foreach ($line in $envDump) { if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:\$($Matches[1])" -Value $Matches[2] } }
$cuda = Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory -Filter 'v12.*' | Sort-Object Name -Descending | Select-Object -First 1
$env:CUDA_PATH = $cuda.FullName; $env:Path = "$($cuda.FullName)\bin;$env:Path"
if (-not $Log) { $Log = Join-Path $Root ("logs\build_" + ($Targets -join '_') + ".log") }
$t0 = Get-Date
& cmake --build $Build --config Release --target @Targets -j $Jobs 2>&1 | Tee-Object -FilePath $Log | Select-String -Pattern 'error|warning C4|FAILED|Linking' | ForEach-Object { $_.Line }
$rc = $LASTEXITCODE
"[build_target] targets=$($Targets -join ',') rc=$rc minutes=$([math]::Round(((Get-Date)-$t0).TotalMinutes,1)) log=$Log"
exit $rc
