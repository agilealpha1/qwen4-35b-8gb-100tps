# ptxas_check.ps1 - re-run ninja's exact nvcc command for one CUDA source with -Xptxas -v; print per-kernel resource usage
#   .\ptxas_check.ps1 -Source topk-moe.cu -Filter masked128
param([string]$Source = 'topk-moe.cu', [string]$Filter = '')
$ErrorActionPreference = 'Continue'
$Root  = $PSScriptRoot
$Build = Join-Path $Root 'src\build-sm86'
$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
foreach ($line in (& cmd.exe /s /c "call `"$vsPath\Common7\Tools\VsDevCmd.bat`" -arch=amd64 -host_arch=amd64 -no_logo >nul 2>&1 && set")) {
    if ($line -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:\$($Matches[1])" -Value $Matches[2] }
}
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + $env:Path
Push-Location $Build
$obj = (& ninja -t targets all | Select-String "$([regex]::Escape($Source))\.obj" | Select-Object -First 1).ToString().Split(':')[0]
$cmd = (& ninja -t commands $obj | Select-Object -Last 1)
$tmp = Join-Path $env:TEMP "ptxas_check_$([IO.Path]::GetFileNameWithoutExtension($Source)).obj"
$cmd = ($cmd -replace ' -o \S+', " -o `"$tmp`"") + ' -Xptxas -v'
$out = & cmd.exe /s /c $cmd 2>&1 | ForEach-Object { "$_" }
Pop-Location
$out | Set-Content -Path (Join-Path $Root ("logs\ptxas_raw_" + [IO.Path]::GetFileNameWithoutExtension($Source) + ".txt")) -Encoding utf8
# ptxas prints "Compiling entry function 'X'" then "Used N registers, ... stack, spill stores/loads" lines
$cur = ''
foreach ($l in $out) {
    if ($l -match "Compiling entry function '([^']+)'") { $cur = $Matches[1] }
    elseif ($l -match 'bytes stack frame|Used \d+ registers') {
        if (-not $Filter -or $cur -match $Filter) { "{0}`n    {1}" -f $cur, $l.Trim() }
    }
}
if ($LASTEXITCODE) { "nvcc exit $LASTEXITCODE"; $out | Select-Object -Last 20 }
