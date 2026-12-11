# Stage 2 hybrid K116: prune K116-v3 -> imatrix -> AIF20 on $Layers -> speed gate -> PPL gate
param([string]$Layers = '10-33')
$ErrorActionPreference = 'Continue'
$Root = $PSScriptRoot; Set-Location $Root
$Bench = 'C:\hackpapers\llamAmpere-bench'; $M = "$Bench\models"; $Pe = "$Bench\prune_en"
$Py  = 'C:\hackpapers\Video Projects\tools\windows-production\venv\Scripts\python.exe'
$Bin = "$Root\bin\sm86"; $Ple = "$M\qwen4_ple_iq4_nl.gguf"
$cuda = (Get-ChildItem 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA' -Directory -Filter 'v12.*' | Sort-Object Name -Descending | Select-Object -First 1).FullName
$env:Path = "$cuda\bin;$env:Path"
function Say($m) { "== $(Get-Date -Format HH:mm:ss) $m" }
$src = "$M\Qwen4-35B-A3B-ATX-EN-Only-K116-v3.gguf"
$dst = "$M\Qwen4-35B-A3B-ATX-EN-Only-K116-AIF20h.gguf"
$imx = "$Root\data\imatrix_k116_en.gguf"

if (-not (Test-Path $src)) {
    Say 'prune K116-v3'
    Push-Location $Pe
    & $Py -I prune_gguf.py --stats expert_stats_v3_k120.json --k 116 --name 'Qwen4-35B-A3B-ATX-EN-Only-K{k}-v3.gguf' *>&1 | ForEach-Object { "$_" } | Out-File "$Root\logs\prune_k116.log" -Encoding utf8
    Pop-Location
    if (-not (Test-Path $src)) { throw 'prune failed' }
}
"   K116-v3 size $((Get-Item $src).Length)"
if (-not (Test-Path $imx)) {
    Say 'imatrix K116-v3'
    & "$Bin\llama-imatrix.exe" -m $src --ple $Ple -f "$Root\data\imatrix_calib_en.txt" -o $imx -c 512 -ngl 99 -t 12 *>&1 | ForEach-Object { "$_" } | Out-File "$Root\logs\imatrix_k116.log" -Encoding utf8
    if (-not (Test-Path $imx)) { throw 'imatrix failed' }
}
Say "quantize AIF20 layers $Layers"
$env:LLAMA_AIF20_LAYERS = $Layers
& "$Bin\llama-quantize.exe" --allow-requantize --imatrix $imx $src $dst AIF20 14 *>&1 | ForEach-Object { "$_" } | Out-File "$Root\logs\quantize_K116-AIF20h.log" -Encoding utf8
Remove-Item Env:\LLAMA_AIF20_LAYERS
"   converted $(@(Select-String "$Root\logs\quantize_K116-AIF20h.log" -Pattern 'converting to aif20').Count) tensors, size $((Get-Item $dst).Length) (K108-v3 $((Get-Item "$M\Qwen4-35B-A3B-ATX-EN-Only-K108-v3.gguf").Length))"

Say 'speed gate'
& "$Root\test_stage0.ps1" -Stage2 -Stage2Model K116-AIF20h -Rounds 5 *>&1 | ForEach-Object { "$_" } | Out-File "$Root\logs\gate_K116-AIF20h_speed.txt" -Encoding utf8
Get-Content "$Root\stage2_results.txt" | Select-String '^(B|S2) |GATE'
Say 'PPL gate'
& "$Root\test_stage2_quality.ps1" -Configs @('K108-v3_sm86|K108-v3', 'K116-AIF20h|K116-AIF20h') *>&1 | ForEach-Object { "$_" } | Out-File "$Root\logs\gate_K116-AIF20h_quality.txt" -Encoding utf8
Get-Content "$Root\stage2_quality.txt" | Select-String '^K108-v3_sm86 |^K116-AIF20h |^S2Q'
Say 'done'
