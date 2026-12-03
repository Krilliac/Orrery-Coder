# Runs the measured 214M-parameter CUDA training configuration on Windows.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$DataDir,
    [Parameter(Mandatory)][string]$TokenizerDir,
    [Parameter(Mandatory)][string]$Out,
    [Parameter(Mandatory)][ValidateRange(1, 2147483647)][int]$Steps,
    [string]$Python = 'python',
    [ValidateSet('adamw', 'muon')][string]$Optimizer = 'adamw',
    [switch]$Fp8,
    [string[]]$TrainingArgs = @()
)

$ErrorActionPreference = 'Stop'
$train = @(
    '--device', 'cuda', '--preset', '1b-core',
    '--data-dir', $DataDir, '--tokenizer-dir', $TokenizerDir, '--out', $Out,
    '--steps', $Steps, '--optimizer', $Optimizer.ToLowerInvariant(), '--compile', '--attn-backend', 'cudnn',
    '--seq-len', '1024', '--batch-size', '16', '--grad-accum', '2'
)
if ($Optimizer -eq 'muon') { $train += @('--muon-lr', '0.001') }
if ($Fp8) { $train += '--fp8' }
& $Python (Join-Path $PSScriptRoot 'train_lm.py') @train @TrainingArgs
exit $LASTEXITCODE
