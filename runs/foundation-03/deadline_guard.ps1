param([Parameter(Mandatory)][string]$RunDirectory)
$ErrorActionPreference = 'Stop'
$localRun = (Resolve-Path -LiteralPath $RunDirectory).Path
$endTime = [DateTimeOffset]::Parse('2026-12-02T02:04:25Z').UtcDateTime
while ([DateTime]::UtcNow -lt $endTime) {
    $leftMs = [int][Math]::Ceiling(($endTime - [DateTime]::UtcNow).TotalMilliseconds)
    if ($leftMs -gt 0) { Start-Sleep -Milliseconds ([Math]::Min(30000,$leftMs)) }
}
$allProcesses = @(Get-CimInstance Win32_Process)
$wanted = @{}
$roots = @($allProcesses | Where-Object {
    $_.Name -match '^python(w)?\.exe$' -and $_.CommandLine -and
    ($_.CommandLine.Contains($localRun + '\') -or $_.CommandLine.Contains(($localRun -replace '\\','/') + '/')) -and
    $_.CommandLine -match '(?:orrery\.(?:train_lm|posttrain_code|tool_development|tool_agent|sparse_lowrank)|trial_generate\.py|fresh_workspace\.py)'
})
foreach ($proc in $roots) { $wanted[[int]$proc.ProcessId] = $proc }
do {
    $added = 0
    foreach ($proc in $allProcesses) {
        if ($wanted.ContainsKey([int]$proc.ParentProcessId) -and -not $wanted.ContainsKey([int]$proc.ProcessId)) {
            $wanted[[int]$proc.ProcessId] = $proc
            $added++
        }
    }
} while ($added)
$stopped = @()
foreach ($proc in $wanted.Values) {
    $current = Get-CimInstance Win32_Process -Filter ("ProcessId=" + $proc.ProcessId) -ErrorAction SilentlyContinue
    if ($current -and $current.CreationDate -eq $proc.CreationDate -and $current.ExecutablePath -eq $proc.ExecutablePath) {
        Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
        $stopped += [int]$proc.ProcessId
    }
}
[pscustomobject]@{deadline_utc=$endTime.ToString('o');checked_utc=[DateTime]::UtcNow.ToString('o');matched_roots=@($roots).Count;stopped_pids=@($stopped)} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $localRun 'deadline-process-audit.json') -Encoding utf8
