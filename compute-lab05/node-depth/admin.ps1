param([ValidateSet('inspect','stage','run','status','fetch','fair','head')][string]$Mode='inspect')
$ErrorActionPreference='Stop'
$q=@'
$ProgressPreference='SilentlyContinue'
$ErrorActionPreference='Stop'
$r='C:\NewBuild\workspaces\orrery-depth-r05'
'@
$acts=@{
 inspect=@'
$cards=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode)
$busy=@(Get-CimInstance Win32_Process|Where-Object {($_.Name -eq 'python.exe' -and $_.CommandLine -match 'rocmbench|orrery.*(train|bench)|depth_job') -or $_.Name -match '^llama-(server|bench)\.exe$'}|Select-Object Name,ProcessId)
[pscustomobject]@{cards=$cards;busy=$busy;runExists=(Test-Path $r)}|ConvertTo-Json -Depth 3 -Compress
Get-Content -LiteralPath 'C:\orrery\code\orrery\modeling_orrery.py'|Select-String 'self.norm|return BaseModelOutput|self.trunk|self.final_norm'|Select-Object -Last 15 -ExpandProperty Line
'@
 status=@'
[pscustomobject]@{processes=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'depth_job.py'}|Select-Object ProcessId);tail=@(Get-Content -Tail 4 -LiteralPath "$r\run.log" -ErrorAction SilentlyContinue);complete=(Test-Path "$r\results.json");gpu=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode)}|ConvertTo-Json -Depth 4 -Compress
'@
 run=@'
if(Test-Path "$r\started.json"){throw 'Prior launch exists'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'depth_job.py|rocmbench.*(bench|train|cycle)'}).Count){throw 'GPU job already present'}
$c=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($c.Count -ne 1 -or $c[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
@{utc=[DateTime]::UtcNow.ToString('o');method='fixed direct SSH research';source=(Get-FileHash "$r\depth_job.py").Hash}|ConvertTo-Json|Set-Content "$r\started.json"
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList '-I','-u',"$r\depth_job.py" -WorkingDirectory $r -WindowStyle Hidden -PassThru -Wait -RedirectStandardOutput "$r\run.log" -RedirectStandardError "$r\run.err"
Write-Output "EXIT $($p.ExitCode)"
Get-Content -Tail 2 "$r\run.log"
Get-Content -Tail 4 "$r\run.err"
'@
 fair=@'
if(Test-Path "$r\fair-timing.json"){throw 'Measurement already recorded'}
$c=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($c.Count -ne 1 -or $c[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'fair_timing.py|depth_job.py|rocmbench.*(train|bench|cycle)'}).Count){throw 'GPU research worker already present'}
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList '-I','-u',"$r\fair_timing.py" -WorkingDirectory $r -WindowStyle Hidden -PassThru -RedirectStandardOutput "$r\fair.log" -RedirectStandardError "$r\fair.err"
$null=$p.Handle
$p.WaitForExit()
$rc=$p.ExitCode
Get-Content -Tail 1 "$r\fair.log"
if($rc -ne 0){Get-Content -Tail 5 "$r\fair.err"}
exit $rc
'@
 head=@'
if(Test-Path "$r\head-only.json"){throw 'Measurement already recorded'}
$c=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($c.Count -ne 1 -or $c[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'head_only.py|fair_timing.py|depth_job.py|rocmbench.*(train|bench|cycle)'}).Count){throw 'GPU research worker already present'}
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList '-I','-u',"$r\head_only.py" -WorkingDirectory $r -WindowStyle Hidden -PassThru -RedirectStandardOutput "$r\head.log" -RedirectStandardError "$r\head.err"
$null=$p.Handle;$p.WaitForExit();$rc=$p.ExitCode
Get-Content -Tail 1 "$r\head.log"
if($rc -ne 0){Get-Content -Tail 5 "$r\head.err"}
exit $rc
'@
 fetch=@'
foreach($n in 'results.json','freeze.json','run.err','run.log','started.json','fair-timing.json','fair.log','fair.err','head-only.json','head.log','head.err'){
 if(Test-Path "$r\$n"){$b=[IO.File]::ReadAllBytes("$r\$n");@{name=$n;data=[Convert]::ToBase64String($b)}|ConvertTo-Json -Compress}
}
'@
}
if($Mode -eq 'stage'){
 $files=@{};foreach($n in 'depth_job.py','dev.jsonl','confirmation.jsonl','SEALED.json'){$bytes=[IO.File]::ReadAllBytes((Join-Path $PSScriptRoot $n));$files[$n]=[Convert]::ToBase64String($bytes)}
 $j=($files|ConvertTo-Json -Compress)
 $encoded=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($j))
 $q+="`n"+'if(Test-Path $r){throw "Existing run folder"};[IO.Directory]::CreateDirectory($r)|Out-Null' +"`n"+'$f=ConvertFrom-Json ([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String(' + "'$encoded'"+')));foreach($p in $f.PSObject.Properties){[IO.File]::WriteAllBytes((Join-Path $r $p.Name),[Convert]::FromBase64String($p.Value))}; "STAGED"'
}else{$q+="`n"+$acts[$Mode]}
$e=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes('& ([ScriptBlock]::Create([Console]::In.ReadToEnd()))'))
$q|& ssh -T -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 node1 "powershell -NoProfile -NonInteractive -EncodedCommand $e"
exit $LASTEXITCODE
