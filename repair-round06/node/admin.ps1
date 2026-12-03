param([ValidateSet('inspect','run-dry','run-eval','run-concurrent','run-latency','status','fetch')][string]$Mode='inspect')
$ErrorActionPreference='Stop'
$common=@'
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$root='C:\NewBuild\workspaces\orrery-ensemble-r06'
'@
$queries=@{
 inspect=@'
[pscustomobject]@{gpu=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present}|Select-Object Name,ConfigManagerErrorCode);busy=@(Get-CimInstance Win32_Process|Where-Object {$_.Name -eq 'python.exe' -and $_.CommandLine -match 'generate_node.py|rocmbench.*(train|bench|cycle)'}|Select-Object ProcessId)}|ConvertTo-Json -Depth 4 -Compress
'@
 status=@'
$tails=@{};foreach($k in 'dryrun','eval','concurrent','latency'){$tails[$k]=@{log=@(Get-Content -Tail 2 "$root\$k.stdout" -ErrorAction SilentlyContinue|ForEach-Object {[string]$_});complete=(Test-Path "$root\$k\generation.json")}}
[pscustomobject]@{tails=$tails;processes=@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'generate_node.py'}|Select-Object ProcessId)}|ConvertTo-Json -Depth 5 -Compress
'@
 fetch=@'
foreach($k in 'dryrun','eval','concurrent','latency'){foreach($n in 'generation.json','candidates.jsonl'){$p="$root\$k\$n";if(Test-Path $p){$b=[IO.File]::ReadAllBytes($p);@{run=$k;name=$n;data=[Convert]::ToBase64String($b)}|ConvertTo-Json -Compress}};foreach($n in 'stdout','stderr'){$p="$root\$k.$n";if(Test-Path $p){try{$b=[IO.File]::ReadAllBytes($p);@{run=$k;name=$n+'.log';data=[Convert]::ToBase64String($b)}|ConvertTo-Json -Compress}catch{}}}}
'@
}
if($Mode.StartsWith('run-')){
 $tag=@{'run-dry'='dryrun';'run-eval'='eval';'run-concurrent'='concurrent';'run-latency'='latency'}[$Mode]
 $args=if($tag -eq 'dryrun'){"--tag dryrun --public old-public.json --limit 1"}elseif($tag -eq 'concurrent'){"--tag concurrent --public concurrent-public.json"}elseif($tag -eq 'latency'){"--tag latency --public prepared-public.json"}else{"--tag eval --public prepared-public.json"}
 $body=@'
if(Test-Path "$root\TAG"){throw 'Run folder already exists'}
$cards=@(Get-CimInstance Win32_PnPEntity -Filter "PNPClass='Display'"|Where-Object {$_.Present -and $_.Name -eq 'AMD Radeon RX 9060 XT'})
if($cards.Count -ne 1 -or $cards[0].ConfigManagerErrorCode -ne 0){throw '9060 unavailable'}
if(@(Get-CimInstance Win32_Process -Filter "Name='python.exe'"|Where-Object {$_.CommandLine -match 'generate_node.py|rocmbench.*(bench|train|cycle)'}).Count){throw 'GPU worker already present'}
$p=Start-Process 'C:\rocmbench\venv\Scripts\python.exe' -ArgumentList '-I','-u',"$root\generate_node.py",'ARGS' -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root\TAG.stdout" -RedirectStandardError "$root\TAG.stderr"
$null=$p.Handle;$p.WaitForExit();$rc=$p.ExitCode
Get-Content -Tail 2 "$root\TAG.stdout"
if($rc -ne 0){Get-Content -Tail 6 "$root\TAG.stderr"}
exit $rc
'@
 $q=$common+"`n"+$body.Replace('TAG',$tag).Replace('ARGS',$args)
}else{$q=$common+"`n"+$queries[$Mode]}
$e=[Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes('& ([ScriptBlock]::Create([Console]::In.ReadToEnd()))'))
$q|& ssh -T -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10 -o ServerAliveInterval=20 node1 "powershell -NoProfile -NonInteractive -EncodedCommand $e"
exit $LASTEXITCODE
