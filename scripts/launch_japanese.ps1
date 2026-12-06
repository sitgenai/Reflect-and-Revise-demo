param([switch]$Resume)
$ErrorActionPreference='Stop'
$project=Split-Path $PSScriptRoot -Parent
$python=Join-Path (Split-Path $project -Parent) 'Reflect-and-Revise-demo\.venv\Scripts\python.exe'
$worker=Join-Path $PSScriptRoot 'japanese_launch_guard.py'
$control=Join-Path $project 'experiments\gpt-5p6-luna\preflight\jp-global1-control-20261206-01'
$run=Join-Path $project 'experiments\gpt-5p6-luna\optimization\jp-global1-sub2api-20261206-01'
if((git -C $project branch --show-current) -ne 'japanese'){throw '必须在japanese分支启动'}
if(-not (Test-Path -LiteralPath $python)){throw '未找到现有Python环境'}
$active=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python' -and ($_.CommandLine -like '*japanese_launch_guard.py*' -or $_.CommandLine -like '*jp-global1-sub2api-20261206-01*')})
if($active.Count){throw '发现日语实验进程，拒绝重复启动'}
if((Test-Path -LiteralPath $run) -and -not $Resume){throw '实验目录已存在；请检查后显式使用-Resume'}
if($Resume -and -not (Test-Path -LiteralPath (Join-Path $run 'checkpoint.json'))){throw '恢复Checkpoint不存在'}
if([string]::IsNullOrWhiteSpace($env:SUB2API_API_KEY)){
 $secureKey=Read-Host '请输入本机Sub2API API Key（隐藏输入）' -AsSecureString
 $env:SUB2API_API_KEY=[System.Net.NetworkCredential]::new('', $secureKey).Password
 Remove-Variable secureKey
}
if([string]::IsNullOrWhiteSpace($env:SUB2API_API_KEY)){throw 'Key为空'}
if($env:SUB2API_API_KEY.ToCharArray() | Where-Object {[int]$_ -lt 32 -or [int]$_ -eq 127}){throw 'Key包含控制字符'}
$env:SUB2API_BASE_URL='http://127.0.0.1:8080/v1'
$env:SUB2API_PROFILE='codex_oauth'
$env:SUB2API_HTTP_RETRIES='0'
$env:ASYNC_CONCURRENCY='1'
$env:ASYNC_BATCH_SIZE='4'
$env:PYTHONDONTWRITEBYTECODE='1'
[void](New-Item -ItemType Directory -Path $control -Force)
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$stdout=Join-Path $control ("formal-"+$stamp+".stdout.log")
$stderr=Join-Path $control ("formal-"+$stamp+".stderr.log")
$arguments=@('-B','-u','-X','utf8',('"'+$worker+'"'))
if($Resume){$arguments+='--resume'}
$process=Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $project -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
@{launcher_pid=$process.Id;launched_JST=[DateTimeOffset]::Now.ToString('o');stdout=$stdout;stderr=$stderr;output_directory=$run;resume=[bool]$Resume} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $control ("launch-"+$stamp+".json")) -Encoding UTF8
Write-Host ('后台PID: '+$process.Id)
Write-Host ('结果目录: '+$run)
Write-Host ('日志: '+$stdout+' / '+$stderr)
# The monitor inherits no API Key. Restoring the parent variable does not change its environment.
$savedKey=$env:SUB2API_API_KEY
try {
 Remove-Item Env:SUB2API_API_KEY -ErrorAction SilentlyContinue
 Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-NoExit','-File',('"'+(Join-Path $PSScriptRoot 'monitor_japanese.ps1')+'"')) -WindowStyle Normal | Out-Null
} finally {$env:SUB2API_API_KEY=$savedKey;Remove-Variable savedKey}
Write-Host '后台已派发；请通过监控及first_request.json确认实际运行。不会自动重试或重启。'
