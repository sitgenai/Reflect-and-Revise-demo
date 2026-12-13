param([switch]$Resume)
$ErrorActionPreference='Stop'
$project=Split-Path $PSScriptRoot -Parent
$python=Join-Path (Split-Path $project -Parent) 'Reflect-and-Revise-demo\.venv\Scripts\python.exe'
$control=Join-Path $project 'experiments\gpt-5p6-luna\preflight\luna-independent-sub2api-20261214-01'
if((git -C $project branch --show-current) -ne 'japanese'){throw 'Expected japanese branch'}
if(-not(Test-Path -LiteralPath $python)){throw 'Existing Python environment not found'}
$active=@(Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^python' -and $_.CommandLine -like '*independent_suite.py*' -and $_.CommandLine -notlike '*--monitor*'})
if($active.Count){throw 'An independent evaluation worker already exists'}
if((Test-Path -LiteralPath $control) -and -not $Resume){throw 'Suite exists; inspect it and explicitly use -Resume'}
if($Resume -and -not(Test-Path -LiteralPath $control)){throw 'Suite directory does not exist'}
if([string]::IsNullOrWhiteSpace($env:SUB2API_API_KEY)){
 $secureKey=Read-Host 'Enter local Sub2API API Key (hidden)' -AsSecureString
 $env:SUB2API_API_KEY=[System.Net.NetworkCredential]::new('', $secureKey).Password
 Remove-Variable secureKey
}
if([string]::IsNullOrWhiteSpace($env:SUB2API_API_KEY)){throw 'Empty API Key'}
if($env:SUB2API_API_KEY.ToCharArray() | Where-Object {[int]$_ -lt 32 -or [int]$_ -eq 127}){throw 'API Key contains control characters'}
$env:SUB2API_BASE_URL='http://127.0.0.1:8080/v1'
$env:SUB2API_PROFILE='codex_oauth'
$env:SUB2API_HTTP_RETRIES='0'
$env:ASYNC_CONCURRENCY='1'
$env:ASYNC_BATCH_SIZE='4'
$env:PYTHONDONTWRITEBYTECODE='1'
# Keep launcher logs outside the suite lock directory; the Python worker creates that directory exclusively.
$logs=Join-Path $project 'experiments\gpt-5p6-luna\preflight'
[void](New-Item -ItemType Directory -Path $logs -Force)
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$stdout=Join-Path $logs ("independent-"+$stamp+".stdout.log")
$stderr=Join-Path $logs ("independent-"+$stamp+".stderr.log")
$arguments=@('-B','-u','-X','utf8',('"'+(Join-Path $project 'independent_suite.py')+'"'))
if($Resume){$arguments+='--resume'}
$process=Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $project -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
Write-Host ('Dispatched worker PID: '+$process.Id)
Write-Host ('Console logs: '+$stdout+' / '+$stderr)
Write-Host ('Suite state: '+$control)
$savedKey=$env:SUB2API_API_KEY
try {
 Remove-Item Env:SUB2API_API_KEY -ErrorAction SilentlyContinue
 Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-NoExit','-File',('"'+(Join-Path $PSScriptRoot 'monitor_independent.ps1')+'"')) -WindowStyle Normal | Out-Null
} finally {$env:SUB2API_API_KEY=$savedKey;Remove-Variable savedKey}
Write-Host 'Check the monitor for actual progress. No automatic restart or HTTP retry.'
