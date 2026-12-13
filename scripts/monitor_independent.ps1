$ErrorActionPreference='Stop'
$Host.UI.RawUI.WindowTitle='Luna Independent Test - read-only monitor'
$project=Split-Path $PSScriptRoot -Parent
$python=Join-Path (Split-Path $project -Parent) 'Reflect-and-Revise-demo\.venv\Scripts\python.exe'
& $python -B -u -X utf8 (Join-Path $project 'independent_suite.py') --monitor | ForEach-Object {
 $s=$_ | ConvertFrom-Json
 Clear-Host
 Write-Host '========== Luna Independent Test ==========' -ForegroundColor Cyan
 $color='Red';if($s.status -eq 'running'){$color='Green'};if($s.status -eq 'completed'){$color='Green'}
 Write-Host ('Status: '+$s.status+'  PID: '+$s.pid) -ForegroundColor $color
 Write-Host ('Started UTC: '+$s.started_UTC+'  Ended UTC: '+$s.ended_UTC)
 Write-Host ('Group: '+$s.group+' / 4  '+$s.group_name)
 Write-Host ('Valid scores: '+$s.valid_n+' / 1060  '+[Math]::Round([double]$s.percent,2)+'%')
 Write-Host ('Elapsed this session: '+[TimeSpan]::FromSeconds([double]$s.elapsed_seconds))
 foreach($g in $s.groups){Write-Host ($g.name+' : '+$g.valid_n+' / '+$g.total_n+'  completion marker='+$g.completion_marker)}
 Write-Host ('Input: '+$s.tokens.input+'  Cached subset: '+$s.tokens.cached+'  Output: '+$s.tokens.output)
 Write-Host ('Historical failed attempts: '+$s.errors+'  Unresolved unknown: '+$s.unknown)
 if($s.reason){Write-Host ('Stop reason: '+$s.reason) -ForegroundColor Red}
 if($s.error_type){Write-Host ('Error type: '+$s.error_type) -ForegroundColor Red}
 Write-Host 'Refresh: 5 seconds. No requests or automatic restart. Closing this window does not stop the worker.'
}
