param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$RunId,
    [ValidateSet('llama3.1:8b','gemma3:12b')][string]$Model='llama3.1:8b',
    [switch]$Resume,
    [switch]$Worker,
    [switch]$Probe
)
$ErrorActionPreference='Stop'
$project = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$python = Join-Path $project '.venv/Scripts/python.exe'
$run = Join-Path $PSScriptRoot ('runs/' + $RunId)
$task = 'ReflectRevise-' + $RunId
if($Worker){
    Set-Location -LiteralPath $project
    if($Probe){
        & $python -B -c "from pathlib import Path; import os, sys, time; Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(8)" (Join-Path $run 'probe.pid')
        exit $LASTEXITCODE
    }
    $log = Join-Path $run 'run.log'
    $options = @('run','--model',$Model,'--id',$RunId)
    if($Resume){$options += '--resume'}
    & $python -B -u -X utf8 (Join-Path $PSScriptRoot 'independent.py') @options *>> $log
    exit $LASTEXITCODE
}
if($Resume){
    if(!(Test-Path -LiteralPath (Join-Path $run 'checkpoint.json'))){throw 'Missing checkpoint'}
    if(Test-Path -LiteralPath (Join-Path $run 'STOP')){throw 'Remove STOP before resuming'}
}else{
    if(Test-Path -LiteralPath $run){throw 'Run directory already exists'}
    if(!$Probe -and !(Test-Path -LiteralPath (Join-Path ($run+'-preflight') 'passed.json'))){throw 'Missing successful preflight'}
    [IO.Directory]::CreateDirectory($run) | Out-Null
}
$existing = Get-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
if($existing -and $existing.State -in @('Running','Queued')){throw 'Scheduled task is already running'}
$flags = if($Probe){'-Probe'}elseif($Resume){'-Resume'}else{''}
$command = '-NoProfile -NonInteractive -WindowStyle Hidden -File "'+$PSCommandPath+'" -RunId '+$RunId+' -Model '+$Model+' -Worker '+$flags
$action = New-ScheduledTaskAction -Execute (Join-Path $env:SystemRoot 'System32/WindowsPowerShell/v1.0/powershell.exe') -Argument $command -WorkingDirectory $project
$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $task -Action $action -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $task
Get-ScheduledTask -TaskName $task | Select-Object TaskName,State
