﻿$ErrorActionPreference='Stop'
$Host.UI.RawUI.WindowTitle='Luna 日语实验实时监控（只读，每5秒刷新）'
$python=Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) 'Reflect-and-Revise-demo\.venv\Scripts\python.exe' 
try {
 & $python -B -u -X utf8 (Join-Path $PSScriptRoot 'monitor_japanese.py') | ForEach-Object {
  $s=$_|ConvertFrom-Json
  Clear-Host
  Write-Host '========== Luna 日语理解力实验监控 ==========' -ForegroundColor Cyan
  Write-Host ('刷新时间：'+$s.checked_JST+'    每5秒刷新')
  if($s.status -eq 'completed'){
   Write-Host '【实验已完成，最终结果已保留】' -ForegroundColor Green
   Write-Host ('完成时间：'+$s.stopped_JST)
  } elseif($s.status -eq 'running'){
   Write-Host '状态：正在运行' -ForegroundColor Green
  } else {
   Write-Host '【实验未运行 / 已安全停止】' -ForegroundColor Red
   Write-Host ('停止时间：'+$s.stopped_JST) -ForegroundColor Red
   Write-Host ('停止原因：'+$s.reason+'  状态：'+$s.status) -ForegroundColor Red
   if($s.error_type){Write-Host ('监控读取错误：'+$s.error_type) -ForegroundColor Red}
   Write-Host '不会自动重试、恢复或关闭此窗口。' -ForegroundColor Yellow
  }
  Write-Host ('本次启动：'+$s.started_JST)
  if($null -ne $s.elapsed_seconds){Write-Host ('本次进程运行时长：'+[TimeSpan]::FromSeconds([double]$s.elapsed_seconds).ToString('dd\.hh\:mm\:ss'))}
  Write-Host ('累计有效运行时长：'+[TimeSpan]::FromSeconds([double]$s.total_active_seconds).ToString('dd\.hh\:mm\:ss'))
  Write-Host ('实验PID：'+$s.pid+'    进程仍在：'+$s.pid_alive)
  Write-Host ('当前/停止位置：Round '+$s.position.round+' / '+$s.position.stage+' / MC='+$s.position.mc+' / B='+$s.position.batch_size)
  Write-Host ('Checkpoint下一轮：'+$s.checkpoint_next_round)
  Write-Host ('预计请求进度：'+[Math]::Round([double]$s.progress.percent,2)+'%（参考总数22356，不含格式重试）')
  if($s.status -eq 'running') { Write-Host ('预计剩余有效运行时间：'+[TimeSpan]::FromSeconds([double]$s.progress.remaining_seconds).ToString('dd\.hh\:mm\:ss')) }
  Write-Host ('未解决错误：'+$s.progress.unresolved_errors+'；历史失败网络尝试：'+$s.progress.failed_network_attempts)
  Write-Host ('已保存成功逻辑请求：'+$s.saved.completed+'；unknown：'+$s.saved.unknown+'；在途：'+$s.saved.pending)
  Write-Host ('网络响应记录：'+$s.network_response_records+'（含不完整响应；重放不增加网络请求）')
  Write-Host ('累计输入Token：'+$s.tokens.input_tokens+'；其中缓存：'+$s.tokens.cached_tokens+'；输出：'+$s.tokens.output_tokens)
  if($s.latest_metric){
   Write-Host ('最新已完成Round '+$s.latest_metric.round+'：QWK='+$s.latest_metric.qwk+' / MAE='+$s.latest_metric.mae+' / 有效数='+$s.latest_metric.valid_n)
  }
  Write-Host ('历史最佳训练QWK：'+$s.best_qwk)
  Write-Host ('最近请求：HTTP '+$s.last_request.http_status+' / '+$s.last_request.response_status+' / '+$s.last_request.outcome)
  Write-Host ('最近请求耗时：'+$s.last_request.elapsed_s+' 秒')
  if($s.quota){Write-Host ('额度停止记录：'+($s.quota|ConvertTo-Json -Compress -Depth 5)) -ForegroundColor Red}
  Write-Host ('结果位置：'+$s.result_directory)
  Write-Host ''
  Write-Host '此窗口只读监控；关闭窗口不会终止独立实验进程。' -ForegroundColor DarkGray
 }
} catch {
 Write-Host ('监控程序停止：'+$_.Exception.GetType().Name) -ForegroundColor Red
 Write-Host '实验进程未被此窗口操作。' -ForegroundColor Yellow
}