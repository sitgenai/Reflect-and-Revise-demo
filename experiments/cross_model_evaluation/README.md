# 跨模型 Reflect-and-Revise 独立复现

Llama 3.1 8B 和 Gemma 3 12B 各自使用原 100 篇 Venus 优化作文、初始 Rubric 和原五轮配置。独立优化的入口是 `independent.py`，调用原 `inference.optimize()`。已安装模型的 digest、量化和有效上下文会写入配置。每次只启动一个模型。Gemma 需要单独确认。

[既有 GPU Benchmark](runs/benchmark-20261117-02/Benchmark结果报告.md) 显示本机双模型共驻失败。可使用 `benchmark.py --check-inputs` 离线校验原始数据、Rubric 和代码指纹。

## 运行与监控

从项目根目录的 PowerShell 执行。创建新运行时使用唯一 ID，先通过同名预检，再注册 Windows Task Scheduler 任务。任务依赖当前 Windows 账号保持登录与 Ollama 服务可用。关闭 Codex 或日志查看窗口不会停止计划任务。

```powershell
$exp = Join-Path (Get-Location) 'experiments/cross_model_evaluation'
$id = 'llama-venus-five-20261117'
$run = Join-Path $exp "runs/$id"

# 读取状态、轮次、调用计数及最近更新时间
Get-Content (Join-Path $run 'progress.json') -Raw | ConvertFrom-Json
Get-Content (Join-Path $run 'run.log') -Tail 30 -Wait
Get-ScheduledTask -TaskName "ReflectRevise-$id"
Get-ScheduledTaskInfo -TaskName "ReflectRevise-$id"
ollama ps
nvidia-smi
```

在另一窗口检查 `progress.json` 的 `last_new_call_utc` 与 `updated_utc`，并和任务状态及 GPU 利用率对照。长 Prompt、一次修订、加载、断点回放及传输重试都可能产生短暂停顿。调用数是逻辑请求与记录的失败，HTTP 客户端内部重试可能增加底层请求数。 `estimated_total_calls=22356` 是与 Qwen 候选数相同的估计。

## 安全停止与恢复

```powershell
# 写入停止标记，等待当前在途请求结束
New-Item -ItemType File -Path (Join-Path $run 'STOP')
Get-Content (Join-Path $run 'progress.json') -Raw

# 等状态为 stopped 且计划任务退出后，移除单个标记并续跑
Remove-Item -LiteralPath (Join-Path $run 'STOP')
& (Join-Path $exp 'start_independent.ps1') -RunId $id -Model llama3.1:8b -Resume
```

续跑核对模型、Ollama 配置、代码和源数据。在已提交轮次之后重新进入中断轮，保留旧轮目录于 `incomplete/`。SQLite 请求日志按轮次、调用次序与完整请求指纹回放已落盘的响应。不同指纹会立即中止。若中断发生在服务已返回且客户端尚未持久化结果之间，那个请求可能重新发送。 `requests.sqlite3` 同时保留原始修订响应和终止性请求错误。

每轮的 `metrics.json` 对应实际获选评分块，`checkpoint.json` 保存全局最佳及下一轮。运行完成后自动生成 `实验报告.md` 与 `逐轮趋势.svg`。 `runs/` 保存在本机并由 Git 忽略。
