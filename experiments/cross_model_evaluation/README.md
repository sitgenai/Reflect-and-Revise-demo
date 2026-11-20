# 跨模型本地实验入口

此目录保存脚本和测试。新结果通过 experiment_paths.py 写入 experiments/<model-id>/<type>/<run-id>/。

- independent.py 提供 Llama3.1 8B、Gemma3 12B 的预检、串行运行、SQLite 回放和报告。其他 Ollama 模型可经根目录 inference.py 指定模型与路径 ID。
- benchmark.py 从固定历史 Qwen 结果读取数据和 Rubric，并用历史 Git 对象验证代码指纹。--check-inputs 为离线检查。
- 历史 Benchmark 位于 ../_multi/benchmark/benchmark-20261117-02/，历史 Llama 预检和优化位于 ../llama3p1-8b/。
- 新优化与预检使用相同新 run-id，分别写入 optimization 和 preflight。
- 两份旧计划任务已核实无触发器且运行完成，已禁用并保留注册记录。注册新实验时使用新 ID。

从项目根目录运行下列示例。它们会请求本地模型，需另行决定执行时机。

~~~powershell
$exp = Join-Path (Get-Location) 'experiments/cross_model_evaluation'
$id = 'asap2-venus-ollama-20261120-01'
.\.venv\Scripts\python.exe -B (Join-Path $exp 'independent.py') preflight --model llama3.1:8b --id $id
& (Join-Path $exp 'start_independent.ps1') -Model llama3.1:8b -RunId $id
# 同一新实验恢复
& (Join-Path $exp 'start_independent.ps1') -Model llama3.1:8b -RunId $id -Resume
~~~

监控对应优化目录中的 progress.json 与 run.log。写入 STOP 后等待请求结束，确认状态为 stopped 且任务已退出，再移除标记以恢复。SQLite 位于同一优化目录。

离线测试从本脚本目录执行 python -B -m unittest -v test_independent。计划任务仍要求当前用户保持登录。

布局、根入口命令及版本边界见[统一实验目录说明](../../docs/统一实验目录说明.md)。
