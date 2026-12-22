# 岡山大学 global 問1・理解力実験

本地日语任务适配；不声称完全复现原人工评分环境或英文论文的结果。

## 固定数据

- Hugging Face `cl-okayama/jp-univ-essay`，固定commit `8cbf7ff03043fc8c0256f1bc789987eaea14c87e`。
- 原始文件实际为JSON数组；读取后不纠错、不清洗特殊字符、不合并评分维度。
- global问1共328篇，理解力1～5分。随机种子1；按评分配额0/30/51/17/2抽100篇，剩余228篇为测试；无Validation。
- `jp_global1_split.json`记录原始文件、手册、题目来源PDF、Rubric及划分哈希和全部ID。加载时重新核验确定性划分；无重复扩充。
- 题目来源：竹内等2021，附录表A.1（PDF第17页）。Rubric来源：GSK手册图3（PDF第4页），只转录理解力一行；仅移除单元格换行。
- `student_id`及本地essay_id只用于划分、日志和SQLite身份，未拼进HTTP消息。仅发送题目、作文、Rubric，以及修订所需评分理由和分数。

## 许可与限制

- 固定版本README明确CC BY 4.0；保留作者、来源、许可证链接和转换说明。CC BY允许复制及改编，并未专门禁止外部API处理；不能因此保证隐私等其他权利已获授权。
- 依据本次公开HF版本，不将GSK完整付费包的权利条件等同套用或声称已取得其全部材料。手册图3仅用于有出处的研究转录，公开再分发该手册/Rubric须另审。
- 328篇正则扫描未发现邮箱、电话号码、邮编、具体地址或自称姓名/学号标记。这是启发式检查，不是完整匿名性认证，尤其不能排除自然语言中的人名。
- 未取得完整讲义/参考文书。模型只能依据原题、原Rubric与作文评分，无法完全还原人工阅卷上下文。
- 人工1分样本为0；5分总共4篇（训练2/测试2），低频档评价不稳定。人工分数融合过程沿用公开文件，不自行重建评分者标签。

## 算法边界

- T=5 K=3 M=4 B=[4,8,12]；原始错误抽样、Monte Carlo派生种子、重评分、QWK排序、严格大于时更新历史最佳保持原流程。
- 日语Scoring替换语言/单维度说明；原有Reflection/Revision模板不重写，仅在日语请求前加入任务、1～5分及原题；示例沿用包含题目的原结构。
- `Rating:`整数解析与原状态码保持，范围对JP为1～5，英文默认1～6；不把6映射成5。QWK采用1～5标签，MAE仅记录，不参与选择。
- 各轮`metrics.jsonl`记录全部评分调用指标，`metrics.json`区分当轮候选与历史最佳QWK及Rubric哈希。初始与最终Rubric分别通过独立228篇测试，测试集不参与优化。
- SQLite保留原始响应，逻辑身份包含run/轮次/阶段/候选/MC/B/作文/格式次数；新增evaluation阶段隔离测试请求。无网络层exactly-once保证。
- 新JP Checkpoint校验实际源码、数据、划分、Rubric、运行环境及Provider策略；不绕过指纹，不迁移或修改历史英文Checkpoint。旧英文结果可读，旧源码实验恢复须使用匹配源码。
- gpt-5.6-luna使用现有`codex_oauth`策略：原始temperature、seed、输出上限仍记录，但不发送、不声称生效。本地抽样种子1仍有效。

## 离线与运行

Python使用已有 `E:/Reflect-and-Revise-demo/.venv/Scripts/python.exe`，不新建环境。

```powershell
python -B -X utf8 japanese_dataset.py
python -B -X utf8 -m unittest discover -v
```

正式目录：`experiments/gpt-5p6-luna/optimization/jp-global1-sub2api-20261206-01/`。
预检：`scripts/japanese_preflight.py`；最多5次生成（4评分+1修订），HTTP及格式重试0；仅用户另行启动。
正式评分格式最多3次，HTTP重试由环境设0。优化预计22200评分+156修订（假设每次均成功产生候选）；独立初始/最终测试另456评分。不自动串联测试或启动任何实验。

## 测试环境的已知限制

适配前68项测试已有2项因本worktree不含旧Llama/Qwen迁移产物而失败。保留这些检查，不虚构产物。
旧“所有Prompt文件一字不变”测试与本次授权追加日语Prompt不兼容：改为逐项保护全部英文常量、原抽样AST、排序/接受/派生种子表达式，并差分检验英文解析和QWK默认行为。旧迁移工具的严格校验未放宽。

## 2026-12-06 离线验证结果

- 全量 `python -B -X utf8 -m unittest discover -v`：79项，77通过、2失败、0错误、0跳过。两项均在修改前已失败，依赖本worktree缺少的旧Ollama历史文件，不改写或伪造历史产物。
- 日语新增11项覆盖原文/特殊字符、固定配额、泄漏检查、篡改拒绝、1～5解析、QWK/MAE、Prompt不含ID、指纹校验、格式重试、模拟429与SQLite重放、完整228篇独立评价恢复、优化Rubric关联、5次模拟预检链路。
- 英文整个优化循环在排除显式JP分支后与af7299d进行AST比较一致，全部英文Prompt常量保留。
- 修改前已存在的523个数据、实验、报告及英文划分文件SHA256全部相同。正式日语optimization目录尚未创建。所有新增算法测试都在临时目录模拟运行；没有真实生成请求。
- 固定原始JSON SHA256：`cc29d0144c0e285ec7b6b62582d0cff76d4a4c474d1884b9b80ca4bf9e876634`。
- 固定划分SHA256：`f39e8ef104dbd4d6ecb82df5a681e7a4073c38f92aadeacfa35122d033073b8b`。
- Rubric SHA256：`a17f3e9b7cf25a85d182e6de6b176fd5100c7209128ce45221215bca6a5261aa`。

## 启动命令（本轮未执行）

```powershell
Set-Location 'E:\Reflect-and-Revise-sub2api'
$py = 'E:\Reflect-and-Revise-demo\.venv\Scripts\python.exe'
$env:SUB2API_BASE_URL = 'http://127.0.0.1:8080/v1'
$env:SUB2API_PROFILE = 'codex_oauth'
$env:SUB2API_HTTP_RETRIES = '0'
$env:ASYNC_CONCURRENCY = '1'
$env:ASYNC_BATCH_SIZE = '4'
# SUB2API_API_KEY需在本终端安全设置；不要写入脚本。

# 可选真实预检，最多5请求；与正式优化目录隔离
& $py -B -X utf8 scripts/japanese_preflight.py --provider sub2api --model_name gpt-5.6-luna --model_id gpt-5p6-luna --run_id jp-global1-preflight-sub2api-20261206-01

# 正式优化
$runArgs = @(
  '--dataset','JP_GLOBAL1','--provider','sub2api',
  '--model_name','gpt-5.6-luna','--model_id','gpt-5p6-luna',
  '--seed_prompt','expert','--optimize_method','base','--with_rationale','True',
  '--train_size','100','--iteration','5','--top_k','3',
  '--monte_carlo_runs','4','--batch_sizes','4','8','12',
  '--sampling','original','--run_id','jp-global1-sub2api-20261206-01'
)
& $py -B -X utf8 -u inference.py @runArgs
# 中断后在同一配置下，仅执行恢复命令
# & $py -B -X utf8 -u inference.py @runArgs --resume

# 正式优化完成后才进行两个独立测试，各228篇（不参与选择Rubric）
$evalArgs = @(
 '--dataset','JP_GLOBAL1','--provider','sub2api',
 '--model_name','gpt-5.6-luna','--model_id','gpt-5p6-luna',
 '--seed_prompt','expert','--method','zero_shot','--with_rationale','True',
 '--train_size','100','--iteration','5','--top_k','3',
 '--monte_carlo_runs','4','--batch_sizes','4','8','12'
)
& $py -B -X utf8 -u evaluate.py @evalArgs --optimize_method no_optimize --run_id jp-global1-baseline-sub2api-20261206-01
& $py -B -X utf8 -u evaluate.py @evalArgs --optimize_method base --optimization_run_id jp-global1-sub2api-20261206-01 --run_id jp-global1-final-sub2api-20261206-01
# 评估中断后重用对应整条命令，末尾追加 --resume
```

上节直接调用Python的命令为前台运行；2026-12-07新增的独立后台入口见下节。
整理前的相关核心离线回归实际命令：`python -B -X utf8 -m unittest test_japanese test_checkpoint test_request_journal test_sub2api test_sub2api_preflight test_venus_reliability -q`，72/72通过。

## 2026-12-07 后台启动与解析修复

- `parse_new_rubric`此前仅特殊处理markdown标签；通用代码块正则将text当正文。现在只移除已知语言信息text/plaintext/markdown/md，保留最后一个代码块、正文及原有未闭合块长度规则。英文无标签和markdown行为保持，带text的英文响应也修复同类缺陷；不修改评分、Prompt或优化选择。
- 保存的真实Preflight原响应离线重解析后，仅移除首行text。新正文SHA256为`807fba5b642ddd08a812aceb8d3fea629378511457f9b9669b8397e67ccd42fc`；没有覆盖原始revision_raw.txt或revised_rubric.txt。正式实验仍从原始专家Rubric开始，绝不把预检修订结果用于初始化。
- 新入口：scripts/launch_japanese.ps1、japanese_launch_guard.py、monitor_japanese.ps1、monitor_japanese.py。沿用英文Luna守护模式，固定JP_GLOBAL1、100/228和既定参数。原英文脚本及产物保持不变。
- 后台worker通过Start-Process隐藏新进程运行，stdout/stderr分文件；Key仅从进程环境继承，不放命令参数或文件。未配置时使用Read-Host安全输入。监控启动时移除其子进程Key环境副本，随后恢复启动终端变量。
- 控制目录：experiments/gpt-5p6-luna/preflight/jp-global1-control-20261206-01；正式结果目录仍为experiments/gpt-5p6-luna/optimization/jp-global1-sub2api-20261206-01。只有实际启动时才创建目录。两者均被experiments/.gitignore覆盖。
- worker以文件锁防重复，检查本机health/认证/模型列表；正式第一条评分核对实际模型、1～5解析及SQLite原始响应哈希。HTTP429/502、content_filter等沿用既有安全停止机制，不自动重试或重启。已在途请求按原journal逻辑尽可能保存。未完成请求无法保证网络exactly-once。
- 保护启动器自身SHA256进入Checkpoint及SQLite配置；提交后Git HEAD变化允许，实际代码或启动器变化仍拒绝恢复。旧英文及Preflight配置不迁移、不放宽。
- 监控每5秒只读SQLite/JSON/JSONL；显示PID、Round/阶段/MC（适用时）、请求数、参考进度、QWK/MAE、Token、unknown与错误尝试。完成/停止后窗口保留；关闭监控不停止worker。异常断电导致没有结束记录时，停止时间标为未知，不编造。
- 进度分母22356为完整候选产生且无格式重试的参考数，不是精确承诺；额外格式尝试和失败网络调用另计。剩余时间按评分和修订各自已观测平均耗时估算，不包含额度等待。跳过候选或提前无误判会改变总数；正常完成显示100%。
- 保留现有实现差异：ASYNC_CONCURRENCY=1限制评分批内请求；三个B的修订仍由原有asyncio.gather同时提交，可能最多3条在途，本轮没有改变这项控制流。监控ETA采用串行工作量参考。

```powershell
Set-Location 'E:\Reflect-and-Revise-sub2api'
# 首次启动（本轮未执行）；如缺Key会隐藏输入，随后自动打开独立监控
.\scripts\launch_japanese.ps1
# 仅中断后恢复，不能与首次启动命令同时执行
.\scripts\launch_japanese.ps1 -Resume
# 仅重新打开监控，不影响实验
powershell.exe -NoProfile -NoExit -File .\scripts\monitor_japanese.ps1
```

2026-12-07只读环境检查：Docker Desktop Linux Engine管道不存在，8080无监听，本机health连接被拒绝；本轮没有启动Docker或实验。自动睡眠AC/DC均为0（从不）。

真实Preflight统计：4次评分合计14.8135971秒，均值3.703399275秒；1次修订21.615476秒；总墙钟36.4742619秒。输入22438（其中缓存16640）、输出1658，全部HTTP200/completed。按22200评分＋156修订串行工作量外推23.77小时；两次228篇独立测试另约0.47小时。Rubric长度从293增至977字符，后续更长输入、B8/B12、输出长度和额度等待使实际时间不确定，不能把24小时作为保证。

全部离线回归：92项，90通过、2项既有历史Ollama产物缺失失败，0错误/跳过；本次新增13项。531个既有数据/实验/报告与英文划分文件SHA256全部未变。PowerShell两份脚本语法错误0。未发送新的生成请求，未Commit或Push。
