# Sub2API 接入说明

根入口 inference.py 与 evaluate.py 支持 provider=ollama/sub2api。Ollama 仍走原 Chat Completions HTTP 路径，Sub2API 走 llm_provider.py 的 Responses 适配。现有跨模型独立运行器仍专用于 Ollama，GPT 从根入口运行，使用轮级 Checkpoint。

## 配置

在独立 PowerShell 中设置连接地址，使用安全输入取得 Key。不要把 Key 放入命令参数、源码、日志或配置文件。

~~~powershell
$env:SUB2API_BASE_URL = 'http://192.168.0.3:8080/v1'
$secret = Read-Host 'Sub2API API Key' -AsSecureString
$env:SUB2API_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
$env:SUB2API_HTTP_RETRIES = '0'
~~~

实验标识为 --provider sub2api --model_name gpt-5.6-sol --model_id gpt-5p6-sol，run-id 使用 asap2-venus-sub2api-YYYYMMDD-01。输出沿用 experiments/gpt-5p6-sol/<type>/<run-id>/。本轮没有创建正式 GPT 实验。

## 请求与响应契约

原消息角色、顺序及文本转为 Responses input，stream=False。max_tokens 映射为 max_output_tokens，数值不变。temperature、seed、user 按原值发送，未自动删减或回退参数。

标准 Responses 未定义 seed 参数，本地继续把 seed=1 作为代理扩展字段透传，配置记为 unverified_extension。Sub2API 是否支持该扩展及当前模型温度参数，尚需真实 Smoke Test。参数被拒绝时立即报告 HTTP 错误，后续若需改变参数，应先明确记录实验方法差异。

适配器从所有 assistant message 的 output_text 内容块按顺序提取文本，跳过 reasoning 等非文本项，同时兼容顶层 output_text。拒绝失败、未完成、refusal 或非法 JSON 响应。空文本交由原评分格式重试处理。

依据为 [Responses API 文档](https://developers.openai.com/api/reference/resources/responses/methods/create)。真实部署的两次非流式 JSON 请求已成功，当前未实现 SSE。正式参数兼容性仍需单独核实。

## 重试和统计

- Sub2API HTTP 重试由 SUB2API_HTTP_RETRIES 独立控制，默认0，允许0–3。Ollama 的原有重试策略保留。
- 只有显式启用后，限流、指定5xx、连接失败与超时才按指数退避重试。4xx参数/鉴权错误、协议错误、refusal与未完成响应不做传输重试。
- 超时意味着服务器是否完成请求未知。默认停止，以免自动重复生成。启用重试或手动恢复可能造成额外生成或费用。
- API错误从批调用向上传播，不再由评分层转换为三次传输重试。完整但格式不合格或空文本仍按既有 MAX_SCORING_ATTEMPTS=3 处理。
- 根输出目录 transport.jsonl 每个HTTP尝试记录 logical_request_id、请求指纹、HTTP次序、状态、耗时、响应ID/模型及可用usage。统计HTTP尝试数与逻辑调用数时应分别计数。
- 错误记录只保留安全分类，不写原始服务错误正文、请求头或Key。Key从环境临时读取。响应正文若包含当前Key会被拒绝。

## 恢复与回放边界

运行配置记录Provider、Endpoint、请求模型、API类型、传输重试上限、参数映射和未确认的服务版本。Checkpoint还校验llm_provider.py代码指纹，Key不参与配置和请求身份，因此更换Key不改变实验身份。

SQLite请求指纹现在包含Provider、Endpoint、模型、消息和参数。现有Journal及独立运行器已经接入此身份函数，离线测试覆盖跨Provider、Endpoint、模型和参数的隔离。该变化用于新运行，历史SQLite不改写。

GPT根入口使用轮级恢复，尚无GPT请求级SQLite回放入口。中断轮重跑可能重复已经完成但尚未提交的请求，transport.jsonl保留尝试证据。

## 离线测试与真实Smoke Test

~~~powershell
& "..\Reflect-and-Revise-demo\.venv\Scripts\python.exe" -B -X utf8 -m unittest -v tests.test_sub2api tests.test_checkpoint tests.test_venus_reliability tests.test_experiment_paths
Push-Location experiments/cross_model_evaluation
& "..\..\..\Reflect-and-Revise-demo\.venv\Scripts\python.exe" -B -m unittest -v test_independent
Pop-Location
~~~

全部测试使用模拟HTTP/模型响应和临时目录。模拟端到端测试覆盖GPT评分、候选生成、结果保存、完成后恢复及读取对应量表评估。

下一步可另行安排少量训练作文的误判抽样和一次 Rubric 修订验收，先验证正式参数兼容性。使用独立preflight目录、并发1及HTTP重试0，核对解析率、截断状态、调用数及凭据脱敏。未触发误判时应记录修订路径尚未验收，正式100篇与302篇清单继续固定。


## 已完成的真实验收

以下结果来自用户在已配置环境变量的 VS Code PowerShell 中手动运行，均通过现有项目适配层。它们使用空生成参数字典，两次均未携带 seed、temperature、输出上限等可选生成参数。

| 项目 | OK 文本请求 | Venus 单篇评分 |
| --- | --- | --- |
| 请求模型 | gpt-5.6-sol | gpt-5.6-sol |
| HTTP 状态与尝试数 | 200，一次 | 200，一次 |
| 结果 | 返回 OK | 分数及理由格式解析成功 |
| 耗时 | 1.865 秒 | 4.382 秒 |
| 输入 Tokens | 4391 | 5642 |
| 输出 Tokens | 5 | 127 |
| 缓存输入 Tokens | 4224 | 4224 |

评分作文为固定训练清单第 1 篇，essay_id 为 AAAVUP14319000062763，人工参考分为 2，模型分为 4。采用当前专家 Rubric，哈希为 629a38efaed3d96a9ab42000789a8ae2870deb1b7afd1231539049a89e1ff54a。输出符合现有 Rationale / Rating 格式，parse_status=ok、format_ok=true。该样本被高估 2 分，单篇结果用于调用与格式验收。

单篇结果保存在被 Git 忽略的 experiments/gpt-5p6-sol/preflight/asap2-venus-sub2api-20261120-21130201/。文档仅保存汇总，不纳入原始模型回复、传输日志或凭据。

首次尝试曾因 Key 混入控制字符而在请求发送前失败。本次校验在任何 strip 操作前拒绝 U+0000–U+001F 和 U+007F，拒绝空值及纯空白，错误文本不包含 Key。普通首尾空格继续按现有行为去除。

GPT Rubric 修订、正式生成参数兼容性、真实请求级恢复尚未验证。GPT 根入口目前只有轮级 Checkpoint，SQLite 指纹隔离已有离线测试，但尚无 GPT 请求级回放入口。

## 2026-11-25：显式 Codex OAuth 兼容策略

用户提供的服务端证据：Sub2API 0.2.23 的 Codex OAuth Responses 路径，
seed 被上游以 HTTP 400 拒绝；该代理路径会移除 temperature、
max_output_tokens、user。服务端源码本轮未独立核验，证据来源为部署端报告。

仅在显式设置 SUB2API_PROFILE=codex_oauth 时，客户端不发送上述四个字段。
默认 standard 仍透传，不推测其他 Sub2API 上游的能力；接口始终为 /v1/responses。
max_tokens 先映射为 max_output_tokens，再按策略移除。
这不是400后的回退，不会因参数错误重新发送请求。

reliability.py 中原始评分/修订参数保持不变。每次 transport.jsonl 的
parameter_adaptation 分别保存 original_parameters、sent_parameters、
removed_parameters 和原因。运行配置记录策略、无法生效的参数与请求指纹版本。
Key 不进入上述参数记录；日志对当前环境 Key 的 JSON 表示做脱敏。

temperature、seed、输出 Token 上限在该路径均不保证生效。
不得把本地算法随机种子固定解释为服务端生成确定性，也不得声称限制了输出费用。
Token usage 和已知完成/截断状态由服务实际返回，字段缺失表示未知。

请求指纹现在包含原始参数及适配策略/实际参数，即使实际参数相同，
不同原始参数的意图仍分离。Ollama 指纹格式和 HTTP 参数不变。
Sub2API 指纹升级到版本2；历史 Journal 不改写、不迁移或绕过校验。
Provider/Router 文件变化也会触发原有 Checkpoint 源码指纹校验；
旧实验应使用其原代码环境恢复。本轮不宣称旧 Checkpoint 可在新代码下恢复。
新运行必须固定 SUB2API_PROFILE、Endpoint、并发和批大小；改变策略会拒绝恢复。

独立脚本 scripts/sub2api_preflight.py 只执行认证、1次评分、1次修订及
并发1/2/4各4篇评分，共至多14次请求；不执行正式优化，不使用评分格式重试。
同批已发送请求可能在其他请求失败后继续完成。结果写入独立 preflight 目录。
异常长输出以 exceeds_original_output_limit 标记，不截断、不追加请求。
原输出上限只是对照阈值，实际没有强制上限。单次90秒超时不能保证上游停止计费。
若返回 incomplete，Provider 拒绝该响应并记录已知原因；缺少状态时不推断完整性。

小样本估时包含22,200次评分和156次修订，后者保守按串行估算；
正式修订三个分支可并发，评分并发不是全局请求上限。缓存预热、限流、
重评分和整轮恢复均使估计不确定。单篇修订验收不等于B=4/8/12完整验收。

手动命令（在已配置Key的终端；不需要把Key写入文件）：
~~~powershell
Set-Location 'E:\Reflect-and-Revise-demo'
$env:SUB2API_BASE_URL = 'http://192.168.0.4:8080/v1'
$env:SUB2API_PROFILE = 'codex_oauth'
$env:SUB2API_HTTP_RETRIES = '0'
$env:ASYNC_BATCH_SIZE = '4'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -B -X utf8 scripts\sub2api_preflight.py
~~~

本轮代码的离线验证：根目录52项及独立运行器1项，全通过。
首次运行算法保护测试时遇到子进程GIT_CONFIG_COUNT/KEY/VALUE环境不完整，
只在临时测试进程清除该组环境变量后复跑；没有改写Git配置或降低校验要求。

如果并发4不满足目标：第二阶段另行授权，以同一固定8篇对比并发4、6、8，
每种8次、合计24次评分；作为新预算，不由14请求脚本自动执行。
ASYNC_BATCH_SIZE必须至少8，否则单批4篇无法利用并发6/8；
这是工程执行批大小，与算法batch_sizes=[4,8,12]不同。
正式运行若改变工程批大小，应在新run配置中固定，不能对已开始的run随意更改。
上游配置并发10并不保证吞吐、额度或限流能力，第二阶段仍可能无收益。


## 请求级恢复（2026-11-25）

GPT正式入口现采用轮级Checkpoint加SQLite请求Journal，不需要切换运行器。
仅ASAP2 sub2api优化入口启用；独立preflight仍不会启用正式Journal。
requests.sqlite3存原始响应及逻辑位置，transport.jsonl继续记录真实HTTP尝试，
回放不新增HTTP传输行。不要删除数据库或把transport行数当作算法评分数。

一次性旧GPT迁移由 recovery_migration.py 显式执行，要求旧进程已退出、
源码快照存在且旧Checkpoint/证据未变。原Checkpoint/config保存在
recovery_migration_v1/state/，未完成轮次完整移入incomplete/，
不导入或伪造旧请求。migration.json标明完整迁移链。
schema2随后严格校验代码/数据/runtime/并发及数据库config。

恢复仍使用原inference.py参数及--resume，ASYNC_CONCURRENCY=4、
ASYNC_BATCH_SIZE=4、SUB2API_PROFILE=codex_oauth、SUB2API_HTTP_RETRIES=0。
额度耗尽后停止新请求并尽量保存其他在途响应；等待用户确认额度恢复后手动resume。
unknown表示上游可能完成但本地结果未知；手动resume允许重新请求，不能保证只计费一次。
已保存的完整无效格式响应会重放，并由原MAX_SCORING_ATTEMPTS逻辑继续处理。
正常Ctrl+C会尝试排空在途请求；第二次Ctrl+C或强制关闭仍可能留下unknown。
不根据回放耗时重新估计模型推理吞吐。

离线测试：
~~~powershell
& "..\Reflect-and-Revise-demo\.venv\Scripts\python.exe" -B -X utf8 -m unittest -q tests.test_request_journal tests.test_sub2api tests.test_sub2api_preflight tests.test_checkpoint tests.test_venus_reliability tests.test_experiment_paths
Push-Location experiments/cross_model_evaluation
& "..\..\..\Reflect-and-Revise-demo\.venv\Scripts\python.exe" -B -X utf8 -m unittest -q test_independent
Pop-Location
~~~


本轮验收：68项根目录离线测试加1项独立运行器回归，共69项通过。
额外测试只使用临时数据库、模拟HTTP和合成迁移夹具，不依赖GPT私有请求快照。
实际旧运行迁移已完成，Checkpoint schema=2、next_round=1，
SQLite integrity_check=ok，配置与当前源码指纹相符，初始Journal为0条请求。
旧Baseline 5个文件哈希不变；旧Round1的792条评分/12个候选完整归档。
24个旧证据文件迁移前后校验通过。快照、数据库和迁移记录均被实验目录规则忽略。
本轮未发送真实API请求，未运行正式优化，未Commit或Push。
