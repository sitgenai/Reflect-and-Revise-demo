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
.\.venv\Scripts\python.exe -B -m unittest -v test_sub2api test_checkpoint test_venus_reliability test_experiment_paths
Push-Location experiments/cross_model_evaluation
..\..\.venv\Scripts\python.exe -B -m unittest -v test_independent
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
