# 英语与日语 Luna 实验完整性核验

核验日期：2026-12-14 JST。只读分析原始文件，SQLite 以 mode=ro 打开，没有运行模型或修改 Checkpoint。

## 数据和文件保护

首次审计对两个优化目录及启动控制目录共 1136 个原有文件做前后 SHA-256 比对，全部一致。两个固定划分清单哈希与运行配置一致，原始数据文件哈希与清单一致。训练/测试ID和规范化文本无交集，日语学生ID也无交集；逐条评分日志中的人工标签与数据源核对一致。英语数据未提供本审计可用的学生唯一标识，因此不能声称额外完成了英语学生级排重。

## 完成判据

### English

运行目录：`experiments/gpt-5p6-luna/optimization/asap2-venus-sub2api-20261129-01/`。

- Baseline及Round 1～5均有完整评分、指标和所选Rubric。Checkpoint next_round=6，phase_status=scored。
- 顶层best_rubric.txt、Checkpoint best_rubric与逐轮历史最佳文本完全相同；最终Top-K包含3项，与Round 5当轮结果核对一致。
- SQLite integrity_check=ok，22356条requests全部completed，当前unknown=0，pending=0。逐条原始响应SHA、结构化身份SHA、逻辑位置键均通过；响应模型均为gpt-5.6-luna。
- 每轮所有完整评分组均为100个固定训练ID、原顺序；评分解析失败0，格式重试0，测试ID进入优化请求0。
- 请求阶段：{"baseline": 100, "parent_scoring": 5200, "revision": 156, "candidate_scoring": 16900}。12+36×4=156条修订；候选评分16900条；父Rubric评分5200条；Baseline100条。
- 各轮完整评分组数：1、17、51、51、51、51；各优化轮修订输出数：12、36、36、36、36。未发现当前有效轮次有未完成候选。
- 保留7个incomplete历史目录，它们是中断归档，不等于最终仍不完整；本次不删除或重复合并它们。
- 历史失败attempt仍保留：{"content_filter": 1, "Sub2API transport timeout or connection failure; server completion is unknown": 2, "Sub2API HTTP 502": 4}。这些历史unknown不等于当前requests表仍unknown。
- 7个逻辑请求记录多次网络attempt，额外attempt=7；成功response_id重复数0。不能据此保证远端恰好执行一次，超时/502的上游完成情况未知。
- transport有效JSON行22363；无法逐行解析的原始行号：[]。SQLite为主统计依据，transport只用于交叉核对。

### Japanese

运行目录：`experiments/gpt-5p6-luna/optimization/jp-global1-sub2api-20261206-01/`。

- Baseline及Round 1～5均有完整评分、指标和所选Rubric。Checkpoint next_round=6，phase_status=scored。
- 顶层best_rubric.txt、Checkpoint best_rubric与逐轮历史最佳文本完全相同；最终Top-K包含3项，与Round 5当轮结果核对一致。
- SQLite integrity_check=ok，22356条requests全部completed，当前unknown=0，pending=0。逐条原始响应SHA、结构化身份SHA、逻辑位置键均通过；响应模型均为gpt-5.6-luna。
- 每轮所有完整评分组均为100个固定训练ID、原顺序；评分解析失败0，格式重试0，测试ID进入优化请求0。
- 请求阶段：{"baseline": 100, "parent_scoring": 5200, "revision": 156, "candidate_scoring": 16900}。12+36×4=156条修订；候选评分16900条；父Rubric评分5200条；Baseline100条。
- 各轮完整评分组数：1、17、51、51、51、51；各优化轮修订输出数：12、36、36、36、36。未发现当前有效轮次有未完成候选。
- 保留11个incomplete历史目录，它们是中断归档，不等于最终仍不完整；本次不删除或重复合并它们。
- 历史失败attempt仍保留：{"Sub2API HTTP 502": 7, "Sub2API transport timeout or connection failure; server completion is unknown": 2}。这些历史unknown不等于当前requests表仍unknown。
- 9个逻辑请求记录多次网络attempt，额外attempt=9；成功response_id重复数0。不能据此保证远端恰好执行一次，超时/502的上游完成情况未知。
- transport有效JSON行22361；无法逐行解析的原始行号：[5530, 6009]。SQLite为主统计依据，transport只用于交叉核对。

## 配置对照

共同配置：gpt-5.6-luna、sub2api Responses、T=5、K=3、M=4、B=[4,8,12]、sampling=original、expert、base、with_rationale=True、训练100篇、ASYNC_CONCURRENCY=1、ASYNC_BATCH_SIZE=4、算法seed=1。评分声明temperature=0/max_tokens=512/seed=1；修订声明0.2/2048/1。codex_oauth兼容层实际移除seed、temperature、输出上限及user，这些上游控制不能称为已生效。客户端并发1不等于修订阶段所有网络调用严格串行，原始修订gather仍保留。

| 实验 | 评分范围 | 独立测试数 | Endpoint | Git HEAD（配置记录） |
|---|---|---|---|---|
| English | 1–6 | 302 | http://192.168.0.4:8080/v1/responses | aa9a249ad68c408d300fc99a15a9dcc3870c6565 |
| Japanese | 1–5 | 228 | http://127.0.0.1:8080/v1/responses | bf7e4268566b5b889f348310885c3681d93c558d |

源码版本还应结合各run_config.json中的code_sha256核查，不能只依赖Git HEAD。英语与日语的数据、评分维度、初始标准、Prompt和部署端点不同；日语原始讲义参考材料缺失。

## 独立测试

当前项目没有找到英语302篇或日语228篇的独立评价配置、评分记录或指标。所有本报告指标均为训练集优化结果。未启动独立测试；不得据此声称泛化能力提升。

## 中断、恢复与时间口径

| 实验 | 首次请求JST | 最后响应JST | 自然经过h | 网络区间并集h | 请求耗时之和h | 有起止的进程运行h |
|---|---|---|---|---|---|---|
| English | 2026-11-29T12:54:19.681248+09:00 | 2026-12-02T12:56:51.620240+09:00 | 72.042205 | 31.165695 | 32.596518 | 31.188867 |
| Japanese | 2026-12-07T03:48:27.082345+09:00 | 2026-12-09T03:05:14.040349+09:00 | 47.279711 | 29.567093 | 31.075233 | 23.125249 |

网络区间并集来自SQLite attempts的started/ended，合并并发重叠；它是有记录的网络活动时间，不含本地重放、算法计算和无记录的请求，也不是上游纯生成时间。请求耗时之和可因并发大于并集。自然经过时间含停机，不当作推理耗时。日语有2条进程记录缺结束时间，所以23.125h仅为起止完整会话的部分和，完整有效进程运行时长未知，不能拿它与英语31.189h直接作完整速度对比。

### English 进程历史

| 开始JST | 结束JST | 保存状态 | 记录原因 |
|---|---|---|---|
| 2026-11-29T12:54:19.209373+09:00 | 2026-11-29T13:05:48.366392+09:00 | stopped | ProviderError |
| 2026-11-29T13:35:25.077799+09:00 | 2026-11-30T02:37:23.470702+09:00 | stopped | ProviderError |
| 2026-11-30T12:44:17.600129+09:00 | 2026-11-30T22:48:56.593650+09:00 | stopped | ProviderError |
| 2026-11-30T23:50:02.276226+09:00 | 2026-12-01T02:21:02.402436+09:00 | stopped | ProviderError |
| 2026-12-01T11:25:15.013408+09:00 | 2026-12-01T11:42:49.169409+09:00 | stopped | ProviderError |
| 2026-12-01T21:37:38.018186+09:00 | 2026-12-02T00:06:56.891291+09:00 | stopped | ProviderError |
| 2026-12-02T10:19:40.071519+09:00 | 2026-12-02T11:47:04.084575+09:00 | stopped | ProviderError |
| 2026-12-02T11:48:55.431271+09:00 | 2026-12-02T12:56:51.641621+09:00 | completed |  |
### Japanese 进程历史

| 开始JST | 结束JST | 保存状态 | 记录原因 |
|---|---|---|---|
| 2026-12-07T03:48:26.977635+09:00 | 2026-12-07T04:27:33.145309+09:00 | stopped | Sub2API HTTP 502 |
| 2026-12-07T04:54:08.740390+09:00 | 未知 | running |  |
| 2026-12-07T10:50:39.586700+09:00 | 未知 | running |  |
| 2026-12-07T16:33:28.076976+09:00 | 2026-12-08T02:05:51.637003+09:00 | stopped | Sub2API HTTP 502 |
| 2026-12-08T02:20:27.834816+09:00 | 2026-12-08T03:47:18.151049+09:00 | stopped | Sub2API HTTP 502 |
| 2026-12-08T03:50:31.414233+09:00 | 2026-12-08T04:44:43.808150+09:00 | stopped | Sub2API HTTP 502 |
| 2026-12-08T05:30:40.878487+09:00 | 2026-12-08T05:50:58.345504+09:00 | stopped | Sub2API HTTP 502 |
| 2026-12-08T12:09:31.931616+09:00 | 2026-12-08T15:22:57.483614+09:00 | stopped | Sub2API transport timeout or connection failure; server completion is unknown |
| 2026-12-08T18:46:45.681526+09:00 | 2026-12-08T20:07:25.058868+09:00 | stopped | Sub2API transport timeout or connection failure; server completion is unknown |
| 2026-12-08T20:13:13.066626+09:00 | 2026-12-09T00:23:35.838803+09:00 | stopped | Sub2API HTTP 502 |
| 2026-12-09T01:16:04.057883+09:00 | 2026-12-09T02:16:29.635821+09:00 | stopped | Sub2API HTTP 502 |
| 2026-12-09T02:35:26.346978+09:00 | 2026-12-09T03:05:14.060461+09:00 | completed |  |

英语记录7次安全停止。日语记录9次安全停止及2次缺结束时间的会话；后两次与此前已核实的12月7日整机异常重启相符，但单靠会话JSON不能判定重启原因。历史状态running不代表现在仍运行。HTTP 200 content_filter属于不完整响应，不计成功。两次实验均没有429 attempt记录，不能把所有中断解释为额度耗尽。

## 稳定性问题

日语transport第5530、6009行无法按JSONL直接解析，导致其成功记录比SQLite少4条；不得仅按日志行数统计成本或请求数。SQLite原始响应和校验正常，因此不修复或覆盖日志。历史失败记录无usage时，实际已消耗Token未知；本报告Token为已记录usage合计，不保证等于服务端结算。Cached Input已包含在Input中，不能再次相加。
