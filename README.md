# Reflect-and-Revise 本地复现

本项目在 ASAP 2.0 的 **Exploring Venus** 作文上复现 Reflect-and-Revise，用本地 Ollama 的 Qwen2.5 7B 进行评分、分析误判并迭代修订评分标准（Rubric）。

## 从这里开始

1. [项目结构说明](docs/项目结构说明.md)：核心代码、测试和历史产物分别在哪里。
2. [程序执行流程](docs/程序执行流程.md)：从读取作文到评分、QWK 计算、修订和断点恢复。
3. [实验结果说明](docs/实验结果说明.md)：如何读五轮优化结果、逐篇日志和 Rubric。
4. [跨模型实验目录](experiments/cross_model_evaluation/README.md)：后续对照实验的位置和数据边界。

## 入口与离线检查

在项目根目录的 PowerShell 中执行。正式 Venus 数据位于 `dataset/ASAP_2_Final_github_train.csv`，固定划分为 `asap2_venus_split.json`。项目使用现有 Python 虚拟环境。

```powershell
.\.venv\Scripts\python.exe -B inference.py --help
.\.venv\Scripts\python.exe -B evaluate.py --help
.\.venv\Scripts\python.exe -B -m unittest -v test_venus_reliability test_checkpoint
```

`inference.py` 使用固定的 100 篇优化作文。 `evaluate.py` 的 Venus 路径使用固定的 302 篇留出作文。启动实际实验前应显式选择 `--dataset ASAP2`、核对模型和运行参数，并使用新的 trial 标识。历史运行参数保存在对应的 `run_config.json`。

## 研究来源

- [Automated Refinement of Essay Scoring Rubrics for Language Models via Reflect-and-Revise](https://aclanthology.org/2026.conll-main.47/)
- [作者实现](https://github.com/kenoharada/Reflect-and-Revise)


本次路径架构迁移及新命令见[统一实验目录说明](docs/统一实验目录说明.md)。历史运行配置保留原始身份，布局版本 2 用于后续新实验。
