# Reflect-and-Revise による小論文採点

## 研究概要

本研究では、Reflect-and-Reviseに基づき、大規模言語モデル（LLM）が用いる小論文の採点基準（Rubric）を自動で改善する。モデルの採点と人手採点の差を振り返って基準を改訂し、英語の複数モデル比較と日本語小論文の実験を通じて、手法の適用可能性を検証した。

## 実験環境

英語の比較には、Ollamaで動作するQwen2.5 7B、Llama3.1 8B、Gemma3 12B、Phi-4 14Bと、Sub2API経由のGPT-5.6 Lunaを使用した。日本語の最適化と英語・日本語の独立テストにはGPT-5.6 Lunaを使用した。

このローカル環境では、隣接する `Reflect-and-Revise-demo` の共有仮想環境（`..\Reflect-and-Revise-demo\.venv\Scripts\python.exe`）を使用する。実行方法は [日本語の最適化](docs/日语global问1实验说明.md) と [独立テスト](docs/独立测试运行说明.md) を参照。

## データセット

| 課題 | 採点尺度 | 最適化用 | 独立テスト用 |
| --- | --- | ---: | ---: |
| 英語：ASAP 2.0 Exploring Venus | 1〜6点 | 100件 | 302件 |
| 日本語：GSKデータのglobal問1（理解力） | 1〜5点 | 100件 | 228件 |

各課題でデータの分割を固定し、独立テストの答案はRubricの改訂や選定に使わなかった。

## 実験結果

### 最適化用データ

初期Rubricと、5ラウンドの中で最も高いQWKを得たRubricを比較した。右側のMAEは、そのQWKを記録した採点結果から算出した。

| 課題・モデル | QWK（初期 → 採用） | MAE（初期 → 採用） | 採用ラウンド |
| --- | ---: | ---: | ---: |
| 英語・Qwen2.5 7B | 0.2377 → 0.2563 | 0.9900 → 1.3200 | 5 |
| 英語・Llama3.1 8B | 0.4151 → 0.5929 | 0.7200 → 0.6400 | 5 |
| 英語・Gemma3 12B | 0.3167 → 0.3979 | 0.7300 → 0.7700 | 2 |
| 英語・Phi-4 14B | 0.3350 → 0.4162 | 1.0729 → 0.8061 | 3 |
| 英語・GPT-5.6 Luna | 0.2677 → 0.6822 | 0.7900 → 0.5500 | 5 |
| 日本語・GPT-5.6 Luna | 0.4498 → 0.7656 | 0.5800 → 0.2200 | 3 |

Phi-4では一部の応答に得点がなく、有効件数は初期96件、採用回98件だった。両方で有効な94件に限定した比較は面談資料に掲載した。

### 独立テスト

最適化用データで選んだRubricを固定し、GPT-5.6 Lunaで初期Rubricと比較した。日本語にはRound 3の歴代最高Rubricを使用した。

| 課題 | 有効件数（各Rubric） | QWK（初期 → 採用） | MAE（初期 → 採用） |
| --- | ---: | ---: | ---: |
| 英語 | 302 | 0.4067 → 0.5785 | 0.6954 → 0.6126 |
| 日本語 | 228 | 0.4334 → 0.6730 | 0.5614 → 0.3114 |

両課題でQWKが上がり、MAEが下がった。課題・評価観点・採点尺度が異なるため、改善幅は課題ごとに解釈する。

## ディレクトリ構成

- `inference.py`、`evaluate.py`：Rubricの最適化と採点評価。
- `independent_evaluation.py`、`independent_suite.py`：固定分割での独立テストと中断再開。
- `scripts/`、`tests/`：実行・監視用スクリプトとオフライン検証。
- `dataset/`、`rubrics/`：ローカルのデータと採点基準。固定分割はルートのJSONに記録。
- `experiments/`：実行設定、採点結果、チェックポイント。
- `docs/`、`reports/`：実行手順と研究報告。

プロジェクト直下からオフラインテストを実行する。

~~~powershell
& "..\Reflect-and-Revise-demo\.venv\Scripts\python.exe" -B -X utf8 -m unittest discover -q
~~~

## 研究報告

[2026年12月23日の面談資料](reports/meeting_20261223/README.md) に、主要図表と集計データをまとめた。過去の報告の保存先は [履歴の索引](docs/历史实验归档索引.md) を参照。

## 関連研究・参考文献

### 評価基準の自動改善

- Keno Harada, Lui Yoshida, Takeshi Kojima, Yusuke Iwasawa, Yutaka Matsuo（2026）．Automated Refinement of Essay Scoring Rubrics for Language Models via Reflect-and-Revise．*CoNLL 2026*（会議論文）．本研究で再現し、英語と日本語の採点に適用した手法の原論文。 [ACL Anthology](https://aclanthology.org/2026.conll-main.47/)
- R. Johnsi, G. Bharadwaja Kumar（2026）．A collaborative multi-LLM framework with self-reflection iterative prompting for automated essay scoring．*Frontiers in Artificial Intelligence*, 9, 1930428（雑誌論文）．第3.2節でReflect-and-Reviseを引用し、複数のLLMで評価基準を反復改訂する関連研究。 [出版社ページ](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2026.1930428/full)

### 日本語小論文の自動採点

- Boago Okgetheng, Koichi Takeuchi（2026）．Multi-Expert Japanese Essay Scoring: MoE Architecture with Rubric-Augmented Prompts and LoRA-Efficient Fine-Tuning．*ACM Transactions on Asian and Low-Resource Language Information Processing*, 25(11)（雑誌論文）．評価基準を入力に含め、MoEとLoRAで日本語小論文の採点モデルを学習する研究。 [DOI](https://doi.org/10.1145/3849087)
- Boago Okgetheng, Koichi Takeuchi（2025）．Japanese Essay Scoring with Generative Pre-Trained Language Models Combined with Soft Labels．*IEICE Transactions on Information and Systems*, E108.D(9), 1095–1107（雑誌論文）．ソフトラベルを使う日本語小論文採点の学習手法で、本研究のRubric改訂と比較できる。 [J-STAGE](https://www.jstage.jst.go.jp/article/transinf/E108.D/9/E108.D_2024EDP7189/_article)
- Boago Okgetheng, Koichi Takeuchi（2024）．Estimating Japanese Essay Grading Scores with Large Language Models．*言語処理学会第30回年次大会発表論文集*, B3-2（大会発表）．OpenCALMによる日本語小論文採点をQWKと正解率で評価した先行研究。 [大会論文](https://www.anlp.jp/proceedings/annual_meeting/2024/pdf_dir/B3-2.pdf)
- Wenchao Li, Haitao Liu（2024）．Applying large language models for automated essay scoring for non-native Japanese．*Humanities and Social Sciences Communications*, 11, 723（雑誌論文）．日本語学習者の作文採点を扱い、母語話者の小論文を対象とする本研究との課題設定の違いを整理する参考になる。 [出版社ページ](https://www.nature.com/articles/s41599-024-03209-9)
- 竹内孔一，大野雅幸，泉仁宏太，田口雅弘，稲田佳彦，飯塚誠也，阿保達彦，上田均（2021）．研究利用可能な小論文データに基づく参照文書を利用した小論文採点手法の開発．*情報処理学会論文誌*, 62(9), 1586–1604（雑誌論文）．本研究の日本語実験で用いた小論文データの構築と採点方法を報告する原典。 [DOI](https://doi.org/10.20729/00212764)

### LLM採点の信頼性と評価手法

- Andrea Gaggioli, Giuseppe Casaburi, Leonardo Ercolani, Francesco Collova', Pietro Torre, Fabrizio Davide（2025）．Assessing the Reliability and Validity of Large Language Models for Automated Assessment of Student Essays in Higher Education．*arXiv:2508.02442*（プレプリント）．人手との一致と反復採点の安定性を別々に評価しており、本研究の採点の揺れを考察する参考になる。 [arXiv](https://arxiv.org/abs/2508.02442)
- 柴田拓海，宮村祐一（2026）．大規模言語モデルが持つ選好情報と少数正解事例の統合による絶対評価較正を用いた複数観点同時小論文自動採点．*言語処理学会第32回年次大会発表論文集*, P7-18（大会発表・非査読）．ペア比較と少数の正解事例を使った採点の較正手法で、本研究のRubric改訂と比較できる。 [大会論文](https://www.anlp.jp/proceedings/annual_meeting/2026/pdf_dir/P7-18.pdf)

書誌情報と公開概要を確認した。2026年の関連3件は本文と参考文献を照合し、Reflect-and-Reviseへの直接引用を確認できたのはJohnsiとKumarの論文だった。

原著者による実装は[公式リポジトリ](https://github.com/kenoharada/Reflect-and-Revise)を参照。
