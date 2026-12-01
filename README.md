# Reflect-and-Revise（卒業研究）

## 研究概要
Reflect-and-Reviseを、Ollama上のローカル言語モデルで再現する研究です。
ASAP 2.0のExploring Venusを対象に、100編でRubricを改善し、独立した302編で評価します。
作者実装と本研究の変更点は `docs/原始实现与本地适配差异.md` に記載しています。

## 使用技術
- Python、Ollama、aiohttp、scikit-learn
- Windows PowerShell（以下の実行例）
- データセットは同梱していません。利用条件を確認して別途取得してください。

## 実行方法
プロジェクトのルートで実行します。
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install aiohttp requests python-dotenv scikit-learn
.\.venv\Scripts\python.exe -B -m unittest -v test_venus_reliability test_checkpoint test_experiment_paths
ollama pull qwen2.5:7b
$env:ASYNC_CONCURRENCY='1'
$env:ASYNC_BATCH_SIZE='4'
.\.venv\Scripts\python.exe -B -u inference.py --dataset ASAP2 --provider ollama --model_name qwen2.5:7b --model_id qwen2p5-7b --run_id venus-ollama-20261201-01 --seed_prompt expert --optimize_method base --with_rationale True --train_size 100 --sampling original --iteration 5 --top_k 3 --monte_carlo_runs 4 --batch_sizes 4 8 12
```
CSVは `dataset/ASAP_2_Final_github_train.csv` に配置します。
`asap2_venus_split.json` が指定するCSVのSHA-256とID一覧を使用します。
結果は `experiments/<model-id>/optimization/<run-id>/` に保存します。
再開時は、同じコマンドに `--resume` を追加します。
独立評価の引数は `python evaluate.py --help` で確認できます。
Ollamaの接続先は `http://localhost:11434/v1/chat/completions` です。

## 参考文献・参考リポジトリ
- Keno Harada, Lui Yoshida, Takeshi Kojima, Yusuke Iwasawa, Yutaka Matsuo.
  Automated Refinement of Essay Scoring Rubrics for Language Models via Reflect-and-Revise.
  [CoNLL 2026](https://aclanthology.org/2026.conll-main.47/)
- [作者実装](https://github.com/kenoharada/Reflect-and-Revise)
  基準commit: `5c0cd907e8f43f934960eedb1bc7ff04fc35527f`
- 作者コードを含みます。再配布許諾は未確認のため、現時点では公開していません。
  新しいライセンスは付与していません。公開前に作者コードの再配布許諾を確認します。
