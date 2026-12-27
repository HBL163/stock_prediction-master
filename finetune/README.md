# 涨停复盘垂直 LLM 微调（LoRA）

本目录把「同花顺历史涨停池 + 多源新闻核实 + 每日复盘反馈」训练成自己的垂直模型。**LoRA 训练需要 NVIDIA GPU**。

## 0. 能不能直接用 GitHub 的云训练？
- GitHub 免费托管的 Actions 标准 runner（ubuntu-latest）和免费 Codespaces 只有 CPU、无 GPU：1.5B 模型 LoRA 训练在 CPU 上不现实（我们已加 GPU 自检，会秒级失败并提示）。
- GitHub 有 **GPU Larger Runners**（Linux 4-core GPU 等），但仅 GitHub Team/Enterprise 付费计划可用、按分钟计费；购买后在仓库 Settings → Actions → Runners 创建，拿到标签后运行本仓库工作流 `涨停垂直模型 LoRA 微调`（Actions → Run workflow，`runner` 填 GPU runner 标签）即可直接吃 GitHub 资源训练，产物作为 Artifact 下载。
- 自托管 GPU runner（`runs-on` 填 self-hosted 标签）同样可用。
- 免费/低价替代：Kaggle Notebooks（每周 30 小时免费 T4/P100）、Google Colab 免费 T4、ModelScope 免费 GPU（国内）、AutoDL 租卡（约 ¥1-2/小时）。

## 1. 数据
- 历史回填：`python scripts/limitup/backfill_history.py --days 200 --end YYYYMMDD --output data/limitup_history_full.json`
- 生成 SFT 数据集（已随仓库提供 `data/finetune/`）：
  ```bash
  python scripts/limitup/build_finetune_data.py
  ```
  输出 `train.jsonl`、`val.jsonl`、`stats.json`（chat 格式，两个任务：`review` 涨停复盘、`promotion` 次日晋级预测，按日期切分验证集）。
- 每日运行还会持续追加 `data/limitup_sft.jsonl`（含多源新闻核实与 LLM 复盘），后续可合并进训练集。
- 每日新闻简报会自动写入 `data/news_sft.jsonl`（任务类型 `news_brief`：输入 = 当天采集新闻 + 用户历史点评偏好，输出 = 结构化《全球重大政策与科技产业简报》）；页面每条新闻卡片有「👍 准确 / 👎 不准确 / ✍️ 点评/纠错」，点击打开带 `news-feedback` 标签的 GitHub Issue 填写点评；每日工作流读取 issue 与评论写入 `data/news_feedback.jsonl`，把用户偏好注入下次提示词并进入 SFT 训练样本。`build_finetune_data.py` 会把 `news_sft.jsonl` 一起合并进 `data/finetune/`。

## 2. 环境（GPU 机器）
```bash
pip install -r finetune/requirements.txt
# 国内可加速下载模型：
export HF_ENDPOINT=https://hf-mirror.com
```
推荐先跑 `Qwen/Qwen2.5-1.5B-Instruct`（约 3GB，LoRA 16GB 显存足够，约 15-30 分钟/3 epoch）；效果不够可换 `Qwen/Qwen2.5-3B-Instruct`、`Qwen/Qwen2.5-7B-Instruct`。

## 3. 训练
```bash
python finetune/train_lora.py \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --train-file data/finetune/train.jsonl \
  --val-file data/finetune/val.jsonl \
  --output-dir finetune/output/limitup-lora \
  --epochs 3 --load-in-4bit
```
（显存 ≥ 24GB 可去掉 `--load-in-4bit`）

## 4. 合并与评估
```bash
python finetune/merge_lora.py --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter-dir finetune/output/limitup-lora --output-dir finetune/output/limitup-merged
python finetune/evaluate.py --model finetune/output/limitup-merged --data data/finetune/val.jsonl --limit 20
```

## 5. 部署给每日工作流调用
微调模型对外提供 **OpenAI 兼容接口** 即可，无需改仓库代码：
```bash
# 例：vLLM 部署（需要 GPU 服务器 / 云主机）
pip install vllm
vllm serve finetune/output/limitup-merged --served-model-name limitup-llm --port 8000 --api-key sk-limitup
```
或合并后转 GGUF 用 Ollama / llama.cpp server 提供 `/v1/chat/completions`。

然后在 GitHub 仓库 **Settings → Secrets and variables → Actions** 配置：
- Secret `LLM_API_KEY` = `sk-limitup`（你部署时设置的 key）
- Variables：`LLM_API_BASE` = `https://你的公网地址/v1`，`LLM_MODEL` = `limitup-llm`

每日涨停复盘工作流会自动调用你的垂直模型生成 AI 深度复盘（默认事实已压缩，约 2-3k 输入 token + ≤1400 输出 token，成本只取决于你自己的 GPU/服务）。

## 6. 持续更新
- 每个交易日：Actions 自动采集数据、更新复盘记忆并追加上下文数据集；
- 建议每周/每月在 GPU 上重新执行 `build_finetune_data.py` + `train_lora.py`（新交易日自动进入训练集，按日期切分验证集，可对比 `evaluate.py` 指标决定是否替换线上模型）；
- 模型输出仅供研究参考，不构成投资建议。
