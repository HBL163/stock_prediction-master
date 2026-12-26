# 上一交易日涨停复盘

## 功能
- 采集上一交易日同花顺涨停池（`https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool`），生成涨停股票名单。
- 输出每只股票的连板高度、涨停类型（换手板/一字板/T字板）、首次/最后封板时间、开板次数、封单额、封单额占流通市值比例、换手率、涨跌幅、涨停原因标签、**最强相关板块**。
- 规则化汇总「涨停逻辑」：连板梯队、涨停原因/题材关键词统计、封板强度排名、一字板/早盘封板/开板回封数量、与上一交易日涨停家数对比。
- **强相关板块**：按涨停原因关键词匹配同花顺板块名 + 板块内涨停股数打分，补充估值分位、净利同比、板块指数、涨停股与涨幅居前的未涨停股。
- **最强相关板块**：每只涨停股只输出一个最强相关板块（原因命中优先，其次板块评分/涨停数，兜底同花顺所属行业）。
- **同板块未涨停观察池**：强相关板块中当日上涨且未涨停、涨幅居前的个股（实时抓取同花顺板块详情页涨幅排序前 3 页，失败回退估值快照缓存），剔除 ST、流通市值 < 30 亿。
- **LLM 深度复盘**：调用 OpenAI 兼容接口生成市场概览、涨停原因深度解读、重点板块分析、观察名单（只能从规则候选池中选）与复盘经验；每日记忆写入 `data/limitup_ai_history.json`，次日自动核对观察名单涨停命中与题材延续性。
- **微信推送**：可选推送到企业微信群机器人 / PushPlus / Server酱。
- 输出 `site/limitup/limitup.json`、`limitup.csv`、`related.json`、`related_boards.csv`、`related_candidates.csv`、`ai_analysis.json`，并更新 `data/limitup_history.json`、`data/limitup_ai_history.json`（均保留最近 60 个交易日）。
- GitHub Pages 页面：`https://hbl163.github.io/stock_prediction-master/limitup/`，首页 `site/index.html` 提供估值监控与涨停复盘入口。

## 交易日口径
- 默认不传 `--date`：请求同花顺涨停池最新一个交易日的数据；周末/节假日运行自然得到上一交易日。
- 传 `--date YYYYMMDD` 可指定交易日；非交易日返回空数据时会报错，不生成快照。
- 交易日期从同花顺首次封板时间戳按北京时间（UTC+8）提取。

## 涨停原因 / 题材口径
- 涨停原因直接使用同花顺涨停池字段 `reason_type`，以 `+` 拆分为关键词后**精确统计**（同一只股票可命中多个关键词，因此关键词家数之和大于涨停家数）。
- 出现 2 只及以上的关键词列为「主线题材」，其余为个股独立原因；不对关键词做同义词合并或主观推断。
- 以下字段名来自同花顺接口，页面仅做原样展示与格式化：
  - `high_days`：几天几板（如「首板」「5天4板」）；板数取「N天M板」中的 M 用于梯队排序。
  - `limit_up_type`：涨停类型（换手板 / 一字板 / T字板）。
  - `order_amount`：封单额；`currency_value`：流通市值；封单/流通市值 = 封单额 ÷ 流通市值。
  - `open_num`：开板次数（>0 记为盘中开板后回封）。
  - `first_limit_up_time` / `last_limit_up_time`：首次 / 最后封板时间（北京时间）。
- 所有阈值（10:00 前封板、2 只及以上题材）都是展示用规则，不代表因果结论。

## 强相关板块与最强相关板块口径
- 评分 = 2 × 原因命中涨停股数 + 板块内涨停股数；剔除融资融券、深股通、沪股通、专精特新等交易属性板块。
- 原因关键词与板块名做精确/包含匹配；少量透明同义映射：AI安全→数据安全/网络安全、抗量子密码/量子安全→量子科技、智算云/智能算力→东数西算(算力)、数字人民币→数字货币。
- 每只涨停股的「最强相关板块」：优先选择原因命中的板块（再比板块评分），其次板块成分命中，最后兜底同花顺所属行业板块；只保留一个。
- 观察池排序 = 所属强相关板块评分之和 → 当日涨幅；仅保留当日上涨且未涨停、非 ST、流通市值 ≥ 30 亿的个股。板块详情页不可用时使用 `site/valuation/stocks.json` 缓存行情并在 `meta.live_status` 标明 fallback。

## 每日收盘后更新的轻量垂直模型
- 每个交易日收盘后，采集脚本用当日数据 + 历史已标注样本重新训练（纯 Python 逻辑回归，CPU 秒级，GitHub Actions 直接完成，不训练 LLM 权重）。
- **连板晋级模型**：输入涨停股特征（连板数、封单/流通市值、封单额、首封时间、开板次数、换手率、一字板/T字板、原因数量、题材热度、最强相关板块评分），标签为次日是否继续涨停；至少 20 条已标注样本且正负样本都存在后才输出概率，有 2 个以上已标注交易日时输出时间外验证准确率。
- **观察池模型**：输入候选股特征（涨幅、换手、流通市值、PE、PB、净利同比、所属板块评分、板块涨停数等），标签为次日是否涨停；从每日保存的候选样本开始积累，样本不足时状态为 `insufficient_samples`，页面显示“样本积累中”。
- **题材历史晋级率**：按同花顺涨停原因关键词统计已标注历史样本的次日晋级率。
- 输出 `site/limitup/model.json`，样本保存在 `data/limitup_model_samples.json`（保留 120 个交易日）。
- 每日事实+分析导出到 `data/limitup_sft.jsonl`；积累足够交易日后，可在 GPU 环境用该数据集 LoRA 微调开源 LLM，GitHub Actions 本身不做 LLM 权重训练。

## LLM 深度复盘配置
- 环境变量：`LLM_API_KEY`（必需，配置在仓库 Secrets）、`LLM_API_BASE`（默认 `https://api.deepseek.com/v1`）、`LLM_MODEL`（默认 `deepseek-chat`）、`LLM_TIMEOUT`（默认 90 秒）。
- 默认调用 DeepSeek 的 OpenAI 兼容接口；也可在 Vars 配置 `LLM_API_BASE`/`LLM_MODEL` 切换其他 OpenAI 兼容服务。注：GitHub Models 默认端点实测返回纯文本 OK，已不作为默认。
- 未配置或调用失败时 `ai_analysis.json` 的 `meta.status` 为 `skipped`/`error`，页面照常展示规则汇总、强相关板块与观察池。
- LLM 只能从规则候选池选择观察名单代码，板块分析只能引用强相关板块；编造的代码会被丢弃。提示词事实包括当日涨停池、强相关板块、候选池、同花顺公开新闻标题与历史反馈。
- 复盘记忆：`data/limitup_ai_history.json` 每日记录观察名单与题材；下一交易日自动验证前一日观察名单是否涨停、主线题材是否延续，并计算相邻交易日涨停晋级率，写入下一次提示词（属于记忆反馈，不是训练模型权重）。
- 多源核实与宏观新闻：同花顺涨停池只提供初始名单与原因标签；原因核实与宏观背景汇总来自 Google News（中/英）、同花顺新闻、新浪财经、东方财富7×24、财联社、华尔街见闻、问财新闻搜索，以及 CNBC/纽约时报/BBC/The Verge/36氪/人民网等美国科技、经济、政治与中国要闻；LLM 输出 `macro_summary` 与每条题材的 `evidence_status`（多源公开信息提及/有公开信息提及/仅同花顺标签）。

## 微信推送配置
- 推荐企业微信群机器人：在企业微信群中添加机器人，复制 Webhook 地址，配置到仓库 Secret `WECHAT_WEBHOOK_URL`。
- 个人微信可选：PushPlus（`PUSHPLUS_TOKEN`）或 Server酱（`SERVERCHAN_SENDKEY`）。
- 工作流在采集发布后执行 `scripts/limitup/notify_wechat.py`，推送交易日、涨停/连板数、主线原因、强相关板块、部分涨停股的最强相关板块、观察池 Top5、AI 摘要/观察名单与页面链接；未配置任何通道时自动跳过。
- 本地预览：`python scripts/limitup/notify_wechat.py --dry-run`。
- 注意：GitHub Actions 定时任务在整点繁忙时可能延迟数分钟，无法保证精确到分钟。

## 方法边界
- 本模块做信息收集、规则汇总与 LLM 资料整理，**不构成预测或投资建议**；观察池与 AI 观察名单只是研究用跟踪清单。
- 涨停原因标签由同花顺提供，本仓库不做核实；同花顺公开接口可能限流、改字段或临时不可用，采集失败保留已有快照，页面会显示快照对应的交易日。
- 未建模滑点、涨跌停可成交性、停牌、税费等交易约束。
- 同花顺行业/概念口径与申万等分类不同，不做跨源混用。

## 本地运行
```bash
python scripts/limitup/collect_limit_up.py                         # 最新交易日
python scripts/limitup/collect_limit_up.py --date 20261225         # 指定交易日
python scripts/limitup/collect_limit_up.py --output site/limitup --history data/limitup_history.json
pytest -q tests/test_limitup.py
```

## 自动运行
`.github/workflows/limit-up.yml` 独立运行：每个交易日北京时间 16:35 自动采集、运行单元测试、校验后提交 `data/` 快照与 `site/limitup/` 到 `master`、发布到 GitHub Pages 并推送微信摘要（如已配置）；与估值采集工作流互不阻塞，也可在 Actions 页面手动触发。
