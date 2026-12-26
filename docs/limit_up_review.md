# 上一交易日涨停复盘

## 功能
- 采集上一交易日同花顺涨停池（`https://data.10jqka.com.cn/dataapi/limit_up/limit_up_pool`），生成涨停股票名单。
- 输出每只股票的连板高度、涨停类型（换手板/一字板/T字板）、首次/最后封板时间、开板次数、封单额、封单额占流通市值比例、换手率、涨跌幅、涨停原因标签。
- 规则化汇总「涨停逻辑」：连板梯队、涨停原因/题材关键词统计、封板强度排名、一字板/早盘封板/开板回封数量、与上一交易日涨停家数对比。
- 输出 `site/limitup/limitup.json`、`site/limitup/limitup.csv`，并更新 `data/limitup_history.json`（保留最近 60 个交易日摘要）。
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

## 方法边界
- 本模块只做信息收集与规则汇总，**不包含任何预测**，不构成投资建议。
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
`.github/workflows/limit-up.yml` 独立运行：每个交易日北京时间 16:35 自动采集、运行单元测试、校验后提交 `data/limitup_history.json` 与 `site/limitup/` 到 `master` 并发布到 GitHub Pages；与估值采集工作流互不阻塞，也可在 Actions 页面手动触发。
