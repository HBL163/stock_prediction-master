# stock_prediction

A股市场信息监控（信息收集与汇总）：**A股全板块估值监控** + **上一交易日涨停复盘**。数据全部来自同花顺，只做信息收集、规则汇总与展示，不含预测，不构成投资建议。

## 功能
- **板块目录与详情**：同花顺行业/概念板块清单（`site/valuation/board_universe.json`）及全板块详情页（扣非净利润口径、毛利率/销售净利率、龙头股、成分股明细、官方估值分位）。
- **板块估值采集**：抓取成分股、现价、市盈率、流通市值，计算 PE 中位数；PB 按 `现价 ÷ 最新报告期每股净资产` 计算后取中位数。
- **财务指标**：通过同花顺 F10 主要指标接口获取营收、净利润、同比增速、每股净资产等，并缓存到 `data/ths_financial_cache.json`。
- **官方分位与历史序列**：通过同花顺问财开放接口（额度感知、缓存、耗尽回退）补充官方估值分位与近10年每日 PE/PB 序列。
- **指数日线与估值通道**：采集同花顺板块指数近10年日线（缺失年份自动补齐），生成 PE/PB 估值通道图。
- **每日大涨板块分析**：每日大涨板块榜单、原因线索（问财新闻 / 同花顺公开新闻回退）与最相关 5 个标的，输出 `site/valuation/hot_sectors.json`。
- **估值与盈利背离筛查**：低估值但盈利负增长、高估值且盈利负增长、低估值且盈利增长。
- **涨停复盘**：采集上一交易日同花顺涨停池，输出涨停名单（连板、涨停类型、封板时间、开板次数、封单额、换手率、涨停原因），并汇总连板梯队、涨停原因/题材统计、封板强度与前一交易日对比。
- **自动发布**：估值监控每天北京时间 16:30 与次日 00:10 自动运行；涨停复盘每个交易日北京时间 16:35 自动运行（两个独立工作流，均可在 Actions 手动触发），HTML/CSV/JSON 同步发布到 GitHub Pages。

## 数据来源（全部为同花顺）
| 数据 | 来源 |
|---|---|
| 板块名称/代码 | 同花顺板块列表 |
| 成分股、现价、市盈率、流通市值 | 同花顺板块详情页与实时行情接口 |
| 营收、净利润、同比、每股净资产 | 同花顺 F10 主要指标接口 |
| PB | 同花顺现价 ÷ 同花顺每股净资产（MRQ） |
| 板块指数日线（近10年） | 同花顺板块指数接口 |
| 官方估值分位、近10年每日 PE/PB | 同花顺问财开放接口（额度感知，缺失时回退本地快照分位） |
| 龙头股财务曲线 | 同花顺板块成分股 + F10 主要指标接口 |
| 涨停名单、涨停原因、连板、封单额、封板时间 | 同花顺涨停池公开接口 |

不混用东方财富、腾讯行情、申万行业分类等其他数据源；所有降级与缺失都在字段中留空并注明口径。

## 快速开始
```bash
pip install -r requirements.txt
python scripts/valuation/collect_board_universe.py && python scripts/valuation/collect_valuation.py
python scripts/limitup/collect_limit_up.py
```

## 目录结构
```
project-root/
├─ scripts/valuation/      # 同花顺估值采集脚本（目录/估值/指数日线/问财/大涨板块）
├─ scripts/limitup/        # 同花顺涨停池采集与涨停逻辑汇总脚本
├─ scripts/securities_board.py  # 证券板块手动补采脚本
├─ dashboard/              # 前端模板（valuation/、limitup/）
├─ site/                   # 发布站点（首页 + valuation/ + limitup/）
├─ data/                   # 估值历史、板块日线、涨停历史摘要、缓存
├─ tests/                  # 单元测试
├─ docs/                   # 文档
└─ .github/workflows/      # 自动采集与发布
```

## 常用命令
```bash
python scripts/valuation/collect_board_universe.py
python scripts/valuation/collect_board_code_map.py
python scripts/valuation/collect_board_index_history.py
python scripts/valuation/collect_iwencai_valuations.py
python scripts/valuation/collect_valuation.py
python scripts/valuation/collect_hot_sectors.py
python scripts/limitup/collect_limit_up.py                  # 上一交易日涨停复盘
python scripts/limitup/collect_limit_up.py --date 20261225  # 指定交易日
pytest -q
```

## 测试与质量
- `pytest` 覆盖同花顺解析、财务指标提取、分位计算、问财辅助、大涨板块、涨停池解析与涨停逻辑汇总等（不依赖外网）。
- 提交前运行 `pytest -q`。

## 文档索引
- `docs/sector_valuation_monitor.md`：估值监控功能、数据来源、口径限制与本地运行说明
- `docs/limit_up_review.md`：涨停复盘功能、字段口径、方法边界与本地运行说明
- `ASSUMPTIONS.md`：假设与权衡
- `CHANGELOG.md`：变更记录

## 页面
发布后访问：
- 首页：`https://hbl163.github.io/stock_prediction-master/`
- 全板块估值监控：`https://hbl163.github.io/stock_prediction-master/valuation/`
- 上一交易日涨停复盘：`https://hbl163.github.io/stock_prediction-master/limitup/`

## 常见问题
| 问题 | 说明 |
| ---- | ---- |
| 历史分位为空 | 官方分位不可用时回退本地快照分位；本地样本不足 20 个时留空 |
| 某板块 PE/PB 为空 | 成分股亏损、停牌、无现价或每股净资产 ≤ 0 时不计入样本 |
| 财务指标不更新 | 同花顺 F10 缓存按报告期刷新，未披露新报告期的股票 3 天后重试 |
| 问财分位缺失 | 受问财接口额度限制，额度耗尽时保留已有缓存，后续运行自动补齐 |
| 涨停页数据不是今天 | 页面显示的是同花顺最新有数据的交易日；周末/节假日为上一交易日 |
| 涨停原因关键词家数之和大于涨停家数 | 同一只股票可命中多个同花顺涨停原因标签，统计按关键词精确计数 |
| 同花顺接口失败 | 公开接口可能限流或改字段，采集失败会保留错误日志与已有快照，不会把缺失值补成 0 |
