# A股全行业估值监控（同花顺单一数据源）

## 功能
- 从同花顺获取行业板块与概念板块清单（`site/valuation/board_universe.json`）。
- 从同花顺板块详情页抓取成分股、现价、市盈率、流通市值。
- PE 取同花顺成分股页面“市盈率”列中位数；PB 按 `现价 ÷ 同花顺最新报告期每股净资产` 计算后取中位数。
- 从同花顺 F10 主要指标接口获取营收、净利润、同比增速、每股净资产等财务数据，并缓存到
  `data/ths_financial_cache.json`（避免每日对全市场股票重复请求）。
- 5年/10年 PE、PB 历史分位只基于本工作流每日积累的同花顺真实估值快照
  （`data/valuation_history_ths.json`）；有效样本不足 20 个时显示空值，不伪造历史。
- 估值与盈利背离筛查：低估值但盈利负增长、高估值且盈利负增长、低估值且盈利增长。
- 每个交易日北京时间 16:30 自动运行；支持 Actions 手动运行。
- HTML 页面、CSV、JSON 同步发布到 GitHub Pages。

## 数据来源（全部为同花顺）
| 数据 | 来源 | 说明 |
|---|---|---|
| 板块名称/代码 | `collect_board_universe.py` → 同花顺板块列表 | 行业 90 个、概念 375 个（随同花顺目录变化） |
| 成分股、现价、市盈率、流通市值 | 同花顺板块详情页 `q.10jqka.com.cn/thshy|gn/detail/code/<code>/` | 按表头定位主表，兼容概念页面前的产业链表格 |
| 营收、净利润、同比、每股净资产 | 同花顺 F10 主要指标接口 `basic.10jqka.com.cn/basicapi/finance/index/v1/app_data/` | 本地缓存，新报告期披露后自动刷新 |
| PB | 由同花顺现价与同花顺每股净资产计算 | `现价 / 每股净资产`（MRQ 口径） |
| 板块历史日线 | 同花顺板块指数接口（`collect_ths_board_history.py`） | 最近 45 天，按批次轮转 |
| 龙头股财务曲线 | 同花顺板块成分股 + 同花顺 F10 主要指标接口 | 取各板块当前流通市值前 5 名 |

不混用东方财富、腾讯行情、申万行业分类等其他数据源；所有降级与缺失都在字段中留空并注明口径。

## 重要口径限制
1. 板块分类为同花顺行业/概念口径，不等同于申万一级/二级分类。
2. PE/PB 是成分股中位数，不是按总市值/归母净利润计算的严格行业加权整体估值；亏损/负值和异常值不会作为正 PE/PB 样本。
3. PB 使用同花顺最新报告期每股净资产（MRQ）与板块页面现价计算；与同花顺个股页面市净率基本一致（四舍五入差异）。停牌/无现价或每股净资产 ≤ 0 的股票不计入 PB 样本。
4. 历史分位来自工作流上线后每日留存的同花顺真实估值快照。首次运行没有历史数据，样本不足 20 个有效观测时显示空值；不能把指数价格历史伪装成估值历史。
5. 盈利同比来自同花顺 F10 最新可用报告期的归母净利润同比、营业总收入同比，按板块成分股匹配后取中位数；覆盖数在 JSON 中保留。报告期和接口失败情况会写入元数据。
6. 同花顺公开接口可能限流、改字段或临时不可用。采集失败会保留错误日志，不能把缺失值补成 0。
7. 同花顺轻量财务接口未提供应收账款余额，龙头股财务曲线中的 `accounts_receivable` 字段保持为空，不作推算。

## 页面
发布后访问：
- 首页：`https://hbl163.github.io/stock_prediction-master/`
- 全板块估值监控：`https://hbl163.github.io/stock_prediction-master/valuation/`
- 上一交易日涨停复盘（独立工作流发布）：`https://hbl163.github.io/stock_prediction-master/limitup/`

## 本地运行
```bash
pip install "akshare>=1.16,<2" "pandas>=2.2,<3" "py-mini-racer>=0.6" "beautifulsoup4>=4.12" "lxml>=5"
python scripts/valuation/collect_board_universe.py
python scripts/valuation/collect_valuation.py
python scripts/valuation/collect_leader_financial_history.py
python scripts/valuation/collect_ths_board_history.py
```


## 2026-12-20 全板块详情升级

- 全部 90 个行业板块与 375 个概念板块均生成 `site/valuation/boards/<code>.json` 详情，共享 `site/valuation/stocks.json` 个股行情/财务明细。
- 新增 `site/valuation/board_index/<code>.json`（近10年同花顺板块指数日线）与 `site/valuation/board_valuation/<code>.json`（同花顺问财近10年每日 PE/PB 序列，额度允许时分批补齐）。
- 前端主页面选择任意板块即可查看 KPI、官方分位、龙头股、完整成分股表、指数点位（最近1月日K/近1年月K/更早年K）、PE/PB与滚动分位、估值通道。
- 页面最下方新增“每日大涨板块 · 原因初析与最相关标的”（`site/valuation/hot_sectors.json`）；非交易日自动使用最近交易日数据。
- 工作流 `A股全板块估值监控` 每天北京时间 16:30 与次日 00:10 自动更新并发布 GitHub Pages。
