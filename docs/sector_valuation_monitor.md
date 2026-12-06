# A股全行业估值监控

## 功能
- 东方财富行业板块与概念板块清单。
- 按板块成分股计算 PE/PB 中位数，并汇总净利润同比、营收同比中位数。
- 5年/10年 PE、PB 历史分位；只基于每日实际采集快照计算。
- 估值与盈利背离筛查：低估值但盈利负增长、高估值且盈利负增长、低估值且盈利增长。
- 每个交易日北京时间 16:30 自动运行；支持 Actions 手动运行。
- HTML 页面、CSV、JSON 同步发布到 GitHub Pages。

## 重要口径限制
1. 当前行业分类使用东方财富公开板块分类，不等同于申万一级/二级分类；概念板块为东方财富概念口径。
2. PE/PB 是成分股中位数，不是按总市值/归母净利润计算的严格行业加权整体估值；亏损/负值和异常值不会作为正PE/PB样本。
3. 历史分位来自工作流上线后的每日真实快照。首次运行没有5年/10年历史数据，样本不足20个有效观测时显示空值。不能把指数价格历史伪装成估值历史。
4. 盈利同比来自最新可用季度业绩报表，按板块成分股匹配后取中位数；匹配覆盖数在 JSON 中保留。报告期和接口失败情况会写入元数据。
5. AKShare/东方财富公开接口可能限流、改字段或临时不可用。采集失败会保留错误日志，不能把缺失值补成0。

## 备用数据源（同花顺页面）

东方财富不可用时，行业/概念板块成分股改为直接抓同花顺板块详情页（akshare 1.18 已移除 `stock_board_*_cons_ths`）：

- 目录与名称口径：`site/valuation/board_universe.json`（同花顺分类）。
- 成分股与市盈率：`https://q.10jqka.com.cn/gn/detail/code/<code>/page/<n>/`（概念）与 `https://q.10jqka.com.cn/thshy/detail/code/<code>/page/<n>/`（行业），页面服务端渲染，含“市盈率”列；cookie 由 akshare 自带的 `ths.js` 生成（`py-mini-racer`）。
- 市净率：同花顺表格不含 PB，由腾讯行情 `qt.gtimg.cn` 按成分股批量补齐（字段 46）。
- 输出中 `source` 标记为“同花顺（页面）/AKShare”，`valuation_method` 注明 PE 来自同花顺列、PB 来自腾讯；不与东方财富口径混用，也不会静默合并分类。
- 请求节流：翻页间隔约 0.8s，403 时刷新 cookie 重试一次；无绕行访问控制的额外手段。


## 页面
发布后访问：
`https://hbl163.github.io/stock_prediction-master/valuation/`

## 本地运行
```bash
pip install "akshare>=1.16,<2" "pandas>=2.2,<3"
python scripts/valuation/collect_valuation.py
```
