# Changelog

遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本（SemVer）。

## [Unreleased] - 2026-12-30
### Changed
- 龙头定义改为板块核心标的（用户2026-12-30明确：龙头是相关板块核心标的，与是不是第一个涨停无关）：`chase_model.py` 梯队排序不再按连板数+封板早晚，改核心分判定（题材归属正宗度15%+流通市值题材分位30%+成交额题材分位25%+趋势位置30%，封板时间不参与；业绩/营收占比权重压低，亏损或零题材营收不否定核心地位，催化真实性公式 relevance 权重35%→15%，造假/暴雷/被留置仍硬排除）；题材只有1家标独苗（role=-1、预测扣3分），永不标龙头——修复中天精装/金融街/曲江文旅/证通电子独苗拿龙头梯队分的问题。特征改名 `theme_rank→core_rank_in_theme`、`is_theme_leader→is_theme_core`、`leader_*→core_*`，新增 `core_score`/`is_lone_theme`；训练/预测同口径。局限：只能在当日涨停池内判定核心，未涨停的中军不在池内无法标龙头；无催化分析时正宗度中性0.5。

- 板块阶段识别（用户2026-12-30补充：板块阶段很重要，扩散期概念股危险）：按题材涨停家数变化、连续活跃天数、后排首板占比、近10日累计涨停家数判定启动/发酵/扩散/退潮/独苗；扩散/退潮期非核心概念股预测扣分（前排-2、跟风-4）并在 predictions.json 标 `theme_stage`/`warning="扩散期概念股，注意危险"`（brief 同步），核心标的不误伤；新增特征 `theme_stage_code`/`is_diffusion_stage`/`diffusion_risk`，训练/预测同口径。无板块指数累计涨幅数据，以累计涨停家数近似板块热度。

### Fixed
- 催化真实性分析未被模型使用（llm_analyzed 恒为 0）：`predict_latest` 旧逻辑只认外部 LLM 调用结果，Muse 每日写入 `data/chase/llm_catalyst_history.json` 的分析只进了训练特征、没进打分修正。现优先读取历史文件当日分析（source=muse），历史没有的票才调外部 LLM 兜底；`predictions.json` 新增 `llm_from_history`/`llm_from_external` 来源计数；外部结果回写改为按代码合并，不再整日覆盖 Muse 结果。

### Changed
- 预测打分模型选型：逻辑回归 / LightGBM / 随机森林三候选，walk-forward（扩展窗口 60 日训练/20 日验证）按 AUC（主）与 Top20% 平均净收益（次）选优，选型明细写入 `predictions.json.model_selection`，模型版本记为 `chase-v2-<chosen>`；无树模型库或训练失败自动降级逻辑回归。本地 130 天首板样本验证（2812 个验证样本）：随机森林 AUC 0.6123、Top20% 平均净收益 +1.00%、胜率 56.05%；LightGBM AUC 0.5769、+0.63%；逻辑回归 AUC 0.5293、-0.01%。
- 新增分歧特征：换手率×60日位置分位、量比×距60日高点、炸板次数×位置分位（高位分歧偏出货、低位分歧偏吸筹）；封单衰减（峰值到收盘缩减比例）预留接口，涨停池目前只有收盘封单快照、无峰值数据，该特征为 None 中性填充，`seal_peak_amount` 字段接入后自动生效。

## [Unreleased] - 2026-12-29
### Added
- 追涨停模型治理硬排除：有暴雷、造假经历的股票全部排除（用户 2026-12-29 明确要求，起因天普股份借壳炒作/财务造假/立案处罚/实控人禁入仍排首板榜第 2）。新增手动黑名单 `data/chase/governance_blacklist.json`（预置天普股份 605255）+ 关键词自动检测（立案调查/财务造假/行政处罚/市场禁入/审计非标/ST 等，扫描涨停池 reason、global_news 个股新闻、LLM 催化 reason；仓库无公告全文，覆盖有限靠黑名单兜底）；训练/回测/预测同口径剔除，`predictions.json` 新增 `excluded` 公示被剔除股票与原因。

### Fixed
- 新闻收集质量：来源分层权重（官方/通讯社/专业快讯高权重，Facebook/Yahoo/BigGo 等低质来源降权）；相关度打分改为国家感知，外国政府常规新闻（巴西财政部债务、法国财政部遭黑客、美国国债拍卖）不再靠关键词堆叠排到 A 股相关新闻前面，中国部委+产业关键词的真政策催化额外加权；同事件多源报道聚类去重（保留最高权重来源，其余记 `related_sources`）。
- 中国政策一手源：新增证监会/央行/工信部/发改委/财政部/商务部官网新闻列表直连抓取（`NEWS_GOV_DEPT=0` 可关闭，`NEWS_GOV_DEPT_SOURCES` 可覆盖配置），单站失败记 `source_errors` 优雅降级；macro 各类别覆盖率低于阈值时在 `meta.coverage_warnings` 告警。

### Added
- 涨停模型：多周期标签（次日开盘溢价/次日收盘收益/3日/5日收益/次日大面，有价格数据时填充）；新特征（流通市值、板块涨停家数、大盘涨停总数/最高连板/首板占比）；walk-forward 滚动验证输出 AUC、打分前20%/后20%分组晋级率与收益、与全猜不晋级基准对比。
- 新增 `scripts/limitup/chase_model.py`：「今日涨停→明日追入→后天出场」预测+回测，分层特征（股性/微观结构/题材结构/情绪周期/催化/位置，龙虎榜/竞价量/估值分位预留接口），多变体回测、walk-forward、特征消融，报告输出 `docs/chase_backtest_report.md`。

## [Unreleased] - 2026-12-28
### Fixed
- 修复涨停复盘「发酵时间轴/新闻链」各日期错误列出其他日期涨停股的问题：`sanitize_analysis` 现在按 `theme_activity`（题材→每日实际涨停股明细）强制校验并回填 `news_chain[].stocks`，历史日期只列该日期该题材的真实涨停股（如 11-30 储能条目列出大元泵业、正泰电源、芯能科技、三晖电气、中成股份），该日期无涨停记录时留空，不再把当日连板股（如梅雁吉祥、天融信）套用到历史日期；`limit_up_logic[].stocks` 优先使用当日实际涨停股。
- 修复题材活跃度统计遗漏当日涨停股的问题：`collect_limit_up.py` 每日把当日涨停池并入 `data/limitup_history_full.json` 后再计算 `limitup_activity.month_hits` / `strongest_point`（此前全量历史只靠手动回填，数据停在 2026-12-25，导致当日以「压缩空气储能」涨停的兰石重装未被题材抓到）；`limitup_activity` 的 `max_board` 改为按全部命中股计算（不再漏掉「储能液冷」「压缩空气储能」等包含匹配），并附带 `stock_details` 明细；`theme_activity_index` / `enrich_theme_activity_with_report` 供 LLM 输出后校验使用。
- 修复强相关板块「最相关标的」漏掉涨停原因命中板块关键词的个股：`select_board_related_stocks` 优先选入 `reason_matched_stocks`（如储能板块的兰石重装），再按连板高度/封单占比补足涨停龙头与跟风股。
- LLM 提示词（`PROMPT_VERSION` 25 → 26）明确要求 `news_chain[].stocks` 按 `month_hits` 同日期涨停股照抄、`limit_up_logic[].stocks` 用当日该题材实际涨停股。

### Added
- 新增单元测试：`upsert_full_history` 合并当日历史、`limitup_activity` 明细与最高板、`select_board_related_stocks` 原因命中优先、`sanitize_analysis` 逐日涨停股回填以及 `run_ai_analysis` 使用 `global_news` 校验的端到端用例。

## [Unreleased] - 2026-12-26
### Added
- 新增「上一交易日涨停复盘」：`scripts/limitup/` 采集同花顺涨停池（`limit_up.py` 解析/汇总，`collect_limit_up.py` 命令行），输出 `site/limitup/limitup.json`、`site/limitup/limitup.csv` 与 `data/limitup_history.json`（保留最近 60 个交易日）。
- 新增涨停逻辑规则汇总：连板梯队、涨停原因/题材关键词统计、封板强度排名（封单额、封单/流通市值）、一字板/早盘封板/开板回封数量、与上一交易日涨停家数对比。
- 新增涨停复盘页面 `dashboard/limitup/index.html`（发布到 `site/limitup/`），`site/index.html` 改为「行业估值监控 / 上一交易日涨停复盘」入口页，估值页面增加涨停复盘链接；新增独立工作流 `.github/workflows/limit-up.yml`（每个交易日北京时间 16:35 自动运行，不依赖估值采集流水线）。
- 新增 `docs/limit_up_review.md`、`tests/test_limitup.py`。
- 新增强相关板块与最强相关板块归属：按涨停原因关键词匹配同花顺板块名 + 板块内涨停股数打分，每只涨停股只保留一个最强相关板块（原因命中优先，兜底所属行业）；输出 `site/limitup/related.json`、`related_boards.csv`、`related_candidates.csv`，`limitup.csv` 增加「最强相关板块」列。
- 新增同板块未涨停观察池：强相关板块中当日上涨且未涨停、涨幅居前的个股（同花顺板块详情页实时行情，失败回退估值快照缓存），剔除 ST 与流通市值 < 30 亿。
- 新增 LLM 深度复盘 `scripts/limitup/llm_analysis.py`：OpenAI 兼容接口（默认 DeepSeek `deepseek-chat`，通过 Secret `LLM_API_KEY` 配置，可用 Vars 覆盖 `LLM_API_BASE`/`LLM_MODEL`；未配置时安全跳过），输出市场概览、涨停原因深度解读、重点板块分析、观察名单（仅限规则候选池）与复盘经验；`data/limitup_ai_history.json` 保存每日分析与次日验证反馈（晋级率、观察名单涨停命中、题材延续性）。
- 新增微信推送 `scripts/limitup/notify_wechat.py`：支持企业微信群机器人 Webhook / PushPlus / Server酱，未配置密钥时自动跳过。
- 前端 `dashboard/limitup/index.html` 新增 AI 深度复盘、强相关板块、未涨停观察池、最强相关板块列与复盘记忆展示；`limit-up.yml` 增加 `models: read` 权限、LLM 环境变量、校验与推送步骤；新增 `tests/test_limitup_related.py`。
- 新增每日收盘后更新的轻量垂直模型 `scripts/limitup/model.py`：连板晋级逻辑回归、观察池次日涨停模型（样本不足时跳过）、题材历史晋级率统计；输出 `site/limitup/model.json`，每日样本写入 `data/limitup_model_samples.json`，页面增加模型概率列与模型面板；每日导出 `data/limitup_sft.jsonl` 作为未来微调数据；新增 `tests/test_limitup_model.py`。

### Removed
- 删除所有预测相关内容，仓库仅保留 A 股全市场信息监控（估值与涨停复盘，均为信息收集与规则汇总）。
- 移除旧版 PyTorch 深度学习预测代码（`src/`、`legacy_backup/`、训练/推理脚本、模型测试、相关文档与图片）、`install_files/`、`config/` 训练配置。
- 移除在线 scikit-learn 预测流水线（`online_system.py`、`news_research.py`、`scripts/online_analyze.py`、`site/forecast.json`、`site/report.md`）、相关测试与文档，以及 `ci.yml`、`stock-analysis.yml`、`deploy-dashboard.yml` 工作流。
- 重写 `README.md`、`ASSUMPTIONS.md`、`Makefile` 与 `requirements.txt`，仅保留估值监控与涨停复盘说明及依赖。

## [Unreleased] - 2026-12-20（全板块详情与每日大涨分析）
### Added
- 全部同花顺行业/概念板块（465 个）统一生成与证券板块同结构的详情页：扣非净利润口径、毛利率/销售净利率、龙头股、成分股明细、官方估值分位、近10年指数日线、PE/PB 估值历史与估值通道。
- 新增 `collect_board_index_history.py`：直接采集同花顺板块指数近10年日线（每日刷新当年、缺失年份自动补齐），输出 `site/valuation/board_index/<code>.json`。
- 新增 `collect_iwencai_valuations.py` 与 `iwencai_data.py`：额度感知地调用同花顺问财官方分位与近10年每日 PE/PB 序列，支持批量问法、缓存、额度耗尽回退，并按官方“严格小于”口径计算派生分位。
- 新增 `collect_hot_sectors.py`：每日大涨板块榜单、初步原因分析（问财新闻搜索/同花顺公开新闻回退）及最相关 5 个标的，输出 `site/valuation/hot_sectors.json` 并在主页面最下方展示；非交易日自动使用最近交易日数据。
- 工作流改为每天 16:30 与次日 00:10（北京时间）自动运行，前端指数点位/估值图按“最近1个月日K、近1年月K、更早年K”自适应采样展示。

### Changed
- 主估值流水线财务缓存升级为扣非净利润口径（schema v2），新增归母净利润对照、销售净利率字段；板块详情与共享个股明细拆分存储。
- 成分股缓存改为每日小批量轮换刷新，避免集中访问同花顺详情页触发访问验证。
- 证券专属页面并入全板块详情页（`securities_board.html` / `board.html` 跳转到统一页面并定位板块）。

## [Unreleased] - 2026-12-20
### Changed
- 估值监控改为同花顺单一数据源：板块目录、成分股、现价/市盈率/流通市值、财务指标、板块历史日线全部来自同花顺；移除东方财富、腾讯行情、申万月度历史相关脚本与数据文件。
- PB 改为由同花顺现价与最新报告期每股净资产计算；营收/净利润同比改用同花顺 F10 指标并带本地缓存。
- 5年/10年分位改为基于本工作流积累的同花顺日度真实估值快照计算，样本不足 20 个时留空。

### Fixed
- 修复概念板块详情页存在产业链前置表格时解析不到成分股的问题（按表头定位主表）。
- 修复财报同比字段全部为空的问题（改由同花顺 F10 接口读取并正确解析百分比）。
- 修复内置 HTML 生成逻辑被注释误吞的 `\n` 转义问题。
- 修复历史分位日期窗口使用无连字符格式导致 ISO 日期边界比较错误的问题。

## [Unreleased] - 2025-10-21
### Added
- 新增 per-symbol 归一化实现：Stock_Data、stock_queue_dataset 支持 
orm_symbol，模型保存的 *_norm_params*.json 写入 per_symbol 映射；scripts/verify_normalization.py 支持 --norm_file 与 --ts_code 参数。
- 文档与报告全面更新为 UTF-8，docs/diagnosis_hybrid_training_inference_gap.md、ASSUMPTIONS.md、gent_report.md 记录新的归一化流程与自检步骤。
- 新增 scripts/analyze_predictions.py，统一计算 RMSE/振幅/均值指标并输出诊断 JSON，支持针对 png/test、png/predict 批量巡检。

### Changed
- 	est() / predict() 在加载模型时优先匹配 per-symbol 归一化统计，并在检测到偏差 >1e-3 时输出警告，确保训练/测试/预测使用同一尺度。
- 调整 HybridLoss 默认权重，启用波动/极值/均值/收益四项约束（0.12/0.02/0.05/0.08），并在训练/预测阶段记录 distribution_report。

### Fixed
- 修复 --full_train 1 场景下模型仅保存第一只股票归一化统计导致训练/预测偏差的问题；预测阶段不再出现 139.50 等异常值。
- 修复 Hybrid 预测中 Open 轨道输出常数、振幅塌缩的问题：增加分布告警与校准策略。

## [2.0.0] - 2024-12-28
### Added
- 迁移核心代码至 src/stock_prediction/，统一包结构并引入配置模块 config.py。
- 新增 scripts/ 目录作为命令行入口，补齐测试用例与 Makefile。

### Changed
- 将历史脚本迁移至 legacy_backup/ 以保留参考版本；统一使用 pathlib.Path 管理路径。

### Fixed
- 修复旧版导入路径异常与数值工具函数 is_number() 的正则匹配问题。
