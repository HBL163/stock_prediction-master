# Changelog

遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/) 与语义化版本（SemVer）。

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
