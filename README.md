# factor_research_practice
本项目主要是因子投资相关内容，项目分为数据加载、因子挖掘、数据预处理、因子合成、因子回测、测试用例等部分。
factor_research/
├── datas/                                      # 本地 Parquet 基准数仓（星型存储，彼此物理隔离）
│   ├── trading_calendar.parquet                # 全局交易日历基准
│   ├── valuation_base.parquet                  # 【事实表】纯基本面估值仓 (sec_id, date, report_period, pe_ttm, pb, roe...)
│   ├── industry_daily.parquet                  # 【维表】公共日频行业分类仓 (sec_id, date, industry)
│   └── stock_status_daily.parquet              # 【维表】公共交易状态与风控仓 (sec_id, date, is_st, is_suspended)
│
├── data_loaders/                               # 数据基础设施与统一加载层
│   ├── trading_calendar.py                     # 全局线程安全交易日历单例 (TradingCalendar)
│   ├── mixins.py                               # 通用数据对齐混入类 (CalendarAwareMixin, DateFilterMixin 等)
│   ├── industry_builder.py                     # 行业区间表 -> 日频行业维表构建器 (IndustryDailyBuilder)
│   ├── status_builder.py                       # ST区间 + 停牌行情 -> 日频状态维表构建器 (StockStatusBuilder)
│   └── loaders.py                              # 统一对外数据读取入口 (IndustryDataLoader, ValuationPanelLoader 等)
│
└── strategy/
    ├── factors/                                # 原始因子挖掘与特征总线层
    │   └── valuation/
    │       ├── config.py                       # 面板契约 (PanelSchema)、指标注册表 (MetricCatalog)
    │       ├── adapters.py                     # 纯基本面 PIT 合成适配器 (FundamentalValuationAdapter)
    │       ├── utils.py                        # 批处理估值特征总线 (compute_valuation_bus)
    │       ├── incremental.py                  # 每日盘后增量状态机 (step_daily)
    │       └── factors.py                      # 业务因子封装 (TimeSeriesValuation, MispricingFactor)
    │
    ├── preprocessor/                           # 公共横截面预处理流水线 (Cross-Sectional Preprocessor)
    │   └── cross_section.py                    # 缺失值处理、MAD/分位数去极值、行业+市值中性化、Z-Score/Rank标准化
    │
    ├── alpha/                                  # 多因子合成层
    │   └── synthesizer.py                      # 消费预处理后的标准因子，执行等权 / 无未来函数滚动 RankIC_IR 加权
    │
    ├── portfolio/                              # 组合构建与风险优化层
    │   └── optimizer.py                        # 约束二次规划优化器 (行业/风格偏离、换手惩罚、涨跌停/停牌硬锁仓)
    │
    └── backtest/                               # 高保真撮合回测与可视化层
        ├── engine.py                           # T+1 Open/VWAP 撮合引擎 (跌停顺延、历史印花税分段)
        └── report_builder.py                   # 单文件交互式 ECharts HTML 投研报告生成器


[层 1：星型数仓离线+在线构建]  valuation_base.parquet + industry_daily.parquet + stock_status_daily.parquet
         │
         ▼
[层 2：统一加载与组装]    ValuationPanelLoader.load()  (自动过滤 ST、置空停牌、挂载行业)
         │
         ▼
[层 3：原始特征与因子]    compute_valuation_bus() / step_daily()  (计算时序估值等原始 Alpha)
         │
         ▼
[层 4：公共截面预处理]    CrossSectionPreprocessor.transform()  (行业中位数填充 -> MAD去极值 -> 行业市值中性化 -> Z-Score)
         │
         ▼
[层 5：合成、优化与回测]  MultiFactorSynthesizer -> PortfolioOptimizer -> AShareBacktestEngine -> BacktestHTMLReportBuilder