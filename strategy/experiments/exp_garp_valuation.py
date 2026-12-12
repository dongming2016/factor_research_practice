from data_loaders.loaders import ValuationDataLoader
from strategy.pipelines.garp_valuation import GarpValuationPipelineConfig, build_garp_valuation_panel
from strategy.backtest.engine import BacktestConfig, VectorizeFactorBacktest
import polars as pl
from datetime import date

START_DATE = '2016-01-01'

val_df = ValuationDataLoader('../../datas').load(
    start_date = START_DATE,
    meta_file = 'meta_daily.parquet',
    fundamental_file = 'financial_base.parquet'
)

market_df = (
    pl.scan_parquet('../../datas/market_daily.parquet')
    .with_columns(pl.selectors.datetime().cast(pl.Date))
    .filter(pl.col('date') >= date.fromisoformat(START_DATE))
    # .select(['sec_id', 'date', 'adj_open', 'adj_close', 'volume', 'limit_up'])
    .collect()
)
print('2222222', market_df)

panel_df, weight_histories = build_garp_valuation_panel(
    valuation_data = val_df,
    market_data = market_df,
    cfg = GarpValuationPipelineConfig(combine_mode = 'fixed', ic_window = 40),
    benchmark_data = pl.read_parquet('../../datas/benchmark_daily.parquet')
)
panel_df.write_parquet('../../datas/composite_factor.parquet')

bt_res = VectorizeFactorBacktest(
    BacktestConfig(factor_col = 'composite_valuation_alpha', ret_col = 'next_ret', rebalance_freq = 20)
).run(panel_df)
bt_res.save_parquet(output_dir = '../../datas/backtest_result/garp_rolling_icir_60d', exp_name='garp_rolling_icir_60d')
print(bt_res.summary_metrics)
from strategy.backtest.visualizer import BacktestVisualizer
BacktestVisualizer().export_html_report(bt_res, "reports/garp_report.html")
# from utils.FileUtils import FileUtils
# FileUtils.save(bt_res, '../../datas/garp_valuation.parquet')