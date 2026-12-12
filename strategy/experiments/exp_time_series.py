from strategy.factors.valuation import TimeSeriesValuation
from data_loaders.loaders import ValuationDataLoader
from datetime import date

df = ValuationDataLoader('../../datas').load()
tsv = TimeSeriesValuation(start_date=date(2010, 1, 1))
result = tsv.generate(df, keep_tmp=True)
result = result.rename({'pe_ttm_ts_alpha_zscore': 'ep_ts_alpha_zscore',
               'pb_ts_alpha_zscore': 'bp_ts_alpha_zscore',
               'ps_ttm_ts_alpha_zscore': 'sp_ts_alpha_zscore',
               'pcf_ttm_ts_alpha_zscore': 'cfp_ts_alpha_zscore'})
result.write_parquet('../../datas/factors/ts.parquet')