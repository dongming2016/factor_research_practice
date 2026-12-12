from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Union, List, Iterable
import os
import pandas as pd
import polars as pl
from utils.FileUtils import FileUtils

class MarketDailyAdapter:
    '''
    市场行情构建器
    '''
    DEFAULT_COL_MAPPING: dict[str, str] = {
        'S_INFO_WINDCODE': 'sec_id',
        'TRADE_DT': 'date',
        'S_DQ_OPEN': 'open',
        'S_DQ_CLOSE': 'close',
        'S_DQ_PRECLOSE': 'prev_close',
        'S_DQ_ADJOPEN': 'adj_open',
        'S_DQ_ADJCLOSE': 'adj_close',
        'S_DQ_VOLUME': 'volume',
        'S_DQ_LIMIT': 'limit_up',
        'S_DQ_STOPPING': 'limit_down',
        'S_DQ_TRADESTATUS': 'trade_status',
        'price_date': 'date',
        'index_code': 'benchmark_code',
        'open': 'adj_open',
        'close': 'adj_close',
    }

    def transfer(
            self,
            market_data_source: Union[str, Path]
    ) -> pl.DataFrame:
        market_data = pd.read_csv(market_data_source)
        market_data.rename(columns=self.DEFAULT_COL_MAPPING, inplace=True)
        market_data.date = pd.to_datetime(market_data.date.astype(str).str.replace('-', '').astype(int).astype(str))
        result_df = pl.from_pandas(market_data)
        result_df = result_df.with_columns(pl.col('date').cast(pl.Date))

        return result_df

    @staticmethod
    def save(panel_df: pl.DataFrame,
            output_path: Union[str, Path],
            compression: str = 'zstd'):
        return FileUtils.save(panel_df, output_path, compression)


if __name__ == '__main__':
    adapter = MarketDailyAdapter()
    df = MarketDailyAdapter().transfer(
        market_data_source='../origin_datas/market_data.csv'
    )
    index_df = MarketDailyAdapter().transfer(
        market_data_source='../origin_datas/benchmark_data.csv'
    )
    adapter.save(df, output_path='../datas/market_daily.parquet')
    adapter.save(index_df, output_path='../datas/benchmark_daily.parquet')

