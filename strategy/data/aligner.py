'''
基于 Polars 的因子与行情收益率无前视偏差对齐模块
- 严格区分交易执行方式（open_to_open vs close_to_open),生成 T 日收盘视角下的 T + 1 期单日结算收益率 `next_ret`
- 自动计算 N 日滚动前瞻累计收益率 `forward_ret` (供滚动 IC/ICIR 动态加权使用）
- 默认保留并对齐截面中性化所需的市值列 (`total_mv`,`ln_mv`) 与行业列 (`industry`)
'''

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional
import polars as pl

ExecutionPriceMode = Literal['open_to_open', 'close_to_close']

@dataclass
class AlignConfig:
    date_col: str = 'date'
    sec_col: str = 'sec_id'
    open_col: str = 'open'
    close_col: str = 'close'
    prev_close_col: str = 'prev_close'
    volume_col: str = 'volume'
    market_cap_col: str = 'total_mv'
    industry_col: str = 'industry'
    auto_compute_ln_mv: bool = True
    limit_up_col: Optional[str] = 'limit_up'
    limit_down_col: Optional[str] = 'limit_down'
    execution_mode: ExecutionPriceMode = 'open_to_open'
    forward_days: int = 5
    limit_treshold: float = 0.098


class FactorReturnAligner:
    def __init__(self, config: AlignConfig = AlignConfig()):
        self.config = config

    def compute_market_returns(self, market_data: pl.DataFrame) -> pl.DataFrame:
        '''
        1. `next_ret` T 日收盘生成信号，T+1 日建仓并持有1个交易日的收益率
        2. `forward_ret`: T 日收盘生成信号， 未来 `forward_days` 个交易日的累积持仓收益率
        3. `is_tradable`: T + 1 日调仓时刻是否具备正常买入流动性
        :param market_data:
        :return:
        '''
        cfg = self.config
        df = market_data.sort([cfg.sec_col, cfg.date_col])

        # 1. 判断是否处于停牌或一字板不可买入状态
        is_suspended = pl.col(cfg.volume_col).fill_null(0.0) <= 0.0
        if cfg.limit_up_col and cfg.limit_down_col:
            is_one_word_up = pl.col(cfg.open_col) >= (pl.col(cfg.limit_up_col) - 1e-4)
        else:
            prev_c = (
                pl.col(cfg.prev_close_col)
                if cfg.prev_close_col in df.columns
                else pl.col(cfg.col).shift(1).over(cfg.sec_col)
            )
            is_one_word_up = (pl.col(cfg.limit_up_col) / prev_c - 1) >= cfg.limit_treshold

        # 当日是否买入 -> 向左移动 1 天
        can_buy_today = (~is_suspended) & (~is_one_word_up)
        df = df.with_columns(
            can_buy_today.shift(-1).over(cfg.sec_col).fill_null(False).alias('is_tradable'),
        )

        # 2. 计算 T 日视角下的次期单日持仓收益率 `next_ret`
        if cfg.execution_mode == 'open_to_open':
            next_ret_expr = (
                pl.col(cfg.open_col).shift(-2).over(cfg.sec_col)
                / pl.col(cfg.open_col).shift(-1).over(cfg.sec_col)
                - 1.0
            )
        elif cfg.execution_mode == 'close_to_close':
            next_ret_expr = (
                pl.col(cfg.close_col).shift(-1).over(cfg.sec_col)
                / pl.col(cfg.close_col).over(cfg.sec_col)
                - 1.0
            )
        else:
            raise ValueError(f'unsupported execution mode: {cfg.execution_mode}')

        df = df.with_columns(next_ret_expr.alias('next_ret'))

        # 3. 计算前瞻 `forward_days` 日累计收益率 `forward_ret`
        forward_days = cfg.forward_days
        if cfg.execution_mode == 'open_to_open':
            fwd_ret_expr = (
                pl.col(cfg.open_col).shift(-forward_days - 1).over(cfg.sec_col)
                / pl.col(cfg.open_col).shift(-1).over(cfg.sec_col)
                - 1.0
            )
        else:
            fwd_ret_expr = (
                pl.col(cfg.close_col).shift(-forward_days).over(cfg.sec_col)
                / pl.col(cfg.close_col).over(cfg.sec_col)
                - 1.0
            )
        df = df.with_columns(fwd_ret_expr.alias('forward_ret'))
        return df

    def merge_factors_and_returns(
            self,
            factor_df: pl.DataFrame,
            market_data: pl.DataFrame,
            benchmark_data: Optional[pl.DataFrame] = None,
            bench_ret_col: str = 'benchmark_ret',
            benchmark_code: str = '000922.CSI',
            extra_ret_col: Optional[str] = None,
            require_market_cap: bool = True,
    ) -> pl.DataFrame:
        '''
        将原始/复合因子面板与计算好前瞻收益的行情表、基准指数收益表安全左连接
        并默认保留市值 (total_mv / ln_mv) 与行业(industry)元数据列
        :param factor_df:
        :param market_data:
        :param benchmark_data:
        :param bench_ret_col:
        :param extra_ret_col:
        :param require_market_cap:
        :return:
        '''
        cfg = self.config
        align_mkt = self.compute_market_returns(market_data)

        # 基础必选列
        select_cols: List[str] = [cfg.date_col, cfg.sec_col, 'next_ret', 'forward_ret', 'is_tradable']

        # 默认自动带入市值与行业列, 若因子df中无，则从market_value中取
        for meta_col in [cfg.market_cap_col, cfg.industry_col]:
            if meta_col and meta_col in align_mkt.columns and meta_col not in factor_df.columns and meta_col not in select_cols:
                select_cols.append(meta_col)

        # 额外指定的其他行情特征列
        for col in extra_ret_col or []:
            if col in align_mkt.columns and col not in select_cols and col not in factor_df.columns:
                select_cols.append(col)

        mkt_sub = align_mkt.select(select_cols)

        # 以因子面板为主表进行left join
        merged_df = factor_df.join(
            mkt_sub,
            on = [cfg.date_col, cfg.sec_col],
            how = 'left',
        )

        # 校验市值列是否成功整合
        if require_market_cap and cfg.market_cap_col not in merged_df.columns:
            raise KeyError(f'market_cap_col not found in {cfg.market_cap_col}')

        # 自动计算对数市值 `ln_mv` （剔除 <= 0 的异常值避免产生 -inf/NaN)
        if cfg.auto_compute_ln_mv and cfg.market_cap_col in merged_df.columns and 'ln_mv' not in merged_df.columns:
            merged_df = merged_df.with_columns(
                pl.when(pl.col(cfg.market_cap_col) > 0)
                .then(pl.col(cfg.market_cap_col).log())
                .otherwise(None)
                .alias('ln_mv')
            )

        if benchmark_data is not None:
            benchmark_sorted = benchmark_data.filter(pl.col('benchmark_code') == benchmark_code).sort(cfg.date_col).drop('benchmark_code')

            if cfg.execution_mode == 'open_to_open' and cfg.open_col in benchmark_sorted.columns:
                benchmark_ret_expr = pl.col(cfg.open_col).shift(-2) / pl.col(cfg.open_col).shift(-1) - 1.0
            else:
                benchmark_ret_expr = pl.col(cfg.close_col).shift(-1) / pl.col(cfg.close_col) - 1.0
            merged_df = merged_df.join(
                benchmark_sorted.select(pl.col(cfg.date_col), benchmark_ret_expr.alias(bench_ret_col)),
                on = cfg.date_col,
                how = 'left',
            )

        return merged_df.sort([cfg.date_col, cfg.sec_col])
