'''
GARP 三维估值复合策略组装模块
1. 独立调用三个基础生成器
2. 组装标准宽表并对齐次期收益率及交易标志
3. 定义执行两层 DAG 复合因子配方
'''

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Literal, Optional, Tuple
import polars as pl

from composite import CompositeSpecResolver
from strategy.data import aligner
from strategy.data.aligner import AlignConfig, FactorReturnAligner
from strategy.factors.valuation import (MetricCatalog,
                                        PanelSchema,
                                        ValuationBusConfig,
                                        PbROEMispricingGenerator,
                                        CrossSectionalValuationGenerator,
                                        TimeSeriesValuation,
                                        )
from strategy.factors.composite import (
    CompositeCatalog,
    CompositeFactorSpec,
    CompositeFactorBuilder
)

@dataclass(frozen=True)
class GarpValuationPipelineConfig:
    start_date: Optional[date] = None

    half_life_days: int = 30
    burn_in_days: int = 10
    min_periods: int = 8
    n_pe_tiers: int = 3
    combine_mode: Literal['fixed', 'rolling_icir', 'interaction'] = 'fixed'
    fixed_weights: Dict[str, float] = None
    ic_window: int = 60
    forward_days: int = 5
    gate_factor_col: str = 'roe'
    gate_threshold: float = -0.5
    interaction_alpha: float = 0.35
    mad_n: float = 3.0
    neutralize_industry: bool = True
    neutralize_mv: bool = True
    execution_mode: Literal['open_to_open', 'close_to_close'] = 'open_to_open'

def build_garp_valuation_catalog(cfg: GarpValuationPipelineConfig) -> CompositeCatalog:
    # default_weights = cfg.fixed_weights or {
    #     'composite_section_raw': 0.35,
    #     'pe_ttm_ts_alpha_zscore': 0.25,
    #     'mispricing_pb_roe_score': 0.40
    # }

    layer1_specs = [CompositeFactorSpec(
        name = 'composite_section_raw',
        sub_factors=[
            'ep_ratio',
            'bp_ratio',
            'sp_ratio',
            'cfp_ratio',
            'dividend_yield'
        ],
        mode = 'fixed',
        weights = {
            'ep_ratio': 1.0 / 5,
            'bp_ratio': 1.0 / 5,
            'sp_ratio': 1.0 / 5,
            'cfp_ratio': 1.0 / 5,
            'dividend_yield': 1.0 / 5
        },
        # weights = default_weights if cfg.combine_mode == 'fixed' else None,
        ic_window = cfg.ic_window,
        forward_days = cfg.forward_days,
    ),
        CompositeFactorSpec(
            name='composite_ts_raw',
            sub_factors=[
                'ep_ts_alpha_zscore',
                'bp_ts_alpha_zscore',
                'sp_ts_alpha_zscore',
                'cfp_ts_alpha_zscore',
            ],
            mode = 'fixed',
            weights = {
                'ep_ts_alpha_zscore': 0.25,
                'bp_ts_alpha_zscore': 0.25,
                'sp_ts_alpha_zscore': 0.25,
                'cfp_ts_alpha_zscore': 0.25
            },
            ic_window = cfg.ic_window,
            forward_days = cfg.forward_days,
        )
    ]

    layer2_spec = CompositeFactorSpec(
        name = 'composite_valuation_alpha',
        sub_factors = ['composite_section_raw', 'composite_ts_raw', 'mispricing_pb_roe_score'],
        mode = 'fixed',
        # anchor_factor = 'composite_mispricing_alpha',
            weights = {
                'composite_section_raw': 1.0 / 3.0,
                'composite_ts_raw': 1.0 / 3.0,
                'mispricing_pb_roe_score': 1.0 / 3.0,
            },
            ic_window = cfg.ic_window,
            forward_days = cfg.forward_days,
    )

    return CompositeCatalog(specs=[*layer1_specs, layer2_spec])

def build_garp_valuation_panel(
        valuation_data: pl.DataFrame,
        market_data: pl.DataFrame,
        benchmark_data: Optional[pl.DataFrame] = None,
        schema: PanelSchema = PanelSchema(),
        cfg: GarpValuationPipelineConfig = GarpValuationPipelineConfig(),
) -> Tuple[pl.DataFrame, Dict[str, pl.DataFrame]]:
    sec_col = schema.sec_id_col
    date_col = schema.date_col
    ind_col = schema.industry_col

    val_df = valuation_data.with_columns(pl.selectors.datetime().cast(pl.Date))
    market_data = market_data.with_columns(pl.selectors.datetime().cast(pl.Date))
    benchmark_data = (
        benchmark_data.with_columns(pl.selectors.datetime().cast(pl.Date))
        if benchmark_data is not None
        else None
    )
    print(benchmark_data)

    bus_cfg = ValuationBusConfig(
        half_life_days = cfg.half_life_days,
        burn_in_days = cfg.burn_in_days,
        min_periods = cfg.min_periods,
        schema = schema
    )

    # df_mispricing = PbROEMispricingGenerator(
    #     bus_config = bus_cfg,
    #     roe_col = cfg.gate_factor_col,
    #     n_pe_tiers = cfg.n_pe_tiers
    # ).generate(val_df)
    df_mispricing = pl.read_parquet('../../datas/factors/mispricing.parquet')

    # df_cs = (
    #     CrossSectionalValuationGenerator()
    #     .generate(val_df)
    #     .select([sec_col, date_col, 'ep_ratio', 'bp_ratio', 'sp_ratio', 'cfp_ratio'])
    # )
    df_cs = pl.read_parquet('../../datas/factors/cross_sectional.parquet')
    df_cs = df_cs.drop([ind_col, 'pe_ttm', 'pb', 'ps_ttm', 'pcf_ttm', 'dividend_ttm', 'is_restructured',])
    print(df_cs.columns)

    # df_ts = TimeSeriesValuation(
    #     bus_config = bus_cfg,
    #     start_date = cfg.start_date
    # ).generate(val_df, keep_tmp=False)
    df_ts = pl.read_parquet('../../datas/factors/ts.parquet')
    df_ts = df_ts.drop([ind_col, 'pe_ttm', 'pb', 'ps_ttm', 'pcf_ttm', 'dividend_ttm', 'is_restructured'])
    print(df_ts.columns)


    keep_base_cols = [
        c  for c in [sec_col, date_col, 'total_mv', ind_col, cfg.gate_factor_col]
        if c in val_df.columns
    ]
    factor_wide_df = (
        val_df.select(keep_base_cols)
        .join(df_mispricing, on=[sec_col, date_col], how='left')
        .join(df_cs, on=[sec_col, date_col], how='left')
        .join(df_ts, on=[sec_col, date_col], how='left')
    )

    # 3.
    aligner = FactorReturnAligner(
        AlignConfig(
            date_col = date_col,
            sec_col = sec_col,
            open_col = 'adj_open',
            close_col = 'adj_close',
            volume_col = 'volume',
            market_cap_col = 'total_mv',
            industry_col = ind_col,
            execution_mode = cfg.execution_mode,
            forward_days = cfg.forward_days,
        )
    )

    factor_wide_df = factor_wide_df.drop([c for c in factor_wide_df.columns if c.startswith('_tmp')])
    aligned_panel = aligner.merge_factors_and_returns(
        factor_df = factor_wide_df,
        market_data = market_data,
        benchmark_data = benchmark_data,
        require_market_cap = True,
    )
    print(factor_wide_df.columns)

    print(aligned_panel)

    # 4. 解析 DAG 依赖并执行两层复合因子合成
    catalog = build_garp_valuation_catalog(cfg)
    plan = CompositeSpecResolver(catalog).resolve()
    builder = CompositeFactorBuilder(
        plan = plan,
        fillna_method = 'none',
        mad_n = cfg.mad_n,
        industry_col = ind_col,
        market_cap_col = 'total_mv',
        tradable_col = 'is_tradable',
    )

    final_panel_df, weight_histories = builder.build_all(
        panel_df = aligned_panel,
        forward_ret_col = 'forward_ret',
    )
    print(final_panel_df)

    return final_panel_df, weight_histories

