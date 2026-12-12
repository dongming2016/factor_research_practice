'''
支持多层级嵌套(Hierarchical Factor Tree)
- 自动对 CompositeCatalog 的因子以来图执行拓扑排序 （DAG）， 支持任意深度的逐层复合
- 直接复用 FactorPreprocessor.process_line 进行批量缺失值填充、过滤不可交易、MAD 去极值、 行业市值中性化 与 Z-Score 标准化
- 支持固定先验权重(fixed)、无未来函数滚动 Rank_IC_IR 动态合成 （rolling_icir) 及防价值陷阱门控交互 (interaction)
- 支持全历史批处理与盘后单日增量推断 (external_weights_map)
'''

from __future__ import annotations

from asyncio import base_subprocess
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Tuple, Union, Callable
import numpy as np
import polars as pl

from strategy.factors.composite.config import CompositeCatalog, CompositeFactorSpec
from strategy.factors.composite.resolver import CompositeExecutionPlan, CompositeSpecResolver
from preprocessor.preprocessor import FactorPreprocessor, FillMethod

@dataclass
class StepContext:
    '''单步执行制毒上下文：封装当前节点的输入映射与运行期环境'''
    col_map: Dict[str, str]
    forward_ret_col: str = 'forward_ret'
    external_weights: Optional[Dict[str, float]] = None,
    weight_histories: Dict[str, pl.DataFrame] = field(default_factory=dict)

    def record_weights(
            self,
            factor_name: str,
            weights_df: pl.DataFrame,
    ):
        self.weight_histories[factor_name] = weights_df

# 统一策略签名
CompositeOpFn = Callable[[pl.DataFrame, CompositeFactorSpec, StepContext], pl.DataFrame]

# 全局策略分发表
_COMPOSITE_MODE_REGISTRY: Dict[str, CompositeOpFn] = {}

def register_composite_op(mode: str) -> Callable[[CompositeOpFn], CompositeOpFn]:
    '''注册装饰器'''
    def decorator(func: CompositeOpFn) -> CompositeOpFn:
        if mode in _COMPOSITE_MODE_REGISTRY:
            raise ValueError(f'复合策略模式 "{mode}" 已被注册')
        _COMPOSITE_MODE_REGISTRY[mode] = func
        return func
    return decorator

def get_registered_composite_op() -> Tuple[str,...]:
    return tuple(_COMPOSITE_MODE_REGISTRY.keys())

def _finalize_output(
        df: pl.DataFrame,
        spec: CompositeFactorSpec,
) -> pl.DataFrame:
    if spec.standardize_output:
        return FactorPreprocessor.standardize_zscore(df, factor_col = spec.name)
    return df

@register_composite_op('fixed')
def _build_fixed(
        df: pl.DataFrame,
        spec: CompositeFactorSpec,
        ctx: StepContext,
) -> pl.DataFrame:
    sub_list = list(spec.sub_factors)
    if spec.weights:
        raw_w = np.array([spec.weights.get(c, 0) for c in sub_list], dtype=np.float64)
        w_sum = np.sum(np.abs(raw_w))
        norm_w = raw_w / w_sum if w_sum > 1e-12 else np.full(len(sub_list), 1 / len(sub_list)) # 若未设定权重，则等权
    else:
        norm_w = np.full(len(sub_list), 1 / len(sub_list))

    expr = pl.sum_horizontal(
        pl.col(ctx.col_map[c]).fill_null(0.0) * float(w)
        for c, w in zip(sub_list, norm_w)
    ).alias(spec.name)
    df = df.with_columns(expr)

    return _finalize_output(df, spec)

@register_composite_op('interaction')
def _build_interaction(
        df: pl.DataFrame,
        spec: CompositeFactorSpec,
        ctx: StepContext,
):
    '''
    防价值陷阱门控交互复合
    - 当 gate < gate_threshold 且 anchor > 0 (伪低估陷阱）时，对主信号执行 0.5 倍衰减惩罚
    - 当 gate 与 anchor 同时为正（戴维斯双击共振）时，通过 1 + alpha * tanh(gate) 放大主信号
    :param df:
    :param spec:
    :param col_map:
    :return:
    '''
    if not spec.anchor_factor or not spec.gate_factor:
        raise ValueError(f'交互复合因子 "{spec.name}" 必须制定 anchor_factor 与gate_factor')

    a_col = ctx.col_map[spec.anchor_factor]
    g_col = ctx.col_map[spec.gate_factor]
    alpha = float(spec.interaction_alpha)
    thresh = float(spec.gate_threshold)

    gate_tanh = pl.col(g_col).fill_null(0.0).tanh()
    base_signal = pl.col(a_col).fill_null(0.0) * (1.0 + alpha * gate_tanh)

    a = pl.col(a_col).fill_null(0.0)
    g = pl.col(g_col).fill_null(0.0)
    g_tanh = g.tanh()

    # 四象限： g < gate and a < threshold是极其特殊情形
    gated_expr = (
        pl.when((g < thresh) & (a > 0.0))
        .then(base_signal * 0.5 + 0.3 * g.fill_null(0.0))
        .when((g < thresh) & (a <= 0.0))
        .then(a * (1.0 + alpha * g_tanh.abs() + 0.3 * g))
        .otherwise(
            pl.when( a> 0.0)
            .then(base_signal + 0.2 * g)
            .otherwise(a * (1.0 - alpha * g_tanh.clip(0.0, 1.0)) + 0.2 * g)
        .alias(spec.name))
    )

    df = df.with_columns(gated_expr)

    return _finalize_output(df, spec)

@register_composite_op('rolling_icir')
def _build_rolling_icir(
        df: pl.DataFrame,
        spec: CompositeFactorSpec,
        ctx: StepContext,
) -> pl.DataFrame:
    '''
    无未来函数滚动 rank_ic_ir 动态加权
    :param df:
    :param spec:
    :param col_map:
    :param forward_ret_col:
    :param external_weights:
    :return:
    '''
    sub_list = list(spec.sub_factors)
    std_cols = [ctx.col_map[c] for c in sub_list]
    k = len(std_cols)
    external_weights = ctx.external_weights_map.get(spec.name) if ctx.external_weights_map else None

    if external_weights is not None:
        w_arr = np.array([external_weights.get(c, 1.0 / k) for c in sub_list], dtype=np.float64)
        s = np.sum(np.abs(w_arr))
        w_arr = w_arr / s if s > 1e-12 else np.full(k, 1.0 / k)
        expr = pl.sum_horizontal(pl.col(sc).fill_null(0.0) * float(w) for sc, w in zip(std_cols, w_arr)).alias(spec.name)
        df = df.with_columns(expr)

        return _finalize_output(df, spec)

    forward_ret_col = ctx.forward_ret_col
    if forward_ret_col not in df.columns:
        raise KeyError(f'滚动 ICIR 复合因子 "{spec.name}" 需要前瞻收益列 "{forward_ret_col}"')

    ic_exprs = [
        pl.corr(pl.col(sc).rank(), pl.col(forward_ret_col).rank(), method='pearson').alias(sc)
        for sc in std_cols
    ]

    ic_df = (
        df.filter(pl.col(forward_ret_col).is_not_null())
        .group_by('date')
        .agg(ic_exprs)
        .sort('date')
    )

    dates = ic_df['date'].to_list()
    ic_mat = ic_df.select(std_cols)
    n_days = len(dates)
    weights_mat = np.full((n_days, k), 1.0 / k, dtype=np.float64)

    lag = spec.forward_days
    win = spec.ic_window

    for t in range(lag + 20, n_days):
        end_idx = t - lag
        start_idx = max(0, end_idx - win + 1)
        hist_ic = ic_mat[start_idx : end_idx + 1]

        if spec.ic_halflife is not None and len(hist_ic) > 1:
            ages = np.arange(len(hist_ic) - 1, -1, -1, dtype=np.float64)
            decay = np.power(0.5, ages / spec.ic_halflife)
            decay /= np.sum(decay)
            ic_mean = np.nansum(hist_ic * decay[:, None], axis=0)
            ic_var = np.nansum(decay[:, None] * (hist_ic - ic_mean) ** 2, axis=0)
            ic_std = np.sqrt(np.maximum(ic_var, 1e-8))
        else:
            ic_mean = np.nanmean(hist_ic, axis=0)
            ic_std = np.maximum(np.nanstd(hist_ic, axis=0), 1e-8)

        icir = ic_mean / ic_std

        if spec.clip_negative_ic:
            icir = np.maximum(icir, 0.0)

        s = np.nansum(np.abs(icir))
        if s > 1e-8:
            weights_mat[t] = icir / s

    weight_history_df = pl.DataFrame(
        {'date': dates, **{f'w_{c}': weights_mat[:, j] for j, c in enumerate(sub_list)}}
    )
    ctx.record_weights(spec.name, weight_history_df)

    joined = df.join(weight_history_df, on = 'date', how = 'left')
    col_map = ctx.col_map
    weighted_expr = pl.sum_horizontal(
        pl.col(col_map[c]).fill_null(0.0) * pl.col(f'w_{c}').fill_null(1.0 / k) for c in sub_list
    ).alias(spec.name)

    joined = joined.with_columns(weighted_expr).drop(f'w_{c}' for c in sub_list)

    return _finalize_output(joined, spec)

class CompositeFactorBuilder:
    '''
    多层树状复合因子构建器
    '''
    def __init__(
            self,
            plan: CompositeExecutionPlan,
            fillna_method: FillMethod = 'none',
            mad_n: float = 3.0,
            industry_col: Optional[str] = 'industry',
            market_cap_col: Optional[str] = 'total_mv',
            tradable_col: Optional[str] = 'is_tradable',
            custom_strategies: Optional[Dict[str, CompositeOpFn]] = None,
    ):
        self.plan = plan
        self.fillna_method = fillna_method
        self.mad_n = mad_n
        self.industry_col = industry_col
        self.market_cap_col = market_cap_col
        self.tradable_col = tradable_col

        self.strategies : Dict[str, CompositeOpFn] = {
            **_COMPOSITE_MODE_REGISTRY,
            **(custom_strategies or {})
        }

    def _prepare_inputs(
            self,
            panel_df: pl.DataFrame,
            spec: CompositeFactorSpec,
            generated_composites: Set[str]
    ) -> Tuple[pl.DataFrame, Dict[str, str]]:
        '''
        准备当前层级复合因子的输入列
        :param panel_df:
        :param spec:
        :param generated_composites:
        :return:
        '''
        deps = CompositeSpecResolver.get_direct_dependencies(spec)
        if not spec.preprocess_before_combine:
            return panel_df, {c: c for c in deps}

        col_map: Dict[str, str] = {}
        need_proc: list[str] = []

        for c in deps:
            if c in generated_composites:
                col_map[c] = c
            else:
                std_name = f'{c}_std'
                col_map[c] = std_name
                if std_name not in panel_df.columns:
                    need_proc.append(c)

        if need_proc:
            panel_df = FactorPreprocessor.process_pipeline(
                df = panel_df,
                factor_col = need_proc,
                group_col = 'date',
                tradable_filter_col= self.tradable_col,
                fillna_method = self.fillna_method,
                mad_n = self.mad_n,
                industry_col = self.industry_col,
                market_cap_col = self.market_cap_col,
                output_suffix = '_std'
            )

        return panel_df, col_map


    def build_all(
            self,
            panel_df: pl.DataFrame,
            forward_ret_col: str = 'forward_ret',
            keep_intermediate_std: bool = False,
            external_weights_map: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Tuple[pl.DataFrame, Dict[str, pl.DataFrame]]:
        '''
        按 ExecutionPlan 拓扑顺序执行全链路复合因子构建：
        :param panel_df:
        :param forward_ret_col:
        :param keep_intermediate:
        :param external_weights_map:
        :return:
        '''
        missing_leaves = [c for c in self.plan.leaf_factors if c not in panel_df.columns]
        if missing_leaves:
            raise KeyError(f'输入面板缺少必须的底层原始因子列: {missing_leaves}')

        work_df = panel_df
        generated: Set[str] = set()
        weight_histories: Dict[str, pl.DataFrame] = {}

        for spec in self.plan.ordered_specs:
            strategy_fn = self.strategies.get(spec.mode)
            if strategy_fn is None:
                raise  ValueError(
                    f'不支持的复合模式： "{spec.mode}"，当前已注册模式： "{list(self.strategies.keys())}"'
                )

            work_df, col_map = self._prepare_inputs(work_df, spec, generated,)
            print(work_df)
            ctx = StepContext(
                col_map = col_map,
                forward_ret_col = forward_ret_col,
                external_weights = external_weights_map,
                weight_histories = weight_histories
            )
            work_df = strategy_fn(work_df, spec, ctx)
            generated.add(spec.name)

        if not keep_intermediate_std:
            std_to_drop = [
                c for c in work_df.columns
                if c.endswith('_std') and c not in panel_df.columns
            ]

            if std_to_drop:
                work_df = work_df.drop(std_to_drop)

        return work_df, weight_histories

