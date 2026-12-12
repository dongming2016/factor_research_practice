"""
preprocessor.py
- 截面特征工程预处理核心流水线
- 包含：MAD 去极值、robost Z-Score 标准化、OLS 截面行业与市值中性化
- 特点：零 Python 行循环、零方差防御、奇异矩阵容错
"""
from pyexpat import features
from typing import List, Optional, Union, Literal, Sequence
# import numpy as np
# import pandas as pd
import polars as pl
import polars_ols as pls # 倒入并自动注册 Polars OLS 命名空间拓展

FillMethod = Literal['none', 'industry_median', 'market_median', 'zero']
# 使用polars_ols代替 numpy的好处
# polars-ols 是 Polars 官方生态推荐的 Rust 原生扩展插件
# 1. 纯 Rust 内存运算，零拷贝：回归过程完全停留在 Arrow 缓冲区中，无需向 Python / NumPy 转换数据；
# 2. 表达式原生支持（.over("date")）：可以直接配合 .over("date") 在 Rust 底层多线程并行执行每个截面的回归；
# 3. 原生支持分类变量（行业哑变量）与残差提取：直接通过 .least_squares.ols(..., mode="residuals") 提取残差。
# 中性化的意义是将市值和行业从因子中剥离出去，减少影响。

class FactorPreprocessor:
    # ==================== 0. 截面缺失值填充 ===============
    '''
    多因子界面特征预处理器
    '''
    @staticmethod
    def _normalize_cols(factor_col: Union[str, Sequence[str]]) -> list[str]:
        # 将单列或多列转化为统一格式，并去除多列中的重复项
        return [factor_col] if isinstance(factor_col, str) else list(dict.fromkeys(factor_col))

    @staticmethod
    def fill_missing(
            df: pl.DataFrame,
            factor_col: Union[str, Sequence[str]],
            method:FillMethod = 'industry_median',
            group_col: str = 'date',
            industry_col: Optional[str] = 'industry',
    ):
        '''
        截面缺失值与 NaN 填充
        - 'none': 保持原样，适合但因子
        - 'industry_median': 用同日行业中位数填充，若整个行业全空则使用同日全市场中位数兜底 多因子合成可能合适
        - 'market_median': 同日全市场中位数填充
        - 'zero': 0.0
        :param df:
        :param factor_col:
        :param method:
        :param group_col:
        :param industry_col:
        :return:
        '''
        if method == 'none':
            return df

        cols = FactorPreprocessor._normalize_cols(factor_col)
        if not cols:
            return df

        exprs = []
        for col in cols:
            s = pl.col(col).cast(pl.Float64).fill_nan(None)
            if method == 'industry_median' and industry_col and industry_col in df.columns:
                ind_med = s.median().over([group_col, industry_col])
                mkt_med = s.median().over([group_col])
                exprs.append(pl.coalesce(s, ind_med, mkt_med).alias(col))
            elif method == 'market_median':
                mkt_med = s.median().over([group_col])
                exprs.append(pl.coalesce(s, mkt_med).alias(col))
            elif method == 'zero':
                exprs.append(s.fill_null(0.0).alias(col))
            else:
                raise ValueError(f'不支持的缺失值填充策略：{method}')

        return df.with_columns(exprs)

    # ============== 1. 基础算子：MAD去极值 ==============
    @staticmethod
    def winsorized_mad(
            df: pl.DataFrame,
            factor_col: Union[str, Sequence[str]],
            n: float = 3.0,
            group_col: str = 'date',
    ):
        '''
        改为支持多因子MAD
        中位数绝对偏差去极值(Median Absolute Deviation, MAD: 好处避免了方差去极值时带来的不稳定因素干扰导致的最终极值未去除干净)
        算法：
            median = Median(x)
            MAD = Median(|X - median|)
            upper = median + n * 1.4826 * MAD
            lower = median - n * 1.4826 * MAD
        :param df:
        :param factor_col:
        :param n:
        :param group_col:
        :return:
        '''
        cols = FactorPreprocessor._normalize_cols(factor_col)
        df = FactorPreprocessor.clean_cols(cols, df)

        exprs = []
        for col in cols:
            # 1.计算截面中位数
            median_expr = pl.col(col).median().over(group_col)

            # 2. 计算截面离差中位数 MAD
            mad_expr = (
                (pl.col(col) - median_expr).abs().median().over(group_col)
            )

            # 3. 构造 1.4826 标准化渐进上下界
            scale = 1.4826
            upper_bound = median_expr + n * scale * mad_expr
            lower_bound = median_expr - n * scale * mad_expr
            exprs.append(
                pl.col(col)
                .clip(lower_bound, upper_bound)
                .alias(col)
            )

        # 4. 向量化 clip 截断
        return df.with_columns(exprs)

    @staticmethod
    def standardize_zscore(
            df: pl.DataFrame,
            factor_col: Union[str, Sequence[str]],
            group_col: str = 'date',
            epsilon: float = 1e-8,
    ) -> pl.DataFrame:
        '''
        截面 Z-Score 标准化 (带零方差与极小方差防御）：
            z = (x - mean(x)) / std(x)
            当 std < eps 时， 强制置0，防止毒性数据（NaN/inf)污染优化器
        :param df:
        :param factor_col:
        :param group_col:
        :param epsilon:
        :return:
        '''
        cols = FactorPreprocessor._normalize_cols(factor_col)
        exprs = []
        df = FactorPreprocessor.clean_cols(cols, df)

        for col in cols:
            print(col)
            mean_expr = pl.col(col).mean().over(group_col)
            std_expr = pl.col(col).std().over(group_col)
            is_degenerate = (
                    std_expr.is_null()
                    | std_expr.is_nan()
                    | (std_expr < epsilon)
            )

            exprs.append(
                pl.when(pl.col(col).is_null())
                .then(None)
                .when(is_degenerate)
                .then(0.0)
                .otherwise((pl.col(col) - mean_expr) / std_expr)
                .alias(col)
            )

        return df.with_columns(exprs)

    @staticmethod
    def clean_cols(cols: list[str], df: pl.DataFrame) -> pl.DataFrame:
        # 1. 前置净化：将 IEEE 浮点 NaN 与 Inf 转为 Polars 原生 null，防止 mean()/std() 跨截面传染
        clean_exprs = [
            pl.when(pl.col(c).is_nan() | pl.col(c).is_infinite())
            .then(None)
            .otherwise(pl.col(c))
            .alias(c)
            for c in cols
            if c in df.columns and df.schema[c].is_float()
        ]
        if clean_exprs:
            df = df.with_columns(clean_exprs)
        return df

    @staticmethod
    def _build_neutral_features(
            df: pl.DataFrame,
            industry_col: Optional[str] = 'industry',
            market_cap_col: Optional[str] = 'total_mv',
    ):
        features_to_drop: list[str] = []
        target_features: list[str] = []
        working_df = df
        if market_cap_col and market_cap_col in working_df.columns:
            ln_mv_col = '__ln_market_cap'
            working_df = working_df.with_columns(
                pl.col(market_cap_col).clip(1.0).log().alias(ln_mv_col)
            )
            target_features.append(ln_mv_col)
            features_to_drop.append(ln_mv_col)

            # 2. 构造行业哑变量
        if industry_col and industry_col in working_df.columns:
            # 使用select的原因是ind_dummies variable后续需要被用到
            ind_dummies = working_df.select(industry_col).to_dummies(drop_first=True)
            dummy_cols = ind_dummies.columns
            target_features.extend(dummy_cols)
            features_to_drop.extend(dummy_cols)

            # 水平拼接至主表,这个比pandas的concat好记多了
            working_df = pl.concat([working_df, ind_dummies], how='horizontal')

        return working_df, target_features, features_to_drop

    @staticmethod
    def neutralize(
            df: pl.DataFrame,
            factor_col: Union[str, Sequence[str]],
            group_col: str = 'date',
            id_col: str = 'sec_id',
            industry_col: Optional[str] = 'industry',
            market_cap_col: Optional[str] = 'total_mv',
    ) -> pl.DataFrame:
        """
        基于 Frisch-Waugh-Lovell (FWL) 定理的截面行业与市值中性化：
        1. 若指定 industry_col，先在 [date, industry] 内部做组内去均值（彻底消除全表哑变量奇异矩阵问题）
        2. 若指定 market_cap_col，再对去均值后的 ln(total_mv) 做截面一元 OLS 回归提取残差
        """
        has_ind = bool(industry_col and industry_col in df.columns)
        has_mv = bool(market_cap_col and market_cap_col in df.columns)
        if not has_ind and not has_mv:
            return df

        cols = FactorPreprocessor._normalize_cols(factor_col)
        df = FactorPreprocessor.clean_cols(cols, df)

        working_df = df
        temp_cols: list[str] = []

        # 1. 构造对数市值列（并按行业中心化）
        if has_mv:
            ln_mv_col = "__ln_market_cap"
            mv_expr = (
                pl.when(pl.col(market_cap_col).is_nan() | pl.col(market_cap_col).is_infinite())
                .then(None)
                .otherwise(pl.col(market_cap_col))
                .clip(1.0)
                .log()
            )
            working_df = working_df.with_columns(mv_expr.alias(ln_mv_col))
            if has_ind:
                working_df = working_df.with_columns(
                    (pl.col(ln_mv_col) - pl.col(ln_mv_col).mean().over([group_col, industry_col])).alias(ln_mv_col)
                )
            else:
                working_df = working_df.with_columns(
                    (pl.col(ln_mv_col) - pl.col(ln_mv_col).mean().over(group_col)).alias(ln_mv_col)
                )
            temp_cols.append(ln_mv_col)

        # 2. 对每个因子先做行业去均值，再对市值残差回归（纯封闭解，零奇异矩阵风险）
        exprs = []
        for col in cols:
            y_expr = pl.col(col)
            if has_ind:
                y_expr = y_expr - y_expr.mean().over([group_col, industry_col])
            else:
                y_expr = y_expr - y_expr.mean().over(group_col)

            if has_mv:
                x_expr = pl.col("__ln_market_cap")
                # 仅在 y 与 x 均非空的有效子集上计算截面斜率 beta = cov(x, y) / var(x)
                valid = y_expr.is_not_null() & x_expr.is_not_null()
                y_v = pl.when(valid).then(y_expr).otherwise(None)
                x_v = pl.when(valid).then(x_expr).otherwise(None)

                cov_xy = (x_v * y_v).mean().over(group_col) - x_v.mean().over(group_col) * y_v.mean().over(group_col)
                var_x = x_v.var(ddof=0).over(group_col)
                beta = pl.when(var_x.fill_null(0.0) > 1e-12).then(cov_xy / var_x).otherwise(0.0)
                resid = y_expr - beta * x_expr
                exprs.append(resid.alias(col))
            else:
                exprs.append(y_expr.alias(col))

        neutralized_df = working_df.with_columns(exprs)
        if temp_cols:
            neutralized_df = neutralized_df.drop(temp_cols)

        return FactorPreprocessor.clean_cols(cols, neutralized_df)

    # ================== 4. 一键处理流水线 (Pipeline) ==================
    @staticmethod
    def process_pipeline(
            df: pl.DataFrame,
            factor_col: Union[str, Sequence[str]],
            group_col: str = 'date',
            tradable_filter_col: Optional[str] = 'is_tradable',
            fillna_method: FillMethod = 'none',
            mad_n: float = 3.0,
            industry_col: Optional[str] = 'industry',
            market_cap_col: Optional[str] = 'total_mv',
            output_suffix: Optional[str] = '',
    ) -> pl.DataFrame:
        '''
        工业级全流程预处理流水线 (纯 Rust 向量化算子流）
        1. 过滤不可交易样本
        2. MAD 去极值
        3. polars-ols 截面中性化
        4. 截面 Z-Score
        :param cls:
        :param df:
        :param factor_col:
        :param group_col:
        :param tradable_filter_col:
        :param mad_n:
        :param industry_col:
        :param market_cap_col:
        :param fillna_method:
        :param output_suffix:
        :return:
        '''
        orig_cols = FactorPreprocessor._normalize_cols(factor_col)
        if not orig_cols:
            return df

        working_df = df
        # 1. 过滤可交易股票
        if tradable_filter_col and tradable_filter_col in working_df.columns:
            working_df = working_df.filter(pl.col(tradable_filter_col))

        # 增加目标列，避免对原始数据污染
        target_cols = [f'{c}{output_suffix}' if output_suffix else c for c in orig_cols]
        working_df = working_df.with_columns([
            pl.col(orig).cast(pl.Float64).fill_nan(None).alias(tgt)
            for orig, tgt in zip(orig_cols, target_cols)
        ])

        # 2. 截面缺失值填充
        if fillna_method != 'none':
            working_df = FactorPreprocessor.fill_missing(
                working_df,
                factor_col = target_cols,
                method=fillna_method,
                group_col = group_col,
                industry_col = industry_col)

        # 3. MAD
        working_df = FactorPreprocessor.winsorized_mad(
            working_df,factor_col = target_cols, n = mad_n, group_col = group_col
        )

        # 3. 截面 OLS 中性化, 如果没有行业或市场列就跳过
        if industry_col or market_cap_col:
            working_df = FactorPreprocessor.neutralize(
                working_df,
                factor_col = target_cols,
                group_col = group_col,
                industry_col = industry_col,
                market_cap_col = market_cap_col
            )

        # 4. z-score
        processed_df = FactorPreprocessor.standardize_zscore(
            working_df, factor_col = target_cols, group_col = group_col
        )

        return processed_df
