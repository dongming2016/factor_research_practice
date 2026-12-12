'''
基于 Polars 的高性能向量化截面分层与多空组合回测引擎：
- 严格防前视偏差
- 真实交易摩擦建模
- 完整投研归因输出
'''

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import polars as pl
from pathlib import Path
from datetime import datetime

@dataclass
class BacktestConfig:
    factor_col: str = 'garp_gated_value_z'
    ret_col: str = 'next_ret'
    date_col: str = 'date'
    sec_col: str = 'sec_id'
    tradable_col: str = 'is_tradable'
    benchmark_ret_col: str = 'bench_ret'
    n_quantiles: int = 5
    rebalance_freq: int = 4
    cost_rate: float = 0.0015 # 单边综合交易成本，含佣金、印花税、滑点
    higher_is_better: bool = True

@dataclass
class BacktestResult:
    summary_metrics: Dict[str, float]
    daily_nav_df: pl.DataFrame # 每日分层组、基准、多头超额以及多空净值曲线
    ic_series_df: pl.DataFrame # 每日截面RankIC 时序序列
    quantile_stats_df: pl.DataFrame # 各分层组年化收益、波动、夏普与换手率

    def save_parquet(
            self,
            output_dir: str | Path,
            exp_name: Optional[str] = None,
            compression: str = "zstd",
    ) -> Path:
        """
        将 BacktestResult 按粒度分表持久化至指定目录：
        1. summary_metrics.parquet: 单行核心绩效指标（附加 exp_name 与 saved_at 元数据）
        2. daily_nav.parquet: 日频分组净值与超额曲线
        3. ic_series.parquet: 日频截面 RankIC 序列
        4. quantile_stats.parquet: 各分层统计明细
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. 将标量字典转为单行 Polars DataFrame（强制统一数值列为 Float64 防止后续跨实验 concat 报错）
        meta_cols = {
            "exp_name": exp_name or out_path.name,
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        summary_df = pl.DataFrame([{**meta_cols, **self.summary_metrics}])
        summary_df.write_parquet(out_path / "summary_metrics.parquet", compression=compression)

        # 2. 存储三张明细 DataFrame（统一日期精度为 pl.Date）
        self.daily_nav_df.with_columns(pl.selectors.datetime().cast(pl.Date)).write_parquet(
            out_path / "daily_nav.parquet", compression=compression
        )
        self.ic_series_df.with_columns(pl.selectors.datetime().cast(pl.Date)).write_parquet(
            out_path / "ic_series.parquet", compression=compression
        )
        self.quantile_stats_df.write_parquet(
            out_path / "quantile_stats.parquet", compression=compression
        )

        return out_path

    @classmethod
    def load_parquet(cls, input_dir: str | Path) -> "BacktestResult":
        """从目录还原完整的 BacktestResult 对象（可直接传入 BacktestVisualizer 生成图表）"""
        in_path = Path(input_dir)
        summary_df = pl.read_parquet(in_path / "summary_metrics.parquet")
        # 剔除附加的元数据列，还原原始 summary_metrics 字典
        drop_meta = [c for c in ("exp_name", "saved_at") if c in summary_df.columns]
        summary_dict = summary_df.drop(drop_meta).to_dicts()[0] if summary_df.height > 0 else {}

        return cls(
            summary_metrics=summary_dict,
            daily_nav_df=pl.read_parquet(in_path / "daily_nav.parquet"),
            ic_series_df=pl.read_parquet(in_path / "ic_series.parquet"),
            quantile_stats_df=pl.read_parquet(in_path / "quantile_stats.parquet"),
        )

class VectorizeFactorBacktest:
    def __init__(self, config: BacktestConfig):
        if config.n_quantiles < 2:
            raise ValueError('n_quantiles should be >= 2')
        if config.rebalance_freq < 1:
            raise ValueError('rebalance_freq should be >= 1')
        self.cfg = config

    def _compute_ic_series(self, df: pl.DataFrame) -> pl.DataFrame:
        valid = df.filter(
            pl.col(self.cfg.factor_col).is_not_null(),
            pl.col(self.cfg.ret_col).is_not_null(),
        )

        ic_df = (
            valid.group_by(self.cfg.date_col)
            .agg(
                pl.corr(
                    pl.col(self.cfg.factor_col).rank(),
                    pl.col(self.cfg.ret_col).rank(),
                    method='pearson'
                ).alias('rank_ic'),
                pl.len().alias('sample_count')
            )
        )

        return ic_df

    def _assign_target_weights(self, df: pl.DataFrame) -> pl.DataFrame:
        '''
        调仓日生成各分层组的等权目标持仓权重，非调仓日沿用前一期持仓权重
        - 若某只股票在调仓日不可交易，则无法新买入，保持原权重或剔除出新开仓池
        :param df:
        :return:
        '''
        cfg = self.cfg
        all_dates = df.select(cfg.date_col).unique().sort(cfg.date_col)[cfg.date_col].to_list()
        rebalance_dates = set(all_dates[::cfg.rebalance_freq])

        # 1. 仅在调仓日基于可交易且因子非空的股票划分分位数
        cond_valid = pl.col(cfg.factor_col).is_not_null() & pl.col(cfg.date_col).is_in(list(rebalance_dates))
        if cfg.tradable_col and cfg.tradable_col in df.columns:
            cond_valid = cond_valid & pl.col(cfg.tradable_col).fill_null(False)
        valid_factor = pl.when(cond_valid).then(pl.col(cfg.factor_col)).otherwise(None)

        # 1. 基于 valid_factor 排名（不可交易或非调仓日自动为 null，不参与排名）
        rank_expr = (
            valid_factor.rank(method="average").over(cfg.date_col)
            if cfg.higher_is_better
            else (-valid_factor).rank(method="average").over(cfg.date_col)
        )
        valid_cnt_expr = valid_factor.count().over(cfg.date_col)

        # 2. 分母用 clip(lower_bound=1) 防御非调仓日 valid_cnt_expr == 0 产生 inf
        safe_denom = valid_cnt_expr.clip(lower_bound=1)

        df = df.with_columns(
            pl.when(cond_valid & (valid_cnt_expr >= cfg.n_quantiles))
            .then(
                ((rank_expr - 1.0) / safe_denom * cfg.n_quantiles)
                .floor()
                .cast(pl.Int32)
                .clip(0, cfg.n_quantiles - 1)
                + 1
            )
            .otherwise(None)
            .alias("_rebal_group")
        )

        weight_cols: List[pl.Expr] = []
        for q in range(1, cfg.n_quantiles + 1):
            in_q = pl.col('_rebal_group') == q
            w_expr = (
                pl.when(pl.col(cfg.date_col).is_in(list(rebalance_dates)))
                .then(
                    pl.when(in_q)
                    .then(1.0 / in_q.sum().over(cfg.date_col))
                    .otherwise(0.0)
                )
                .otherwise(None)
                .alias(f'_target_w_q{q}')
            )
            weight_cols.append(w_expr)

        df = df.with_columns(weight_cols).sort([cfg.sec_col, cfg.date_col])

        ffill_exprs = [
            pl.col(f'_target_w_q{q}')
            .forward_fill()
            .over(cfg.sec_col)
            .fill_null(0.0)
            .alias(f'w_q{q}')
            for q in range(1, cfg.n_quantiles + 1)
        ]
        df = df.with_columns(ffill_exprs).drop(
            ['_rebal_group'] + [f'_target_w_q{q}' for q in range(1, cfg.n_quantiles + 1)]
        )

        return df

    def run(self, df: pl.DataFrame) -> BacktestResult:
        cfg = self.cfg
        required_cols = [cfg.date_col, cfg.sec_col, cfg.factor_col, cfg.ret_col]
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f'missing columns: {missing}')

        ic_series_df = self._compute_ic_series(df)
        weighted_df = self._assign_target_weights(df)

        agg_exprs = []
        weighted_df = weighted_df.sort([cfg.sec_col, cfg.date_col])
        delta_w_exprs = [
            (pl.col(f'w_q{q}') - pl.col(f'w_q{q}').shift(1).over(cfg.sec_col).fill_null(0.0))
            .abs()
            .alias(f'_dw_q{q}')
            for q in range(1, cfg.n_quantiles + 1)
        ]
        weighted_df = weighted_df.with_columns(delta_w_exprs)

        for q in range(1, cfg.n_quantiles + 1):
            w_col = f'w_q{q}'
            turnover_expr = (pl.col(f'_dw_q{q}').sum() * 0.5).alias(f'turnover_q{q}')

            gross_ret_expr = (
            (pl.col(w_col) * pl.col(cfg.ret_col).fill_null(0.0))
                .sum()
                .alias(f'gross_ret_q{q}')
            )

            agg_exprs.extend([turnover_expr, gross_ret_expr])

        if cfg.benchmark_ret_col and cfg.benchmark_ret_col in weighted_df.columns:
            agg_exprs.append(pl.col(cfg.benchmark_ret_col).first().fill_null(0.0).alias('benchmark_ret'))
        else:
            agg_exprs.append(pl.col(cfg.ret_col).mean().fill_null(0.0).alias('benchmark_ret'))
        daily_df = weighted_df.group_by(cfg.date_col).agg(agg_exprs).sort(cfg.date_col)

        net_ret_exprs: List[pl.Expr] = []
        for q in range(1, cfg.n_quantiles + 1):
            net_ret_exprs.append(
                (pl.col(f'gross_ret_q{q}') - pl.col(f'turnover_q{q}') * 2.0 * cfg.cost_rate)
                .alias(f'net_ret_q{q}')
            )
        daily_df = daily_df.with_columns(net_ret_exprs)

        top_q = cfg.n_quantiles
        daily_df = daily_df.with_columns(
            (pl.col(f'net_ret_q{top_q}') - pl.col(f'benchmark_ret')).alias('excess_ret'),
            (pl.col(f'net_ret_q{top_q}') - pl.col(f'net_ret_q1')).alias('ls_ret'),
        )

        nav_exprs = [
            (1.0 + pl.col(f'net_ret_q{q}')).cum_prod().alias(f'nav_q{q}')
            for q in range(1, cfg.n_quantiles + 1)
        ] + [
            (1.0 + pl.col('benchmark_ret')).cum_prod().alias('nav_bench'),
            (1.0 + pl.col('excess_ret')).cum_prod().alias('nav_excess'),
            (1.0 + pl.col('ls_ret')).cum_prod().alias('nav_ls'),
        ]
        daily_df = daily_df.with_columns(nav_exprs)

        summary, q_stats = self._summarize_performance(daily_df, ic_series_df)
        return BacktestResult(
            summary_metrics = summary,
            daily_nav_df = daily_df,
            ic_series_df = ic_series_df,
            quantile_stats_df = q_stats,
        )

    @staticmethod
    def _calc_return_stats(ret_arr: np.ndarray, ann_factor: int = 252) -> Tuple[float, float, float, float]:
        if len(ret_arr) == 0:
            return 0.0, 0.0, 0.0, 0.0
        nav = np.cumprod(1.0 + ret_arr)
        ann_ret = float(nav[-1] ** (ann_factor / len(ret_arr)) - 1.0)
        ann_vol = float(np.std(ret_arr, ddof=1) * np.sqrt(ann_factor)) if len(ret_arr) > 1 else 0.0
        sharpe = ann_ret / ann_vol if ann_vol > 1e-8 else 0.0
        peak = np.maximum.accumulate(nav)
        max_dd = float(np.min((nav - peak) / peak))
        return ann_ret, ann_vol, max_dd, sharpe

    def _summarize_performance(self,
                               daily_df: pl.DataFrame,
                               ic_series_df: pl.DataFrame) -> Tuple[Dict[str, float], pl.DataFrame]:
        cfg = self.cfg
        ic_arr = ic_series_df['rank_ic'].drop_nulls().to_numpy()
        ic_arr = ic_arr[np.isfinite(ic_arr)]
        ic_mean = float(np.mean(ic_arr)) if len(ic_arr) > 0 else 0.0
        ic_std = float(np.std(ic_arr)) if len(ic_arr) > 1 else 0.0
        icir = ic_mean / ic_std if ic_std > 1e-8 else 0.0
        ic_win_rate = float(np.mean(ic_arr > 0)) if len(ic_arr) > 0 else 0.0

        q_rows = []
        for q in range(1, cfg.n_quantiles + 1):
            r_arr = daily_df[f'net_ret_q{q}'].to_numpy()
            t_arr = daily_df[f'turnover_q{q}'].to_numpy()
            ann_ret, ann_vol, max_dd, sharpe = self._calc_return_stats(r_arr)
            q_rows.append({
                'quantile': f'Q{q}' + (' (Top)' if q == cfg.n_quantiles else (' (Bottom)' if q == 1 else '')),
                'ann_return': round(ann_ret, 4),
                'ann_vol': round(ann_vol, 4),
                'sharpe': round(sharpe, 4),
                'max_drawdown': round(max_dd, 4),
                'avg_daily_turnover': round(float(np.mean(t_arr)), 4),
            })

        q_stast_df = pl.DataFrame(q_rows)

        ex_ret, ex_vol, ex_mdd, ex_sharpe = self._calc_return_stats(daily_df['excess_ret'].to_numpy())
        ls_ret, ls_vol, ls_mdd, ls_sharpe = self._calc_return_stats(daily_df['ls_ret'].to_numpy())
        top_turnover = float(daily_df[f'turnover_q{cfg.n_quantiles}'].mean())

        summary = {
            'RankIC_Mean': round(ic_mean, 4),
            'RankIC_IR': round(icir, 4),
            'RankIC_WinRate': round(ic_win_rate, 4),
            'Excess_AnnReturn': round(ex_ret, 4),
            'Excess_Sharpe': round(ex_sharpe, 4),
            'Excess_MaxDD': round(ex_mdd, 4),
            'LongShort_AnnReturn': round(ls_ret, 4),
            'LongShort_Sharpe': round(ls_sharpe, 4),
            'LongShort_MaxDD': round(ls_mdd, 4),
            'Top_AvgDailyTurnover': round(top_turnover, 4),
        }

        return summary, q_stast_df
