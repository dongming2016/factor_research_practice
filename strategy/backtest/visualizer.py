'''
基于 Altair 的量化因子与回测诊断交互式 HTML可视化报告生成器
'''

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional
import altair as alt
import polars as pl
from openpyxl.styles.builtins import title

from strategy.backtest.engine import BacktestResult

class BacktestVisualizer:
    '''量化回测诊断交互式看板生成器'''

    def __init__(self, factor_title: str = 'GARP 三维复合因子'):
        self.factor_title = factor_title
        alt.data_transformers.disable_max_rows()

    def build_quantile_nav_chart(self, bt_result: BacktestResult) -> alt.HConcatChart:
        '''1. 分层累计净值曲线 + 分层年化收益单调性柱状图'''
        daily_df = bt_result.daily_nav_df
        nav_cols = [c for c in daily_df.columns if c.startswith('nav_q')] + ['nav_bench']

        long_nav = (
            daily_df.select(['date'] + nav_cols)
            .unpivot(index='date', on = nav_cols, variable_name = 'series', value_name = 'nav')
            .with_columns(
                pl.col('series')
                .str.replace('nav_q', 'Q')
                .str.replace('nav_bench', 'Benchmark')
                .alias('group')
            )
            .to_pandas()
        )

        line_chart = (
            alt.Chart(long_nav)
            .mark_line(strokeWidth = 1.8)
            .encode(
                x = alt.X('date:T', title='交易日期'),
                y = alt.Y('nav:Q', title = '累计净值', scale=alt.Scale(zero = False)),
                color = alt.Color(
                    'group:N',
                    title = '组合分层',
                    scale = alt.Scale(scheme = 'tableau10')
                ),
                strokeDash = alt.condition(
                    alt.datum.group == 'Benchmark',
                    alt.value([5, 3]),
                    alt.value([0])
                ),
                tooltip = [
                    alt.Tooltip('date:T', title = '日期', format = '%Y-%m-%d'),
                    alt.Tooltip('group:N', title = '分组'),
                    alt.Tooltip('nav:Q', title = '净值', format = '.3f')
                ],
            )
            .properties(
                width = 620,
                height = 320,
                title = f'{self.factor_title} - 分层累计净值曲线',
            )
            .interactive()
        )

        q_stats_pd = bt_result.quantile_stats_df.to_pandas()
        bar_chart = (
            alt.Chart(q_stats_pd)
            .mark_bar(cornerRadiusTopLeft = 3, cornerRadiusTopRight = 3)
            .encode(
                x = alt.X('quantile:N', title='分层组别', sort = None),
                y = alt.Y('ann_return:Q', title = '年化收益率', axis = alt.Axis(format = '.1%')),
                color = alt.condition(
                    alt.datum.ann_return >= 0,
                    alt.value('#d62728'),
                    alt.value('#2ca02c'),
                ),
                tooltip = [
                    alt.Tooltip('quantile:N', title = '分组'),
                    alt.Tooltip("ann_return:Q", title="年化收益", format=".2%"),
                    alt.Tooltip("sharpe:Q", title="夏普比率", format=".2f"),
                    alt.Tooltip("max_drawdown:Q", title="最大回撤", format=".2%"),
                    alt.Tooltip("avg_daily_turnover:Q", title="日均换手", format=".2%"),
                ]
            )
            .properties(
                width=240,
                height=320,
                title="分层年化收益单调性检验",
            )
        )

        return alt.hconcat(line_chart, bar_chart).resolve_scale(color="independent")

    def build_excess_and_drawdown_chart(self, bt_res: BacktestResult) -> alt.VConcatChart:
        """2. 多头超额净值与水下动态回撤（Underwater Drawdown）双联图"""
        df = (
            bt_res.daily_nav_df.select(["date", "nav_excess", "nav_ls"])
            .with_columns(
                ((pl.col("nav_excess") / pl.col("nav_excess").cum_max()) - 1.0).alias("excess_dd")
            )
            .to_pandas()
        )

        # 上图：多头超额净值 vs 多空对冲净值
        long_ex = (
            bt_res.daily_nav_df.select(["date", "nav_excess", "nav_ls"])
            .unpivot(index="date", on=["nav_excess", "nav_ls"], variable_name="type", value_name="nav")
            .with_columns(
                pl.col("type")
                .replace({"nav_excess": "Top多头超额 (Top - Bench)", "nav_ls": "多空对冲 (Top - Bottom)"})
                .alias("strategy")
            )
            .to_pandas()
        )

        upper = (
            alt.Chart(long_ex)
            .mark_line(strokeWidth=2.0)
            .encode(
                x=alt.X("date:T", title=None, axis=alt.Axis(labels=False)),
                y=alt.Y("nav:Q", title="超额/对冲净值", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "strategy:N",
                    title="收益类型",
                    scale=alt.Scale(range=["#d62728", "#1f77b4"]),
                ),
                tooltip=[
                    alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"),
                    alt.Tooltip("strategy:N", title="策略"),
                    alt.Tooltip("nav:Q", title="净值", format=".3f"),
                ],
            )
            .properties(width=890, height=220, title="多头超额与多空对冲净值表现")
            .interactive()
        )

        # 下图：Top 超额水下回撤面积图
        lower = (
            alt.Chart(df)
            .mark_area(color="#ff7f0e", opacity=0.45, line={"color": "#d95f02", "strokeWidth": 1.2})
            .encode(
                x=alt.X("date:T", title="交易日期"),
                y=alt.Y("excess_dd:Q", title="超额回撤", axis=alt.Axis(format=".1%")),
                tooltip=[
                    alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"),
                    alt.Tooltip("excess_dd:Q", title="超额水下回撤", format=".2%"),
                ],
            )
            .properties(width=890, height=130, title="Top 多头超额水下动态回撤 (Underwater)")
        )

        return alt.vconcat(upper, lower, spacing=8)

    def build_ic_diagnostic_chart(self, bt_res: BacktestResult, rolling_win: int = 60) -> alt.LayerChart:
        """3. 截面 RankIC 日频柱状图 + 滚动均值与累计 RankIC 曲线"""
        ic_pd = (
            bt_res.ic_series_df.sort("date")
            .with_columns(
                pl.col("rank_ic").rolling_mean(window_size=rolling_win, min_samples=10).alias("rolling_ic"),
                pl.col("rank_ic").fill_null(0.0).cum_sum().alias("cum_ic"),
            )
            .to_pandas()
        )

        base = alt.Chart(ic_pd).encode(x=alt.X("date:T", title="交易日期"))

        # 日频 RankIC 细柱
        daily_bars = base.mark_bar(opacity=0.35, width=1.5).encode(
            y=alt.Y("rank_ic:Q", title="截面 RankIC"),
            color=alt.condition(
                alt.datum.rank_ic >= 0,
                alt.value("#d62728"),
                alt.value("#2ca02c"),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"),
                alt.Tooltip("rank_ic:Q", title="当日 RankIC", format=".4f"),
                alt.Tooltip("rolling_ic:Q", title=f"{rolling_win}日均值", format=".4f"),
            ],
        )

        # 滚动 RankIC 趋势线
        rolling_line = base.mark_line(color="#1f77b4", strokeWidth=2.0).encode(
            y=alt.Y("rolling_ic:Q"),
        )

        # 零轴参考线
        zero_rule = alt.Chart(pl.DataFrame({"y": [0.0]}).to_pandas()).mark_rule(
            color="#666666", strokeDash=[4, 4]
        ).encode(y="y:Q")

        return (
            alt.layer(daily_bars, rolling_line, zero_rule)
            .properties(
                width=890,
                height=240,
                title=f"截面 RankIC 时序稳定性诊断（柱状：日频 RankIC | 蓝线：{rolling_win}日滚动均值）",
            )
            .interactive()
        )

    def build_weight_evolution_chart(
            self,
            weight_df: pl.DataFrame,
            node_name: str = "composite_mispricing_raw",
    ) -> alt.Chart:
        """4. 复合因子动态滚动 ICIR 权重分配演变堆叠面积图"""
        w_cols = [c for c in weight_df.columns if c.startswith("w_")]
        long_w = (
            weight_df.select(["date"] + w_cols)
            .unpivot(index="date", on=w_cols, variable_name="factor", value_name="weight")
            .with_columns(pl.col("factor").str.replace("^w_", "").alias("sub_factor"))
            .to_pandas()
        )

        return (
            alt.Chart(long_w)
            .mark_area(opacity=0.8)
            .encode(
                x=alt.X("date:T", title="交易日期"),
                y=alt.Y("weight:Q", title="子因子权重占比", stack="normalize", axis=alt.Axis(format=".0%")),
                color=alt.Color("sub_factor:N", title="底层子因子", scale=alt.Scale(scheme="set2")),
                tooltip=[
                    alt.Tooltip("date:T", title="日期", format="%Y-%m-%d"),
                    alt.Tooltip("sub_factor:N", title="子因子"),
                    alt.Tooltip("weight:Q", title="分配权重", format=".2%"),
                ],
            )
            .properties(
                width=890,
                height=230,
                title=f"复合节点 [{node_name}] 动态滚动 RankIC_IR 权重演变",
            )
            .interactive()
        )

    def export_html_report(
            self,
            bt_res: BacktestResult,
            output_path: str = "reports/garp_valuation_backtest_report.html",
            weight_histories: Optional[Dict[str, pl.DataFrame]] = None,
            weight_node_name: str = "composite_mispricing_raw",
    ) -> Path:
        """组装全套诊断看板与核心绩效表，导出为独立可交互 HTML 文件"""
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        charts = [
            self.build_quantile_nav_chart(bt_res),
            self.build_excess_and_drawdown_chart(bt_res),
            self.build_ic_diagnostic_chart(bt_res),
        ]

        if weight_histories and weight_node_name in weight_histories:
            charts.append(self.build_weight_evolution_chart(weight_histories[weight_node_name], weight_node_name))

        dashboard = alt.vconcat(*charts, spacing=24).configure_axis(
            labelFontSize=11,
            titleFontSize=12,
        ).configure_title(
            fontSize=14,
            anchor="start",
        )

        # 生成顶部的核心 KPI 摘要卡片 HTML 头部
        m = bt_res.summary_metrics
        kpi_html = f"""
        <div style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 960px; margin: 20px auto; padding: 0 16px;">
            <h2 style="color: #1f2937; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px;">{self.factor_title} - 量化回测诊断报告</h2>
            <div style="display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 16px 0 24px 0;">
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                    <div style="font-size: 12px; color: #64748b;">RankIC 均值 / IR</div>
                    <div style="font-size: 18px; font-weight: 700; color: #0f172a;">{m.get('RankIC_Mean', 0):.2%} / {m.get('RankIC_IR', 0):.2f}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                    <div style="font-size: 12px; color: #64748b;">多头年化超额</div>
                    <div style="font-size: 18px; font-weight: 700; color: #dc2626;">{m.get('Excess_AnnReturn', 0):.2%}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                    <div style="font-size: 12px; color: #64748b;">超额夏普比率</div>
                    <div style="font-size: 18px; font-weight: 700; color: #0f172a;">{m.get('Excess_Sharpe', 0):.2f}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                    <div style="font-size: 12px; color: #64748b;">超额最大回撤</div>
                    <div style="font-size: 18px; font-weight: 700; color: #16a34a;">{m.get('Excess_MaxDD', 0):.2%}</div>
                </div>
                <div style="background: #f8fafc; padding: 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                    <div style="font-size: 12px; color: #64748b;">Top组日均换手</div>
                    <div style="font-size: 18px; font-weight: 700; color: #0f172a;">{m.get('Top_AvgDailyTurnover', 0):.2%}</div>
                </div>
            </div>
        </div>
        """

        # 导出 Altair HTML 并注入顶部 KPI 卡片
        raw_html = dashboard.to_html()
        final_html = raw_html.replace("<body>", f"<body>\n{kpi_html}", 1)
        out_file.write_text(final_html, encoding="utf-8")
        return out_file