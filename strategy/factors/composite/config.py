'''
复合因子配置契约： 支持固定逻辑加权、滚动ICIR动态加权及条件交互增强
'''
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional, Sequence

@dataclass
class CompositeFactorSpec:
    name: str # 复合因子列名
    sub_factors: Sequence[str] # 参与合成的子因子名列表
    mode: Literal['fixed', 'rolling_icir', 'interaction'] = 'fixed'
    weights: Optional[Dict[str, float]] = None
    forward_days: int = 20
    ic_window: int = 120
    ic_halflife: Optional[int] = 60
    clip_negative_ic: bool = True
    anchor_factor: Optional[str] = None # 主因子
    gate_factor: Optional[str] = None # 门控因子
    gate_threshold: float = -0.5
    interaction_threshold: float = 0.3
    interaction_alpha: float = 0.35 # 交互共振项系数： anchor * (1 + alpha * tanh(gate))
    preprocess_before_combine: bool = True # 是否对子因子先做预处理
    standardize_output: bool = True # 输出复合因子是否最终截面 Z-score

@dataclass
class CompositeCatalog:
    specs: Sequence[CompositeFactorSpec] = field(default_factory=list)

    @classmethod
    def default_fundamental_catalog(cls) -> CompositeCatalog:
        return cls(specs=[
            CompositeFactorSpec(
                name='cross_section_valuation',
                sub_factors=['ep_ration', 'bp_ratio', 'sp_ratio', 'cfp_ratio', 'dividend_yield'],
                mode='fixed',
                weights={
                    'ep_ration': 0.2,
                    'bp_ratio': 0.2,
                    'sp_ratio': 0.2,
                    'cfp_ratio': 0.2,
                    'dividend_yield': 0.2,
                }
            ),
            CompositeFactorSpec(
                name='garp_gated_valuation', # growth at a reasonable price
                sub_factors=['ep_ration', 'roe'],
                mode='interaction',
                anchor_factor='ep_ration',
                gate_factor='roe',
                gate_threshold=-0.5,
                interaction_threshold=0.35,
            ),
        ])