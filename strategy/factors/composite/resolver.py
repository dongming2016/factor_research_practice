from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Dict, Optional, Sequence, Set

from strategy.factors.composite.config import CompositeCatalog, CompositeFactorSpec

@dataclass(frozen=True)
class CompositeExecutionPlan:
    '''
    解析后静态执行计划(不可变对象，可直接传递给 Builder 执行）
    '''
    ordered_specs: List[CompositeFactorSpec] # 按依赖顺序排列的拓扑序列
    leaf_factors: List[str]
    composite_names: Set[str] # 本次计划将生成的所有中间及顶层复合因子名

class CompositeSpecResolver:
    '''
    复合因子配方图解析器 (纯静态分析、令数据依赖）
    '''

    def __init__(self, catalog: CompositeCatalog):
        self.catalog = catalog
        self._specs_by_name: Dict[str, CompositeFactorSpec] = {}
        for spec in catalog.specs:
            if spec.name in self._specs_by_name:
                raise ValueError(f"Spec {spec.name} already exists in CompositeCatalog")
            self._validate_single_spec(spec)
            self._specs_by_name[spec.name] = spec

    @staticmethod
    def _validate_single_spec(spec: CompositeFactorSpec) -> None:
        if not spec.sub_factors:
            raise ValueError(f"Spec {spec.name} has no sub factors")
        if spec.mode == 'interaction' and (not spec.anchor_factor or not spec.gate_factor):
            raise ValueError(f"Spec {spec.name} has no anchor or gate factors")

    @staticmethod
    def get_direct_dependencies(spec: CompositeFactorSpec) -> List[str]:
        '''获取单个配方直接依赖的子因子（保持定义顺序去重）,只相差一级'''
        deps = list(spec.sub_factors)
        if spec.mode == 'interaction':
            if not spec.anchor_factor or not spec.gate_factor:
                raise ValueError(f"Spec {spec.name} has no anchor or gate factors")
            for extra in (spec.anchor_factor, spec.gate_factor):
                if extra not in deps:
                    deps.append(extra)
        return deps

    def _collect_required_names(self, targets: Optional[Sequence[str]] = None) -> Set[str]:
        '''指定 targets ，反向回溯提取最小必需子图'''
        if targets is None:
            return set(self._specs_by_name.keys())

        required: Set[str] = set()
        stack = list(targets)
        while stack: # 深度优先遍历
            curr = stack.pop()
            if curr not in self._specs_by_name:
                raise KeyError(f"Spec {curr} not in CompositeCatalog")
            if curr not in required:
                required.add(curr)
                for dep in self.get_direct_dependencies(self._specs_by_name[curr]):
                    if dep in self._specs_by_name:
                        stack.append(dep)
        return required

    def resolve(self, targets: Optional[Sequence[str]] = None) -> CompositeExecutionPlan:
        '''
        指定仅构建的目标复合因子列表
        :param targets:
        :return:
        '''
        active_names = self._collect_required_names(targets)
        in_degree: Dict[str, int] = {name: 0 for name in active_names}
        adj: Dict[str, List[str]]= {name: [] for name in active_names}
        leaf_set: List[str] = []
        seen_leaves: Set[str] = set()

        for name in active_names:
            spec = self._specs_by_name[name]
            for dep in self.get_direct_dependencies(spec):
                if dep in active_names:
                    adj[dep].append(name)
                    in_degree[name] += 1
                elif dep not in seen_leaves: #
                    seen_leaves.add(dep)
                    leaf_set.append(dep)

        # 保持用户原始定义顺序的稳定拓扑排序
        queque = deque([
            spec.name for spec in self.catalog.specs
            if spec.name in active_names and in_degree[spec.name] == 0
        ])
        ordered_specs: List[CompositeFactorSpec] = []

        while queque:
            curr = queque.popleft()
            ordered_specs.append(self._specs_by_name[curr])
            for nxt in adj[curr]:
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    queque.append(nxt)

        if len(ordered_specs) != len(active_names):
            unresolved_specs = [k for k, v in in_degree.items() if v > 0]
            raise ValueError(f"Unresolved specs {unresolved_specs}")

        return CompositeExecutionPlan(
            ordered_specs = ordered_specs,
            leaf_factors = leaf_set,
            composite_names = active_names,
        )
