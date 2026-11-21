# -*- coding: utf-8 -*-
"""跨公式求解器：前向链式推导 + 单变量数值反解。

与“只按一张公式卡算”不同，本模块可以在 32 张公式卡之间寻找一条从已知量
到目标量的最短路径，例如：
  EV100=12、ISO=400、N=8 -> 先由 EV_ISO 得 EV_ISO=14 -> 再由 EV100 反解 t
  f、N、c、s -> 先由超焦距得 H -> 再由景深总深得 DOF

反解只针对单调/局部单调区间做“扫描 + 二分”，并校验范围、条件和残差；
多根时会明确标注，不静默选一个。求解过程完全确定性，不调用 LLM。

算法概览
--------
- 状态 = 当前已知符号集合（值统一用规范单位）；
- 动作 = 前向（输入齐全 -> 算输出）或反解（输出已知、恰好一个输入未知）；
- 搜索 = 优先队列（代价 = 步数 + 公式偏好），限制深度与状态数；
- 模拟 = 按计划逐步用 `calc.evaluate_card` 真正计算，任一步失败则回退。
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .calc import (
    CalcError, ConditionViolationError, EvaluationError, InvalidInputError,
    evaluate_card, get_variable,
)
from .config import (
    SOLVER_BISECTION_ITERS, SOLVER_MAX_DEPTH, SOLVER_MAX_STATES, SOLVER_SCAN_POINTS,
)
from .units import canonical_unit_for_symbol, convert_unit, format_number
from tools.common_utils import var_meta


@dataclass
class SolveAction:
    """搜索中的一个“动作”：用某张公式卡前向计算或反解一个符号。"""
    formula_id: str
    kind: str                 # forward / inverse
    add: str                  # 新增到已知集合的符号
    unknown: str = ""         # inverse 时被反解的输入符号
    cost: float = 1.0         # 该动作的代价（越小越优先）


@dataclass
class SolveStep:
    """实际执行的一步计算，带公式、页码、代入、残差，供回答展示与自校验。"""
    kind: str
    formula_id: str
    formula_name: str
    page: int
    section: str
    inputs: Dict[str, float] = field(default_factory=dict)
    output_symbol: str = ""
    output_value: float = 0.0
    output_unit: str = ""
    substitution: str = ""
    expression: str = ""
    residual: Optional[float] = None
    multiple_roots: bool = False
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind, "formula_id": self.formula_id, "formula_name": self.formula_name,
            "page": self.page, "section": self.section, "inputs": self.inputs,
            "output_symbol": self.output_symbol, "output_value": self.output_value,
            "output_unit": self.output_unit, "substitution": self.substitution,
            "expression": self.expression, "residual": self.residual,
            "multiple_roots": self.multiple_roots, "note": self.note,
        }


@dataclass
class SolveResult:
    """求解结果：成功与否、目标值、计划、步骤、缺参数、错误码等。"""
    ok: bool
    target: str
    value: Optional[float] = None
    unit: str = ""
    plan: List[SolveAction] = field(default_factory=list)
    steps: List[SolveStep] = field(default_factory=list)
    values: Dict[str, float] = field(default_factory=dict)
    missing: List[Dict[str, Any]] = field(default_factory=list)
    error: str = ""
    error_code: str = ""
    multiple_roots: bool = False
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok, "target": self.target, "value": self.value, "unit": self.unit,
            "plan": [a.__dict__ for a in self.plan],
            "steps": [s.to_dict() for s in self.steps],
            "values": self.values, "missing": self.missing,
            "error": self.error, "error_code": self.error_code,
            "multiple_roots": self.multiple_roots, "elapsed_ms": self.elapsed_ms,
        }


class FormulaSolver:
    """在全部公式卡上做 A* 式搜索，找到一条可验证的计算链。"""

    def __init__(self, cards: Sequence[Dict[str, Any]]):
        self.cards = list(cards)
        self.by_id = {c["id"]: c for c in self.cards}
        # 每个符号的规范单位：同符号多张卡时取第一次出现（通常一致）。
        self.canonical: Dict[str, str] = {}
        for card in self.cards:
            for var in card.get("variables", []):
                self.canonical.setdefault(
                    var["symbol"],
                    canonical_unit_for_symbol(var["symbol"], var.get("unit", "")),
                )

    # ------------------------------------------------------------------
    # 单位
    # ------------------------------------------------------------------
    def canonical_unit(self, symbol: str, fallback: str = "") -> str:
        """查符号的规范单位；未登记时按 fallback 推断。"""
        return self.canonical.get(symbol) or canonical_unit_for_symbol(symbol, fallback)

    def _to_card(self, value: float, symbol: str, card_unit: str) -> float:
        """规范单位 -> 公式卡单位。"""
        return convert_unit(float(value), self.canonical_unit(symbol), card_unit)

    def _to_canonical(self, value: float, card_unit: str, symbol: str) -> float:
        """公式卡单位 -> 规范单位。"""
        return convert_unit(float(value), card_unit, self.canonical_unit(symbol))

    def _prepare_known(self, known: Mapping[str, Any],
                       units: Optional[Mapping[str, str]] = None) -> Dict[str, float]:
        """把用户已知量统一换算到规范单位。"""
        out: Dict[str, float] = {}
        for symbol, raw in known.items():
            value = float(raw)
            unit = (units or {}).get(symbol) or self.canonical_unit(symbol)
            out[symbol] = convert_unit(value, unit, self.canonical_unit(symbol))
        return out

    # ------------------------------------------------------------------
    # 公式能力
    # ------------------------------------------------------------------
    @staticmethod
    def _input_symbols(card: Dict[str, Any]) -> List[str]:
        return [v["symbol"] for v in card.get("variables", []) if v.get("role") == "input"]

    @staticmethod
    def _derived_symbols(card: Dict[str, Any]) -> List[str]:
        return [v["symbol"] for v in card.get("variables", []) if v.get("role") == "derived"]

    def _dependencies_ready(self, card: Dict[str, Any], known: set) -> bool:
        """派生变量要么已知，要么其依赖映射的输入都已知。"""
        for symbol in self._derived_symbols(card):
            if symbol in known:
                continue
            spec = (card.get("depends_on") or {}).get(symbol) or {}
            if not spec:
                return False
            for current in (spec.get("input_map") or {}).values():
                if current not in known:
                    return False
        return True

    def _can_forward(self, card: Dict[str, Any], known: set) -> bool:
        """前向条件：输出未知、所有 input 已知、派生依赖就绪。"""
        if card["output_symbol"] in known:
            return False
        if not all(s in known for s in self._input_symbols(card)):
            return False
        return self._dependencies_ready(card, known)

    def _can_inverse(self, card: Dict[str, Any], known: set) -> Optional[str]:
        """反解条件：输出已知、恰好一个 input 未知、派生依赖就绪。"""
        if card["output_symbol"] not in known:
            return None
        missing = [s for s in self._input_symbols(card) if s not in known]
        if len(missing) != 1:
            return None
        unknown = missing[0]
        if not self._dependencies_ready(card, known):
            return None
        return unknown

    def _generate_actions(self, known: set, preferred_formula: Optional[str] = None,
                          frontier: str = "") -> List[SolveAction]:
        """列出当前状态下所有合法动作，并按代价排序。

        `frontier` 是上一步新推导出的符号：使用它的公式会更便宜，鼓励
        “沿着刚算出的量继续推”，形成自然的链式路径。
        """
        actions: List[SolveAction] = []
        for card in self.cards:
            base = 0.55 if preferred_formula and card["id"] == preferred_formula else 1.0
            uses_frontier = bool(frontier) and any(
                v["symbol"] == frontier for v in card.get("variables", [])
            )
            if self._can_forward(card, known):
                cost = base - (0.5 if uses_frontier else 0.0)
                actions.append(SolveAction(
                    formula_id=card["id"], kind="forward", add=card["output_symbol"],
                    cost=max(0.3, cost),
                ))
            unknown = self._can_inverse(card, known)
            if unknown:
                cost = base + 0.25 - (0.5 if uses_frontier else 0.0)
                actions.append(SolveAction(
                    formula_id=card["id"], kind="inverse", add=unknown, unknown=unknown,
                    cost=max(0.3, cost),
                ))
        # 排序键包含 formula_id/kind/unknown，保证同代价时顺序稳定、可复现。
        actions.sort(key=lambda a: (a.cost, a.formula_id, a.kind, a.unknown))
        return actions

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def solve(self, target: str, known: Mapping[str, Any],
              units: Optional[Mapping[str, str]] = None,
              preferred_formula: Optional[str] = None,
              max_depth: int = SOLVER_MAX_DEPTH) -> SolveResult:
        """求解 `target`，返回 `SolveResult`。

        搜索使用优先队列：从“已知集合”出发，每次应用一个动作扩展状态；
        一旦某条计划的模拟计算成功并得到目标值，立即返回。
        """
        started = time.perf_counter()
        try:
            known_values = self._prepare_known(known, units)
        except Exception as exc:
            return SolveResult(False, target, error=f"单位换算失败：{exc}", error_code="unit_error")
        target_unit = self.canonical_unit(target)

        # 目标已经由用户直接给出：无需计算。
        if target in known_values:
            return SolveResult(True, target, known_values[target], target_unit,
                               values=dict(known_values), elapsed_ms=_ms(started))

        start = frozenset(known_values.keys())
        counter = itertools.count()
        # 堆元素： (累计代价, 深度, 插入序号, 已知集合, 动作计划)
        heap: List[Tuple[float, int, int, frozenset, Tuple[SolveAction, ...]]] = []
        heapq.heappush(heap, (0.0, 0, next(counter), start, ()))
        best: Dict[frozenset, float] = {start: 0.0}  # 每个已知集合的最低代价，防止重复展开
        states = 0
        fallback_error = ""

        while heap and states < SOLVER_MAX_STATES:
            cost, depth, _, state, plan = heapq.heappop(heap)
            states += 1

            # 找到目标：真正模拟执行整条计划，成功才算数。
            if target in state:
                result = self._simulate(target, known_values, list(plan), started)
                if result.ok:
                    return result
                fallback_error = result.error
                continue
            if depth >= max_depth:
                continue

            frontier = plan[-1].add if plan else ""
            actions = self._generate_actions(set(state), preferred_formula, frontier)

            # 第一步优先试“首选公式”，避免把恰好共享输入的无公式拿来硬算。
            if not plan and preferred_formula:
                preferred_actions = [a for a in actions if a.formula_id == preferred_formula]
                if preferred_actions:
                    actions = preferred_actions

            for action in actions:
                new_state = frozenset(set(state) | {action.add})
                new_cost = cost + action.cost
                if new_state in best and best[new_state] <= new_cost + 1e-9:
                    continue
                best[new_state] = new_cost
                heapq.heappush(heap, (new_cost, depth + 1, next(counter), new_state, plan + (action,)))

        # 搜索失败：尽量给出“缺哪些参数”的诊断。
        missing = self.missing_for_target(target, known_values)
        if not missing:
            missing = self._generic_missing(target)
        error = fallback_error or (
            f"没有找到从已知量到 {target} 的可验证计算链"
            + (f"（已搜索 {states} 个状态）" if states >= SOLVER_MAX_STATES else "")
        )
        return SolveResult(False, target, unit=target_unit, missing=missing,
                           error=error, error_code="no_plan", elapsed_ms=_ms(started))

    # ------------------------------------------------------------------
    # 计划模拟
    # ------------------------------------------------------------------
    def _simulate(self, target: str, known: Dict[str, float],
                  plan: List[SolveAction], started: float) -> SolveResult:
        """按计划逐步真实计算；任何一步出错都返回失败（而不是带着错误继续）。"""
        values = dict(known)
        steps: List[SolveStep] = []
        try:
            for action in plan:
                card = self.by_id[action.formula_id]
                if action.kind == "forward":
                    step = self._forward(card, values)
                else:
                    step = self._inverse(card, values, action.unknown)
                values[step.output_symbol] = step.output_value
                steps.append(step)
        except CalcError as exc:
            return SolveResult(False, target, plan=plan, steps=steps, values=values,
                               missing=exc.details.get("missing", []),
                               error=exc.message, error_code=exc.code,
                               elapsed_ms=_ms(started))
        except Exception as exc:
            return SolveResult(False, target, plan=plan, steps=steps, values=values,
                               error=f"{type(exc).__name__}: {exc}", error_code="internal_error",
                               elapsed_ms=_ms(started))
        if target not in values:
            return SolveResult(False, target, plan=plan, steps=steps, values=values,
                               error=f"计划结束但未得到 {target}", error_code="no_plan",
                               elapsed_ms=_ms(started))
        multiple = any(s.multiple_roots for s in steps)
        return SolveResult(
            True, target, values[target], self.canonical_unit(target),
            plan=plan, steps=steps, values=values, multiple_roots=multiple,
            elapsed_ms=_ms(started),
        )

    def _provided_for_card(self, card: Dict[str, Any], values: Mapping[str, float],
                           exclude: Optional[str] = None) -> Dict[str, float]:
        """从规范单位的已知值中挑出该卡可用输入，并换算成卡片单位。

        `exclude` 用于反解：被反解的未知输入要从 provided 中排除。
        """
        out: Dict[str, float] = {}
        for var in card.get("variables", []):
            symbol = var["symbol"]
            if symbol == exclude or symbol not in values:
                continue
            if var.get("role") == "output":
                continue
            out[symbol] = self._to_card(values[symbol], symbol, var.get("unit", ""))
        return out

    def _forward(self, card: Dict[str, Any], values: Mapping[str, float]) -> SolveStep:
        """前向计算一步：输入齐全，直接调用 `evaluate_card`。"""
        provided = self._provided_for_card(card, values)
        result = evaluate_card(card, provided, self.by_id, allow_output_unit=None)
        out = result["output"]
        canonical = self._to_canonical(out["value"], out["unit"], out["symbol"])
        return SolveStep(
            kind="forward", formula_id=card["id"], formula_name=card["name"],
            page=int(card["source"]["page"]), section=card["source"].get("section", ""),
            inputs={k: values[k] for k in values if k in {v["symbol"] for v in card["variables"]}},
            output_symbol=out["symbol"], output_value=canonical,
            output_unit=self.canonical_unit(out["symbol"]),
            substitution=result.get("substitution", ""), expression=card["expression"],
            note="前向代入",
        )

    def _inverse(self, card: Dict[str, Any], values: Mapping[str, float],
                 unknown: str) -> SolveStep:
        """反解一步：输出已知，数值反解一个未知输入。"""
        out_var = get_variable(card, card["output_symbol"])
        target_value = self._to_card(values[card["output_symbol"]], card["output_symbol"], out_var["unit"])
        provided = self._provided_for_card(card, values, exclude=unknown)
        value_card, residual, multiple = self._invert_numeric(card, provided, unknown, target_value)
        canonical = self._to_canonical(value_card, get_variable(card, unknown)["unit"], unknown)
        return SolveStep(
            kind="inverse", formula_id=card["id"], formula_name=card["name"],
            page=int(card["source"]["page"]), section=card["source"].get("section", ""),
            inputs={k: values[k] for k in values if k in {v["symbol"] for v in card["variables"]}},
            output_symbol=unknown, output_value=canonical,
            output_unit=self.canonical_unit(unknown),
            substitution=f"由 {card['display']} 反解 {unknown}",
            expression=card["expression"], residual=residual, multiple_roots=multiple,
            note="数值反解（扫描 + 二分）",
        )

    def _invert_numeric(self, card: Dict[str, Any], provided: Dict[str, float],
                        unknown: str, target_value: float) -> Tuple[float, float, bool]:
        """在未知变量的 [min, max] 范围内扫描，找到 f(x)=输出-目标 的根。

        返回 (根, 残差, 是否多根)。找不到根时抛 `ConditionViolationError` 并给出
        最小残差位置，便于诊断；残差过大时拒绝结果。
        """
        var = get_variable(card, unknown)
        if var.get("role") != "input":
            raise InvalidInputError(f"{card['id']} 只支持反解 input 变量，{unknown} 是 {var.get('role')}")
        lo, hi = float(var["min"]), float(var["max"])
        # 时间/ISO/光圈等必须为正的量，把下界抬到极小正数，避免 0 处的定义域问题。
        if lo <= 0 and hi > 0 and unknown in {"t", "t_base", "t1", "ISO", "ISO1", "ISO2", "N", "f", "c", "s", "d"}:
            lo = max(lo, 1e-9)
        grid = self._grid(lo, hi)

        def f(x: float) -> Optional[float]:
            """返回输出与目标的差；条件不满足时返回 None（该点不可用）。"""
            try:
                result = evaluate_card(card, {**provided, unknown: x}, self.by_id, allow_output_unit=None)
                return float(result["output"]["value"]) - float(target_value)
            except CalcError:
                return None

        evaluated: List[Tuple[float, Optional[float]]] = [(x, f(x)) for x in grid]
        valid = [(x, y) for x, y in evaluated if y is not None and math.isfinite(y)]
        if not valid:
            raise ConditionViolationError(
                f"反解 {unknown} 时，变量范围内没有任何满足条件的点；请检查参数与适用条件。",
                {"formula_id": card["id"], "unknown": unknown, "range": [lo, hi]},
            )

        scale = max(1.0, abs(target_value))
        tolerance = 1e-9 * scale
        roots: List[float] = []

        # 1) 扫描点本身接近 0 的，直接作为根。
        for x, y in valid:
            if abs(y) <= tolerance:
                roots.append(x)
        # 2) 相邻点变号：二分细化。
        for (x1, y1), (x2, y2) in zip(valid, valid[1:]):
            if y1 is None or y2 is None:
                continue
            if y1 * y2 < 0:
                root = self._bisect(f, x1, x2, tolerance)
                if root is not None:
                    roots.append(root)

        if not roots:
            # 取残差最小点作为诊断，但不算成功。
            x, y = min(valid, key=lambda item: abs(item[1]))
            raise ConditionViolationError(
                f"反解 {unknown} 未找到满足 {card['output_symbol']}={format_number(target_value)} 的解；"
                f"范围内最小残差为 {format_number(y)}（{unknown}={format_number(x)}）。",
                {"formula_id": card["id"], "unknown": unknown, "min_residual": y, "at": x},
            )

        roots = _dedupe_roots(roots, rel=1e-6)
        multiple = len(roots) > 1
        # 选第一个根；如果是多根，仍返回第一个但标注 multiple_roots=True。
        root = roots[0]
        residual = f(root)
        if residual is None or abs(residual) > max(tolerance * 100, 1e-6 * scale):
            raise EvaluationError(
                f"反解 {unknown} 的残差过大：{residual}；已拒绝该结果。",
                {"formula_id": card["id"], "unknown": unknown, "root": root},
            )
        return root, float(residual), multiple

    @staticmethod
    def _grid(lo: float, hi: float, n: int = SOLVER_SCAN_POINTS) -> List[float]:
        """生成扫描网格。

        跨多个数量级（如时间 1e-9 ~ 30 s）时用对数网格，否则用线性网格，
        保证小值区域也有足够采样点。
        """
        if hi <= lo:
            return [lo]
        if lo > 0 and hi / lo > 1000:
            return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
        return [lo + (hi - lo) * i / (n - 1) for i in range(n)]

    @staticmethod
    def _bisect(f, x1: float, x2: float, tolerance: float) -> Optional[float]:
        """在已知变号区间内二分；中点条件失效时向仍有效的端点收缩。"""
        y1 = f(x1)
        if y1 is None:
            return None
        for _ in range(SOLVER_BISECTION_ITERS):
            mid = (x1 + x2) / 2
            ym = f(mid)
            if ym is None:
                x2 = mid
                continue
            if abs(ym) <= tolerance:
                return mid
            if y1 * ym <= 0:
                x2 = mid
            else:
                x1, y1 = mid, ym
        return (x1 + x2) / 2

    # ------------------------------------------------------------------
    # 缺参数诊断
    # ------------------------------------------------------------------
    def missing_for_target(self, target: str, known: Mapping[str, float]) -> List[Dict[str, Any]]:
        """列出计算 target 最直接公式所缺的 input/派生依赖参数。"""
        direct = [c for c in self.cards if c["output_symbol"] == target]
        if not direct:
            return []
        best: Optional[Tuple[int, List[Dict[str, Any]]]] = None
        for card in direct:
            missing: List[Dict[str, Any]] = []
            for var in card.get("variables", []):
                if var.get("role") != "input":
                    continue
                if var["symbol"] not in known:
                    missing.append(var_meta(var))
            # 派生依赖
            for symbol in self._derived_symbols(card):
                if symbol in known:
                    continue
                spec = (card.get("depends_on") or {}).get(symbol) or {}
                for current in (spec.get("input_map") or {}).values():
                    if current not in known:
                        dep_var = get_variable(card, current)
                        if not any(m["symbol"] == current for m in missing):
                            missing.append(var_meta(dep_var, f"用于推导 {symbol}"))
            # 选择“缺得最少”的直接公式，作为追问依据。
            if best is None or len(missing) < best[0]:
                best = (len(missing), missing)
        return best[1] if best else []

    def _generic_missing(self, target: str) -> List[Dict[str, Any]]:
        """找不到直接公式时的兜底：返回第一张输出该符号公式的全部 input。"""
        for card in self.cards:
            if card["output_symbol"] == target:
                return [var_meta(v) for v in card.get("variables", []) if v.get("role") == "input"]
        return []

    # ------------------------------------------------------------------
    # 展示
    # ------------------------------------------------------------------
    def describe_plan(self, result: SolveResult) -> List[str]:
        """把 SolveResult 的步骤转成人类可读的计算链说明。"""
        lines = []
        for i, step in enumerate(result.steps, 1):
            if step.kind == "forward":
                lines.append(
                    f"{i}. 用「{step.formula_name}」（第 {step.page} 页）计算 "
                    f"{step.output_symbol} = {format_number(step.output_value)} {step.output_unit}"
                )
            else:
                lines.append(
                    f"{i}. 用「{step.formula_name}」（第 {step.page} 页）反解 "
                    f"{step.output_symbol} = {format_number(step.output_value)} {step.output_unit}"
                    + (f"（残差 {format_number(step.residual)}）" if step.residual is not None else "")
                )
        return lines


def _dedupe_roots(roots: Iterable[float], rel: float = 1e-6) -> List[float]:
    """对根排序并按相对误差去重，避免同一根被相邻区间重复发现。"""
    out: List[float] = []
    for r in sorted(roots):
        if not out or abs(r - out[-1]) > rel * max(1.0, abs(r), abs(out[-1])):
            out.append(r)
    return out


def _ms(started: float) -> float:
    """返回从 started 到现在的毫秒数（保留 3 位小数）。"""
    return round((time.perf_counter() - started) * 1000, 3)
