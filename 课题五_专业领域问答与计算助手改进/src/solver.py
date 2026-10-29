# -*- coding: utf-8 -*-
"""跨公式求解器：前向链式推导 + 单变量数值反解。

与“只按一张公式卡算”不同，本模块可以在 32 张公式卡之间寻找一条从已知量
到目标量的最短路径，例如：
  EV100=12、ISO=400、N=8 -> 先由 EV_ISO 得 EV_ISO=14 -> 再由 EV100 反解 t
  f、N、c、s -> 先由超焦距得 H -> 再由景深总深得 DOF
反解只针对单调/局部单调区间做扫描 + 二分，并校验范围、条件和残差；多根时
会明确标注，不静默选一个。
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
    MissingParameterError, evaluate_card, get_variable,
)
from .config import (
    SOLVER_BISECTION_ITERS, SOLVER_MAX_DEPTH, SOLVER_MAX_STATES, SOLVER_SCAN_POINTS,
)
from .units import (
    SYMBOL_CANONICAL_UNITS, canonical_unit_for_symbol, convert_unit, format_number,
)


@dataclass
class SolveAction:
    formula_id: str
    kind: str                 # forward / inverse
    add: str                  # 新增到已知集合的符号
    unknown: str = ""         # inverse 的未知输入
    cost: float = 1.0
    reason: str = ""

    def key(self) -> Tuple[str, str, str]:
        return (self.formula_id, self.kind, self.unknown)


@dataclass
class SolveStep:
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
    def __init__(self, cards: Sequence[Dict[str, Any]]):
        self.cards = list(cards)
        self.by_id = {c["id"]: c for c in self.cards}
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
        return self.canonical.get(symbol) or canonical_unit_for_symbol(symbol, fallback)

    def _to_card(self, value: float, symbol: str, card_unit: str) -> float:
        return convert_unit(float(value), self.canonical_unit(symbol), card_unit)

    def _to_canonical(self, value: float, card_unit: str, symbol: str) -> float:
        return convert_unit(float(value), card_unit, self.canonical_unit(symbol))

    def _prepare_known(self, known: Mapping[str, Any],
                       units: Optional[Mapping[str, str]] = None) -> Dict[str, float]:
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
        if card["output_symbol"] in known:
            return False
        if not all(s in known for s in self._input_symbols(card)):
            return False
        return self._dependencies_ready(card, known)

    def _can_inverse(self, card: Dict[str, Any], known: set) -> Optional[str]:
        if card["output_symbol"] not in known:
            return None
        missing = [s for s in self._input_symbols(card) if s not in known]
        if len(missing) != 1:
            return None
        unknown = missing[0]
        # 派生变量若未知，必须能由已知量推导
        if not self._dependencies_ready(card, known):
            return None
        return unknown

    def _generate_actions(self, known: set, preferred_formula: Optional[str] = None,
                          frontier: str = "") -> List[SolveAction]:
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
                    cost=max(0.3, cost), reason="前向计算",
                ))
            unknown = self._can_inverse(card, known)
            if unknown:
                cost = base + 0.25 - (0.5 if uses_frontier else 0.0)
                actions.append(SolveAction(
                    formula_id=card["id"], kind="inverse", add=unknown, unknown=unknown,
                    cost=max(0.3, cost), reason=f"反解 {unknown}",
                ))
        # 优先有明确公式提示/更短计划的动作
        actions.sort(key=lambda a: (a.cost, a.formula_id, a.kind, a.unknown))
        return actions

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def solve(self, target: str, known: Mapping[str, Any],
              units: Optional[Mapping[str, str]] = None,
              preferred_formula: Optional[str] = None,
              max_depth: int = SOLVER_MAX_DEPTH) -> SolveResult:
        started = time.perf_counter()
        try:
            known_values = self._prepare_known(known, units)
        except Exception as exc:
            return SolveResult(False, target, error=f"单位换算失败：{exc}", error_code="unit_error")
        target_unit = self.canonical_unit(target)
        if target in known_values:
            return SolveResult(True, target, known_values[target], target_unit,
                               values=dict(known_values), elapsed_ms=_ms(started))

        start = frozenset(known_values.keys())
        counter = itertools.count()
        heap: List[Tuple[float, int, int, frozenset, Tuple[SolveAction, ...]]] = []
        heapq.heappush(heap, (0.0, 0, next(counter), start, ()))
        best: Dict[frozenset, float] = {start: 0.0}
        states = 0
        fallback_error = ""

        while heap and states < SOLVER_MAX_STATES:
            cost, depth, _, state, plan = heapq.heappop(heap)
            states += 1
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
        var = get_variable(card, unknown)
        if var.get("role") != "input":
            raise InvalidInputError(f"{card['id']} 只支持反解 input 变量，{unknown} 是 {var.get('role')}")
        lo, hi = float(var["min"]), float(var["max"])
        if lo <= 0 and hi > 0 and unknown in {"t", "t_base", "t1", "ISO", "ISO1", "ISO2", "N", "f", "c", "s", "d"}:
            lo = max(lo, 1e-9)
        grid = self._grid(lo, hi)

        def f(x: float) -> Optional[float]:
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
        # 端点/采样点接近零
        for x, y in valid:
            if abs(y) <= tolerance:
                roots.append(x)
        # 符号变化区间
        for (x1, y1), (x2, y2) in zip(valid, valid[1:]):
            if y1 is None or y2 is None:
                continue
            if y1 * y2 < 0:
                root = self._bisect(f, x1, x2, tolerance)
                if root is not None:
                    roots.append(root)
        if not roots:
            # 取残差最小点作为诊断，但不算成功
            x, y = min(valid, key=lambda item: abs(item[1]))
            raise ConditionViolationError(
                f"反解 {unknown} 未找到满足 {card['output_symbol']}={format_number(target_value)} 的解；"
                f"范围内最小残差为 {format_number(y)}（{unknown}={format_number(x)}）。",
                {"formula_id": card["id"], "unknown": unknown, "min_residual": y, "at": x},
            )
        roots = _dedupe_roots(roots, rel=1e-6)
        multiple = len(roots) > 1
        # 选第一个根；如果是多根，仍返回第一个但标注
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
        if hi <= lo:
            return [lo]
        if lo > 0 and hi / lo > 1000:
            return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]
        return [lo + (hi - lo) * i / (n - 1) for i in range(n)]

    @staticmethod
    def _bisect(f, x1: float, x2: float, tolerance: float) -> Optional[float]:
        y1 = f(x1)
        if y1 is None:
            return None
        for _ in range(SOLVER_BISECTION_ITERS):
            mid = (x1 + x2) / 2
            ym = f(mid)
            if ym is None:
                # 条件在中点失效，向有效端点收缩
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
                    missing.append(_var_meta(var))
            # 派生依赖
            for symbol in self._derived_symbols(card):
                if symbol in known:
                    continue
                spec = (card.get("depends_on") or {}).get(symbol) or {}
                for current in (spec.get("input_map") or {}).values():
                    if current not in known:
                        dep_var = get_variable(card, current)
                        if not any(m["symbol"] == current for m in missing):
                            missing.append(_var_meta(dep_var, f"用于推导 {symbol}"))
            if best is None or len(missing) < best[0]:
                best = (len(missing), missing)
        return best[1] if best else []

    def _generic_missing(self, target: str) -> List[Dict[str, Any]]:
        for card in self.cards:
            if card["output_symbol"] == target:
                return [_var_meta(v) for v in card.get("variables", []) if v.get("role") == "input"]
        return []

    # ------------------------------------------------------------------
    # 展示
    # ------------------------------------------------------------------
    def describe_plan(self, result: SolveResult) -> List[str]:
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


def _var_meta(var: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    return {
        "symbol": var["symbol"], "name": var.get("name", var["symbol"]),
        "unit": var.get("unit", ""), "min": var.get("min"), "max": var.get("max"),
        "role": var.get("role", ""), "reason": reason,
    }


def _dedupe_roots(roots: Iterable[float], rel: float = 1e-6) -> List[float]:
    out: List[float] = []
    for r in sorted(roots):
        if not out or abs(r - out[-1]) > rel * max(1.0, abs(r), abs(out[-1])):
            out.append(r)
    return out


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
