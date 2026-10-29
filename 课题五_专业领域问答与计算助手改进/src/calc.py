# -*- coding: utf-8 -*-
"""安全公式求值、单位换算与计算过程生成。

安全约束：只接受数字常量、变量名、算术运算符 + - * / **、括号，以及
log2/log10/sqrt/abs/min/max/atan 七个函数。属性访问、下标、Lambda、推导式、
导入、比较、布尔表达式、关键字参数等一律拒绝。求值器不调用 Python eval。
"""
from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .units import (
    UnitError,
    as_float,
    canonical_unit_for_symbol,
    convert_unit as _convert_unit,
    format_number,
    format_quantity,
    normalize_unit,
    unit_dimension,
)

MAX_EXPRESSION_LENGTH = 500
MAX_EXPONENT = 30.0

ALLOWED_FUNCTIONS = {
    "log2": (math.log2, 1, 1),
    "log10": (math.log10, 1, 1),
    "sqrt": (math.sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "min": (min, 1, None),
    "max": (max, 1, None),
    "atan": (math.atan, 1, 1),
}
ALLOWED_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}

ALLOWED_NODE_TYPES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
    ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
)


class CalcError(ValueError):
    """所有可预期的计算错误的基类。"""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": False, "code": self.code, "error": self.message, "details": self.details}


class UnsafeExpressionError(CalcError):
    def __init__(self, message: str):
        super().__init__("unsafe_expression", message)


class UnitConversionError(CalcError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__("unit_error", message, details)


class MissingParameterError(CalcError):
    def __init__(self, missing: Sequence[Dict[str, Any]], message: str = ""):
        if not message:
            labels = "、".join(f"{m['symbol']}（{m.get('name', '')}，{m.get('unit', '')}）" for m in missing)
            message = f"缺少必要参数：{labels}"
        super().__init__("missing_parameter", message, {"missing": list(missing)})


class InvalidInputError(CalcError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__("invalid_input", message, details)


class ConditionViolationError(CalcError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__("condition_violation", message, details)


class EvaluationError(CalcError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__("evaluation_error", message, details)


def _ensure_number(value: Any, context: str = "值") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluationError(f"{context}不是数字：{value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise EvaluationError(f"{context}不是有限数")
    return result


class SafeEvaluator:
    """AST 白名单数值求值器；每种被禁止的语法都会给出明确错误。"""

    def __init__(self, max_expression_length: int = MAX_EXPRESSION_LENGTH):
        self.max_expression_length = max_expression_length
        self._cache: Dict[str, ast.Expression] = {}

    def parse(self, expression: str) -> ast.Expression:
        if not isinstance(expression, str) or not expression.strip():
            raise UnsafeExpressionError("表达式为空")
        if len(expression) > self.max_expression_length:
            raise UnsafeExpressionError("表达式过长，已拒绝")
        if expression in self._cache:
            return self._cache[expression]
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise UnsafeExpressionError(f"表达式语法错误：{exc.msg}") from exc
        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED_NODE_TYPES):
                raise UnsafeExpressionError(f"不允许的语法节点：{type(node).__name__}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
                    raise UnsafeExpressionError(
                        "只允许调用 log2/log10/sqrt/abs/min/max/atan"
                    )
                if node.keywords:
                    raise UnsafeExpressionError("函数调用不允许关键字参数")
                _, lo, hi = ALLOWED_FUNCTIONS[node.func.id]
                if len(node.args) < lo or (hi is not None and len(node.args) > hi):
                    raise UnsafeExpressionError(f"{node.func.id} 的参数个数不合法")
            if isinstance(node, ast.Name) and node.id not in ALLOWED_CONSTANTS:
                # 变量名会在 evaluate 时检查；这里只拒绝明显不是标识符的写法。
                if not node.id.isidentifier():
                    raise UnsafeExpressionError(f"非法变量名：{node.id}")
        self._cache[expression] = tree
        return tree

    def evaluate(self, expression: str, variables: Mapping[str, float]) -> float:
        tree = self.parse(expression)
        env = {str(k): _ensure_number(v, f"变量 {k}") for k, v in variables.items()}
        env.update(ALLOWED_CONSTANTS)
        result = self._eval(tree.body, env)
        return _ensure_number(result, "表达式结果")

    def _eval(self, node: ast.AST, env: Mapping[str, float]) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise UnsafeExpressionError("只允许数字常量")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise EvaluationError(f"表达式引用了未提供或无权限的变量：{node.id}")
            return float(env[node.id])
        if isinstance(node, ast.UnaryOp):
            val = self._eval(node.operand, env)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            raise UnsafeExpressionError("不支持的一元运算符")
        if isinstance(node, ast.BinOp):
            left = self._eval(node.left, env)
            right = self._eval(node.right, env)
            try:
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    if right == 0:
                        raise EvaluationError("除数为 0", {"operation": "division", "right": 0})
                    return left / right
                if isinstance(node.op, ast.Pow):
                    if abs(right) > MAX_EXPONENT:
                        raise UnsafeExpressionError(f"指数绝对值超过 {MAX_EXPONENT:g}，已拒绝")
                    return left ** right
            except CalcError:
                raise
            except OverflowError as exc:
                raise EvaluationError("数值溢出") from exc
            except ZeroDivisionError as exc:
                raise EvaluationError("除数为 0") from exc
            raise UnsafeExpressionError("不支持的二元运算符")
        if isinstance(node, ast.Call):
            name = node.func.id  # type: ignore[union-attr]
            func, _, _ = ALLOWED_FUNCTIONS[name]
            args = [self._eval(arg, env) for arg in node.args]
            try:
                return float(func(*args))  # type: ignore[operator]
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise EvaluationError(f"函数 {name} 的定义域或数值错误：{exc}") from exc
        raise UnsafeExpressionError(f"不允许的语法节点：{type(node).__name__}")


_EVALUATOR = SafeEvaluator()


def evaluate_expression(expression: str, variables: Optional[Mapping[str, float]] = None) -> float:
    return _EVALUATOR.evaluate(expression, variables or {})


def expression_symbols(expression: str) -> List[str]:
    """返回表达式中出现的变量/常量名（不含函数名）。"""
    tree = _EVALUATOR.parse(expression)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in ALLOWED_FUNCTIONS:
            if node.id not in names:
                names.append(node.id)
    return names


def convert_unit(value: float, from_unit: Optional[str], to_unit: Optional[str]) -> float:
    try:
        return _convert_unit(value, from_unit, to_unit)
    except UnitError as exc:
        raise UnitConversionError(str(exc), {"from_unit": from_unit, "to_unit": to_unit, "value": value}) from exc


def get_variable(card: Dict[str, Any], symbol: str) -> Dict[str, Any]:
    for var in card.get("variables", []):
        if var["symbol"] == symbol:
            return var
    raise InvalidInputError(f"公式 {card.get('id')} 没有变量 {symbol}")


def _input_defs(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [v for v in card.get("variables", []) if v.get("role") == "input"]


def _derived_defs(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [v for v in card.get("variables", []) if v.get("role") == "derived"]


def _dependency_defs(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [v for v in card.get("variables", []) if v.get("role") in {"dependency", "constant"}]


def _output_def(card: Dict[str, Any]) -> Dict[str, Any]:
    return get_variable(card, card["output_symbol"])


def _var_meta(var: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    return {
        "symbol": var["symbol"],
        "name": var.get("name", var["symbol"]),
        "unit": var.get("unit", ""),
        "min": var.get("min"),
        "max": var.get("max"),
        "role": var.get("role", ""),
        "reason": reason,
    }


def _default_value(var: Dict[str, Any]) -> Optional[float]:
    if "default" in var and var["default"] is not None:
        return float(var["default"])
    return None


def validate_range(var: Dict[str, Any], value: float) -> None:
    value = _ensure_number(value, var["symbol"])
    lo, hi = var.get("min"), var.get("max")
    if lo is not None and value < float(lo):
        raise InvalidInputError(
            f"{var['symbol']}（{var.get('name', '')}）={format_number(value)} 小于允许下限 {lo} {var.get('unit', '')}",
            {"symbol": var["symbol"], "value": value, "min": lo, "max": hi, "unit": var.get("unit")},
        )
    if hi is not None and value > float(hi):
        raise InvalidInputError(
            f"{var['symbol']}（{var.get('name', '')}）={format_number(value)} 大于允许上限 {hi} {var.get('unit', '')}",
            {"symbol": var["symbol"], "value": value, "min": lo, "max": hi, "unit": var.get("unit")},
        )


def _check_conditions(card: Dict[str, Any], values: Dict[str, float]) -> None:
    fid = card["id"]

    def positive(symbol: str) -> None:
        if symbol in values and values[symbol] <= 0:
            raise ConditionViolationError(
                f"适用条件不满足：{symbol}={format_number(values[symbol])} 必须大于 0。",
                {"condition": f"{symbol}_positive", "symbol": symbol, "value": values[symbol]},
            )

    if fid in {"dof_near", "dof_far", "dof_total"}:
        s, H, f = values.get("s"), values.get("H"), values.get("f")
        if s is not None and H is not None and f is not None:
            if not (s < H):
                raise ConditionViolationError(
                    f"适用条件不满足：对焦距离 s={format_number(s)} mm 必须小于超焦距 H={format_number(H)} mm；"
                    "此时远界为无穷远或公式失效，不能给出有限景深。",
                    {"condition": "s_less_H", "s": s, "H": H},
                )
            if not (s > f):
                raise ConditionViolationError(
                    f"适用条件不满足：对焦距离 s={format_number(s)} mm 必须大于焦距 f={format_number(f)} mm。",
                    {"condition": "s_greater_f", "s": s, "f": f},
                )
    if fid in {"hyperfocal", "dof_near", "dof_far", "dof_total", "macro_dof", "airy_disk", "diffraction_limit"}:
        positive("N")
        positive("c")
    if fid == "hyperfocal":
        positive("f")
    if fid == "magnification":
        f, s = values.get("f"), values.get("s")
        if f is not None and s is not None and not (s > f):
            raise ConditionViolationError(
                f"适用条件不满足：对焦距离 s={format_number(s)} mm 必须大于焦距 f={format_number(f)} mm。",
                {"condition": "s_greater_f", "s": s, "f": f},
            )
    if fid in {"nd_filter", "nd_time", "nd_stacked_factor"}:
        for symbol in ("factor", "factor1", "factor2"):
            if symbol in values and values[symbol] < 1:
                raise ConditionViolationError(
                    f"ND 倍率 {symbol}={format_number(values[symbol])} 必须不小于 1（1 表示无减光）。",
                    {"condition": "factor_ge_1", "symbol": symbol, "value": values[symbol]},
                )
    if fid == "nd_density" and "OD" in values and values["OD"] < 0:
        raise ConditionViolationError("光学密度 OD 不能为负。", {"condition": "od_nonnegative", "OD": values["OD"]})
    if fid == "macro_aperture":
        m = values.get("m")
        if m is not None and m < 0:
            raise ConditionViolationError("放大倍率 m 不能为负。", {"condition": "m_nonnegative", "m": m})
    if fid == "macro_dof":
        m = values.get("m")
        if m is not None and m <= 0:
            raise ConditionViolationError(
                "微距景深公式要求放大倍率 m>0；m→0 时公式退化为普通景深，应改用景深总深公式。",
                {"condition": "m_positive", "m": m},
            )
    if fid in {"flash_guide"}:
        positive("d")
        positive("GN")
    if fid in {"gn_iso", "flash_power"}:
        for symbol in ("GN1", "ISO1", "ISO2", "P1", "P2"):
            if symbol in values:
                positive(symbol)
    if fid == "inverse_square":
        positive("d1")
        positive("d2")
    if fid == "fov":
        positive("W")
        positive("f")
    if fid == "crop_focal":
        positive("crop")
    if fid == "crop_aperture":
        positive("crop")
    if fid == "camera_shake":
        positive("f")
        positive("crop")
    if fid == "astro_500":
        positive("f")
        positive("crop")
    if fid == "sunny16":
        positive("ISO")
    if fid == "ev_luminance":
        positive("K")
    if fid == "equiv_exposure":
        for symbol in ("t1", "N1", "ISO1", "N2", "ISO2"):
            positive(symbol)


def _resolve_dependencies(card: Dict[str, Any], provided: Dict[str, float],
                          formulas: Mapping[str, Dict[str, Any]]) -> Tuple[Dict[str, float], List[Dict[str, Any]], List[str]]:
    """递归解析 derived 变量，例如景深公式中的 H 由超焦距公式推导。"""
    values = dict(provided)
    derived: List[Dict[str, Any]] = []
    steps: List[str] = []
    for var in _derived_defs(card):
        symbol = var["symbol"]
        if symbol in values:
            continue
        dep_spec = (card.get("depends_on") or {}).get(symbol)
        if not dep_spec:
            raise MissingParameterError([_var_meta(var, "派生变量缺少依赖公式")])
        dep_id = dep_spec.get("formula_id")
        dep_card = formulas.get(dep_id)
        if not dep_card:
            raise EvaluationError(f"依赖公式不存在：{dep_id}")
        input_map = dep_spec.get("input_map") or {}
        dep_inputs: Dict[str, float] = {}
        missing: List[Dict[str, Any]] = []
        for dep_symbol, current_symbol in input_map.items():
            if current_symbol in values:
                dep_inputs[dep_symbol] = values[current_symbol]
            else:
                target_var = get_variable(card, current_symbol)
                missing.append(_var_meta(target_var, f"用于由 {dep_card['name']} 推导 {symbol}"))
        if missing:
            raise MissingParameterError(missing)
        dep_result = evaluate_card(dep_card, dep_inputs, formulas, allow_output_unit=None)
        dep_value = dep_result["output"]["value"]
        values[symbol] = dep_value
        derived.append({
            "symbol": symbol,
            "name": var.get("name", symbol),
            "unit": var.get("unit", ""),
            "value": dep_value,
            "via": dep_id,
            "via_name": dep_card["name"],
            "expression": dep_card["display"],
            "source_page": dep_card["source"]["page"],
            "substitution": dep_result.get("substitution", ""),
            "steps": dep_result.get("steps", []),
        })
        steps.append(
            f"先由「{dep_card['name']}」推导 {symbol}：{dep_result['substitution']} = "
            f"{format_number(dep_value)} {var.get('unit', '')}"
        )
    return values, derived, steps


def _substitute(expression: str, values: Mapping[str, float]) -> str:
    text = expression
    for symbol in sorted(values, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z_]){re.escape(symbol)}(?![A-Za-z_])",
                      f"({format_number(values[symbol], 8)})", text)
    for name, value in ALLOWED_CONSTANTS.items():
        text = re.sub(rf"(?<![A-Za-z_]){name}(?![A-Za-z_])", format_number(value, 8), text)
    return text


def _fill_constants(card: Dict[str, Any], provided: Dict[str, float]) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    values = dict(provided)
    constants: List[Dict[str, Any]] = []
    for var in card.get("variables", []):
        if var.get("role") != "constant" or var["symbol"] in values:
            continue
        default = _default_value(var)
        if default is not None:
            values[var["symbol"]] = default
            constants.append({
                "symbol": var["symbol"], "name": var.get("name", var["symbol"]),
                "value": default, "unit": var.get("unit", ""),
                "description": var.get("description", ""),
            })
    return values, constants


def evaluate_card(card: Dict[str, Any], provided_values: Mapping[str, float],
                  formulas: Mapping[str, Dict[str, Any]],
                  allow_output_unit: Optional[str] = None) -> Dict[str, Any]:
    """计算单个公式卡。provided_values 必须已经换算到卡片声明的单位。"""
    if not isinstance(provided_values, Mapping):
        raise InvalidInputError("参数必须是 名称->数值 的映射")
    provided: Dict[str, float] = {}
    for key, value in provided_values.items():
        provided[str(key)] = _ensure_number(value, f"参数 {key}")

    # 0) 填充公式卡声明的物理常数（如 K=12.5、2.44、500）
    provided, constants = _fill_constants(card, provided)

    # 1) 直接输入是否齐全
    missing: List[Dict[str, Any]] = []
    for var in _input_defs(card):
        if var["symbol"] not in provided:
            missing.append(_var_meta(var))
    if missing:
        raise MissingParameterError(missing)

    # 2) 解析派生变量；如果 H 已显式提供，则 N/c 不再是必需
    values, derived, steps = _resolve_dependencies(card, provided, formulas)

    # 3) 范围校验（对实际参与计算的变量）
    used_symbols = {v["symbol"] for v in _input_defs(card)} | {v["symbol"] for v in _derived_defs(card)}
    used_symbols |= {v["symbol"] for v in card.get("variables", []) if v.get("role") == "constant"}
    for symbol in used_symbols:
        if symbol in values:
            validate_range(get_variable(card, symbol), values[symbol])
    for var in _dependency_defs(card):
        if var["symbol"] in provided and var.get("role") == "dependency":
            validate_range(var, provided[var["symbol"]])

    _check_conditions(card, values)

    # 4) 求值
    try:
        raw_result = evaluate_expression(card["expression"], values)
    except CalcError:
        raise
    except Exception as exc:
        raise EvaluationError(f"公式求值失败：{type(exc).__name__}: {exc}") from exc

    out_var = _output_def(card)
    output_unit = out_var.get("unit", "")
    validate_range(out_var, raw_result)
    output_value = raw_result
    conversion_step = None
    if allow_output_unit and normalize_unit(allow_output_unit) != normalize_unit(output_unit):
        output_value = convert_unit(raw_result, output_unit, allow_output_unit)
        conversion_step = (
            f"输出单位换算：{format_number(raw_result)} {output_unit} = "
            f"{format_number(output_value)} {allow_output_unit}"
        )
        steps.append(conversion_step)

    substitution = f"{card.get('display', card['expression'])} → {_substitute(card['expression'], values)}"
    steps.append(f"代入：{_substitute(card['expression'], values)}")
    steps.append(f"计算：{format_number(output_value)} {allow_output_unit or output_unit}")
    steps.append("范围与适用条件校验通过")

    inputs = []
    for v in card.get("variables", []):
        if v["symbol"] in provided and v.get("role") in {"input", "derived", "dependency", "constant"}:
            inputs.append({
                "symbol": v["symbol"], "name": v.get("name", v["symbol"]),
                "value": values[v["symbol"]], "unit": v.get("unit", ""),
                "role": v.get("role", ""),
            })

    return {
        "ok": True,
        "formula_id": card["id"],
        "name": card["name"],
        "display": card.get("display", card["expression"]),
        "expression": card["expression"],
        "inputs": inputs,
        "constants": constants,
        "derived": derived,
        "values": values,
        "substitution": substitution,
        "steps": steps,
        "output": {
            "symbol": out_var["symbol"], "name": out_var.get("name", out_var["symbol"]),
            "value": output_value, "unit": allow_output_unit or output_unit,
            "raw_value": raw_result, "raw_unit": output_unit,
        },
        "conditions": [c["text"] for c in card.get("conditions", [])],
        "condition_ids": [c["id"] for c in card.get("conditions", [])],
        "source": dict(card.get("source", {})),
        "warnings": list(card.get("warnings", [])),
    }
