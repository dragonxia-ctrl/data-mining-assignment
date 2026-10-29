# -*- coding: utf-8 -*-
"""安全公式求值、单位换算与计算过程生成。

安全约束：只接受数字常量、变量名、算术运算符 + - * / **、括号，以及
log2/sqrt/abs/min/max/atan 六个函数。属性访问、下标、Lambda、推导式、
导入、比较、布尔表达式、关键字参数等一律拒绝。求值器不调用 Python eval。
"""
from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

MAX_EXPRESSION_LENGTH = 500
MAX_EXPONENT = 30.0

ALLOWED_FUNCTIONS = {
    "log2": (math.log2, 1, 1),
    "sqrt": (math.sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "min": (min, 1, None),
    "max": (max, 1, None),
    "atan": (math.atan, 1, 1),
}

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
                    raise UnsafeExpressionError("只允许调用 log2/sqrt/abs/min/max/atan")
                if node.keywords:
                    raise UnsafeExpressionError("函数调用不允许关键字参数")
                _, lo, hi = ALLOWED_FUNCTIONS[node.func.id]
                if len(node.args) < lo or (hi is not None and len(node.args) > hi):
                    raise UnsafeExpressionError(f"{node.func.id} 的参数个数不合法")
        self._cache[expression] = tree
        return tree

    def evaluate(self, expression: str, variables: Mapping[str, float]) -> float:
        tree = self.parse(expression)
        env = {str(k): _ensure_number(v, f"变量 {k}") for k, v in variables.items()}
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


LENGTH_TO_MM = {
    "nm": 1e-6, "纳米": 1e-6,
    "um": 0.001, "µm": 0.001, "μm": 0.001, "微米": 0.001,
    "mm": 1.0, "毫米": 1.0,
    "cm": 10.0, "厘米": 10.0,
    "dm": 100.0, "分米": 100.0,
    "m": 1000.0, "米": 1000.0,
    "km": 1e6, "千米": 1e6, "公里": 1e6,
    "in": 25.4, "inch": 25.4, "英寸": 25.4,
}
TIME_TO_S = {
    "ns": 1e-9, "纳秒": 1e-9,
    "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "微秒": 1e-6,
    "ms": 0.001, "毫秒": 0.001,
    "s": 1.0, "sec": 1.0, "秒": 1.0,
    "min": 60.0, "分钟": 60.0,
    "h": 3600.0, "hr": 3600.0, "小时": 3600.0,
}
FNUMBER_UNITS = {"f-number", "fnumber", "f-number", "f/", "光圈", "f值"}
EV_UNITS = {"ev", "档", "stop", "stops"}
ISO_UNITS = {"iso", "感光度"}
DIMENSIONLESS_UNITS = {"dimensionless", "无量纲", "x", "倍", "无"}
RAD_UNITS = {"rad", "弧度"}
DEG_UNITS = {"deg", "degree", "degrees", "°", "度"}

_UNIT_ALIASES = {
    "f-number": "f-number", "fnumber": "f-number", "f/": "f-number", "光圈": "f-number", "f值": "f-number",
    "ev": "EV", "档": "EV", "stop": "EV", "stops": "EV",
    "iso": "ISO", "感光度": "ISO",
    "dimensionless": "dimensionless", "无量纲": "dimensionless", "x": "dimensionless",
    "倍": "dimensionless", "无": "dimensionless",
    "rad": "rad", "弧度": "rad",
}


def normalize_unit(unit: Optional[str]) -> str:
    if unit is None:
        return ""
    u = str(unit).strip()
    low = u.lower()
    if low in _UNIT_ALIASES:
        return _UNIT_ALIASES[low]
    if low in LENGTH_TO_MM or u in LENGTH_TO_MM:
        return low if low in LENGTH_TO_MM else u
    if low in TIME_TO_S or u in TIME_TO_S:
        return low if low in TIME_TO_S else u
    if u in DEG_UNITS or low in DEG_UNITS:
        return "deg"
    return low


def unit_dimension(unit: Optional[str]) -> str:
    u = normalize_unit(unit)
    if not u:
        return "empty"
    if u in LENGTH_TO_MM:
        return "length"
    if u in TIME_TO_S:
        return "time"
    if u == "f-number":
        return "f-number"
    if u == "EV":
        return "EV"
    if u == "ISO":
        return "ISO"
    if u == "rad" or u == "deg":
        return "angle"
    if u == "dimensionless":
        return "dimensionless"
    return "unknown"


def convert_unit(value: float, from_unit: Optional[str], to_unit: str) -> float:
    """将数值从 from_unit 转到 to_unit；空单位按目标单位理解（由业务层提示）。"""
    value = _ensure_number(value)
    src = normalize_unit(from_unit)
    dst = normalize_unit(to_unit)
    if not dst:
        raise UnitConversionError("目标单位为空")
    if not src:
        return value
    if src == dst:
        return value
    if src in LENGTH_TO_MM and dst in LENGTH_TO_MM:
        return value * LENGTH_TO_MM[src] / LENGTH_TO_MM[dst]
    if src in TIME_TO_S and dst in TIME_TO_S:
        return value * TIME_TO_S[src] / TIME_TO_S[dst]
    if src == "deg" and dst == "rad":
        return math.radians(value)
    if src == "rad" and dst == "deg":
        return math.degrees(value)
    if unit_dimension(src) == unit_dimension(dst) and unit_dimension(src) in {"f-number", "EV", "ISO", "dimensionless"}:
        return value
    raise UnitConversionError(
        f"单位不兼容：无法把 {from_unit!r} 换算为 {to_unit!r}",
        {"from_unit": from_unit, "to_unit": to_unit, "value": value},
    )


def format_number(value: float, significant: int = 6) -> str:
    value = _ensure_number(value)
    if value == 0:
        return "0"
    if abs(value) >= 1e9 or abs(value) < 1e-5:
        return f"{value:.{significant - 1}e}"
    text = f"{value:.{significant}g}"
    if "e" in text:
        return text
    return text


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
    return [v for v in card.get("variables", []) if v.get("role") == "dependency"]


def _output_def(card: Dict[str, Any]) -> Dict[str, Any]:
    return get_variable(card, card["output_symbol"])


def _var_meta(var: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    return {
        "symbol": var["symbol"],
        "name": var.get("name", var["symbol"]),
        "unit": var.get("unit", ""),
        "min": var.get("min"),
        "max": var.get("max"),
        "reason": reason,
    }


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
    if fid in {"dof_near", "dof_far", "dof_total"}:
        s, H, f = values.get("s"), values.get("H"), values.get("f")
        if s is None or H is None or f is None:
            return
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
    if fid == "magnification":
        f, s = values.get("f"), values.get("s")
        if f is not None and s is not None and not (s > f):
            raise ConditionViolationError(
                f"适用条件不满足：对焦距离 s={format_number(s)} mm 必须大于焦距 f={format_number(f)} mm。",
                {"condition": "s_greater_f", "s": s, "f": f},
            )
    if fid == "nd_filter":
        factor = values.get("factor")
        if factor is not None and factor < 2:
            raise ConditionViolationError(
                "ND 倍率 factor 必须不小于 2；factor=1 相当于没有减光，不能作为 ND 档位输入。",
                {"condition": "factor_ge_2", "factor": factor},
            )
    if fid == "macro_aperture":
        m = values.get("m")
        if m is not None and m < 0:
            raise ConditionViolationError("放大倍率 m 不能为负。", {"condition": "m_nonnegative", "m": m})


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
    return text


def evaluate_card(card: Dict[str, Any], provided_values: Mapping[str, float],
                  formulas: Mapping[str, Dict[str, Any]],
                  allow_output_unit: Optional[str] = None) -> Dict[str, Any]:
    """计算单个公式卡。provided_values 必须已经换算到卡片声明的单位。"""
    if not isinstance(provided_values, Mapping):
        raise InvalidInputError("参数必须是 名称->数值 的映射")
    provided: Dict[str, float] = {}
    for key, value in provided_values.items():
        provided[str(key)] = _ensure_number(value, f"参数 {key}")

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
    for symbol in used_symbols:
        if symbol in values:
            validate_range(get_variable(card, symbol), values[symbol])
    for var in _dependency_defs(card):
        if var["symbol"] in provided:
            # 只有未显式提供 H 时 N/c 才被用于推导；此处只验证已提供的值。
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
        try:
            output_value = convert_unit(raw_result, output_unit, allow_output_unit)
        except CalcError:
            raise
        conversion_step = (
            f"输出单位换算：{format_number(raw_result)} {output_unit} = "
            f"{format_number(output_value)} {allow_output_unit}"
        )
        steps.append(conversion_step)

    substitution = f"{card.get('display', card['expression'])} → {_substitute(card['expression'], values)}"
    steps.append(f"代入：{_substitute(card['expression'], values)}")
    steps.append(f"计算：{format_number(output_value)} {allow_output_unit or output_unit}")
    steps.append("范围与适用条件校验通过")

    return {
        "ok": True,
        "formula_id": card["id"],
        "name": card["name"],
        "display": card.get("display", card["expression"]),
        "expression": card["expression"],
        "inputs": [
            {
                "symbol": v["symbol"], "name": v.get("name", v["symbol"]),
                "value": values[v["symbol"]], "unit": v.get("unit", ""),
            }
            for v in card.get("variables", [])
            if v["symbol"] in provided and v.get("role") in {"input", "derived", "dependency"}
        ],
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
        "warnings": [
            "计算采用手册声明的薄透镜/薄透镜近似，实际镜头可能有差异。",
            "资料为合成示例，页码为示例页码。",
        ],
    }
