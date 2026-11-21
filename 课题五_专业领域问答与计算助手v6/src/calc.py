# -*- coding: utf-8 -*-
"""安全公式求值、单位换算与计算过程生成。

安全约束（本文件是系统的“计算内核”）
------------------------------------
只接受：数字常量、变量名、算术运算符 `+ - * / **`、括号，以及
`log2 / log10 / sqrt / abs / min / max / atan` 七个函数。属性访问、下标、
Lambda、推导式、导入、比较、布尔表达式、关键字参数等一律拒绝。

实现上使用 Python 的 `ast` 模块先解析成语法树，再按白名单逐节点求值，
**不调用 Python 内置 `eval`**，因此公式卡即使被篡改也无法执行任意代码。
"""
from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .units import (
    UnitError,
    convert_unit as _convert_unit,
    format_number,
    normalize_unit,
)
from tools.common_utils import var_meta

# ----------------------------------------------------------------------
# 求值器限制
# ----------------------------------------------------------------------
MAX_EXPRESSION_LENGTH = 500  # 表达式最长字符数
MAX_EXPONENT = 30.0          # 指数绝对值上限，防止 2**100000 之类的资源攻击

# 允许调用的函数：函数名 -> (实现, 最少参数个数, 最多参数个数/None 表示不限)
ALLOWED_FUNCTIONS = {
    "log2": (math.log2, 1, 1),
    "log10": (math.log10, 1, 1),
    "sqrt": (math.sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "min": (min, 1, None),
    "max": (max, 1, None),
    "atan": (math.atan, 1, 1),
}

# 允许的数学常量。
ALLOWED_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}

# AST 节点白名单：不在这个元组里的节点类型一律拒绝。
ALLOWED_NODE_TYPES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant,
    ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd,
)


# ----------------------------------------------------------------------
# 计算错误体系
# ----------------------------------------------------------------------
class CalcError(ValueError):
    """所有可预期的计算错误的基类。

    `code` 用于程序判断（如 missing_parameter -> 追问），
    `message` 用于给人看的中文说明，`details` 存放结构化细节。
    """

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": False, "code": self.code, "error": self.message, "details": self.details}


class UnsafeExpressionError(CalcError):
    """表达式包含非白名单语法。"""

    def __init__(self, message: str):
        super().__init__("unsafe_expression", message)


class UnitConversionError(CalcError):
    """单位不可换算或跨量纲。"""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__("unit_error", message, details)


class MissingParameterError(CalcError):
    """缺少必要参数；服务层会据此生成“请补充参数”的追问。"""

    def __init__(self, missing: Sequence[Dict[str, Any]], message: str = ""):
        if not message:
            labels = "、".join(f"{m['symbol']}（{m.get('name', '')}，{m.get('unit', '')}）" for m in missing)
            message = f"缺少必要参数：{labels}"
        super().__init__("missing_parameter", message, {"missing": list(missing)})


class InvalidInputError(CalcError):
    """数值非法或超出公式卡允许范围。"""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__("invalid_input", message, details)


class ConditionViolationError(CalcError):
    """公式适用条件不满足（例如 s 必须小于 H）。"""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__("condition_violation", message, details)


class EvaluationError(CalcError):
    """除零、定义域错误、非有限数等求值阶段错误。"""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__("evaluation_error", message, details)


def _ensure_number(value: Any, context: str = "值") -> float:
    """确认值是有限实数；拒绝 bool、字符串、NaN、Infinity。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvaluationError(f"{context}不是数字：{value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise EvaluationError(f"{context}不是有限数")
    return result


class SafeEvaluator:
    """AST 白名单数值求值器。

    解析结果会缓存：同一公式在 60 题评测中会被反复求值，避免重复 ast.parse。
    """

    def __init__(self, max_expression_length: int = MAX_EXPRESSION_LENGTH):
        self.max_expression_length = max_expression_length
        self._cache: Dict[str, ast.Expression] = {}

    def parse(self, expression: str) -> ast.Expression:
        """把表达式解析为 AST，并做完整的白名单检查。"""
        # 1) 基础输入检查
        if not isinstance(expression, str) or not expression.strip():
            raise UnsafeExpressionError("表达式为空")
        if len(expression) > self.max_expression_length:
            raise UnsafeExpressionError("表达式过长，已拒绝")
        if expression in self._cache:
            return self._cache[expression]

        # 2) 语法解析：mode="eval" 只接受单个表达式
        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise UnsafeExpressionError(f"表达式语法错误：{exc.msg}") from exc

        # 3) 逐节点检查
        for node in ast.walk(tree):
            if not isinstance(node, ALLOWED_NODE_TYPES):
                raise UnsafeExpressionError(f"不允许的语法节点：{type(node).__name__}")
            if isinstance(node, ast.Call):
                # 只允许直接按名字调用白名单函数，例如 log2(x)；
                # 不允许 obj.method()、不允许关键字参数。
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
                # 变量名会在 evaluate 时检查是否存在；这里只做标识符合法性检查。
                if not node.id.isidentifier():
                    raise UnsafeExpressionError(f"非法变量名：{node.id}")

        self._cache[expression] = tree
        return tree

    def evaluate(self, expression: str, variables: Mapping[str, float]) -> float:
        """在给定变量环境下求值；变量值必须是有限数字。"""
        tree = self.parse(expression)
        # 复制一份环境，避免修改调用方字典；所有值先做数字校验。
        env = {str(k): _ensure_number(v, f"变量 {k}") for k, v in variables.items()}
        env.update(ALLOWED_CONSTANTS)
        result = self._eval(tree.body, env)
        return _ensure_number(result, "表达式结果")

    def _eval(self, node: ast.AST, env: Mapping[str, float]) -> float:
        """递归求值；每个分支只处理白名单节点。"""
        # 数字常量
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise UnsafeExpressionError("只允许数字常量")
            return float(node.value)

        # 变量名
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise EvaluationError(f"表达式引用了未提供或无权限的变量：{node.id}")
            return float(env[node.id])

        # 一元正负号
        if isinstance(node, ast.UnaryOp):
            val = self._eval(node.operand, env)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            raise UnsafeExpressionError("不支持的一元运算符")

        # 二元运算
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
                    # 限制指数规模，防止 2**100000 这类耗时/内存攻击。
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

        # 白名单函数调用
        if isinstance(node, ast.Call):
            name = node.func.id  # type: ignore[union-attr]
            func, _, _ = ALLOWED_FUNCTIONS[name]
            args = [self._eval(arg, env) for arg in node.args]
            try:
                return float(func(*args))  # type: ignore[operator]
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise EvaluationError(f"函数 {name} 的定义域或数值错误：{exc}") from exc

        raise UnsafeExpressionError(f"不允许的语法节点：{type(node).__name__}")


# 全局单例：公式卡表达式会被评测反复求值，复用 AST 缓存。
_EVALUATOR = SafeEvaluator()


def evaluate_expression(expression: str, variables: Optional[Mapping[str, float]] = None) -> float:
    """对外的安全求值入口。"""
    return _EVALUATOR.evaluate(expression, variables or {})


def expression_symbols(expression: str) -> List[str]:
    """返回表达式中出现的变量/常量名（不含函数名），用于校验公式卡是否漏声明符号。"""
    tree = _EVALUATOR.parse(expression)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in ALLOWED_FUNCTIONS:
            if node.id not in names:
                names.append(node.id)
    return names


def convert_unit(value: float, from_unit: Optional[str], to_unit: Optional[str]) -> float:
    """单位换算的薄封装：把底层 `UnitError` 转成带上下文的 `UnitConversionError`。"""
    try:
        return _convert_unit(value, from_unit, to_unit)
    except UnitError as exc:
        raise UnitConversionError(str(exc), {"from_unit": from_unit, "to_unit": to_unit, "value": value}) from exc


def get_variable(card: Dict[str, Any], symbol: str) -> Dict[str, Any]:
    """在公式卡中按符号查找变量定义；找不到抛 `InvalidInputError`。"""
    for var in card.get("variables", []):
        if var["symbol"] == symbol:
            return var
    raise InvalidInputError(f"公式 {card.get('id')} 没有变量 {symbol}")


# 以下小函数按 role 过滤变量，让主流程更易读。
def _input_defs(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [v for v in card.get("variables", []) if v.get("role") == "input"]


def _derived_defs(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [v for v in card.get("variables", []) if v.get("role") == "derived"]


def _dependency_defs(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [v for v in card.get("variables", []) if v.get("role") in {"dependency", "constant"}]


def _output_def(card: Dict[str, Any]) -> Dict[str, Any]:
    return get_variable(card, card["output_symbol"])


def _default_value(var: Dict[str, Any]) -> Optional[float]:
    """读取变量声明的默认值；没有则返回 None（缺参数时不猜）。"""
    if "default" in var and var["default"] is not None:
        return float(var["default"])
    return None


def validate_range(var: Dict[str, Any], value: float) -> None:
    """检查数值是否落在公式卡声明的 [min, max] 内。"""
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
    """逐张公式卡检查“适用条件”。

    范围校验（validate_range）只能保证单变量不越界；这里处理变量之间的关系，
    例如景深公式要求 `f < s < H`、ND 倍率必须 ≥ 1、微距公式要求 m > 0。
    """
    fid = card["id"]

    def positive(symbol: str) -> None:
        """辅助函数：要求某变量 > 0。"""
        if symbol in values and values[symbol] <= 0:
            raise ConditionViolationError(
                f"适用条件不满足：{symbol}={format_number(values[symbol])} 必须大于 0。",
                {"condition": f"{symbol}_positive", "symbol": symbol, "value": values[symbol]},
            )

    # 景深三兄弟：对焦距离必须介于焦距和超焦距之间。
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

    # 光圈/弥散圆必须为正（超焦距、景深、微距、衍射）。
    if fid in {"hyperfocal", "dof_near", "dof_far", "dof_total", "macro_dof", "airy_disk", "diffraction_limit"}:
        positive("N")
        positive("c")
    if fid == "hyperfocal":
        positive("f")

    # 放大倍率公式要求 s > f。
    if fid == "magnification":
        f, s = values.get("f"), values.get("s")
        if f is not None and s is not None and not (s > f):
            raise ConditionViolationError(
                f"适用条件不满足：对焦距离 s={format_number(s)} mm 必须大于焦距 f={format_number(f)} mm。",
                {"condition": "s_greater_f", "s": s, "f": f},
            )

    # ND 倍率不能小于 1（1 表示无减光）。
    if fid in {"nd_filter", "nd_time", "nd_stacked_factor"}:
        for symbol in ("factor", "factor1", "factor2"):
            if symbol in values and values[symbol] < 1:
                raise ConditionViolationError(
                    f"ND 倍率 {symbol}={format_number(values[symbol])} 必须不小于 1（1 表示无减光）。",
                    {"condition": "factor_ge_1", "symbol": symbol, "value": values[symbol]},
                )

    # 光学密度不能为负。
    if fid == "nd_density" and "OD" in values and values["OD"] < 0:
        raise ConditionViolationError("光学密度 OD 不能为负。", {"condition": "od_nonnegative", "OD": values["OD"]})

    # 微距：放大倍率非负；微距景深公式要求 m > 0。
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

    # 闪光/平方反比/视场/裁切/星空等：相关分母或倍率必须为正。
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
    """递归解析 derived 变量。

    典型例子：景深总深公式 `DOF = Df - Dn` 需要超焦距 H。H 在卡片里是
    derived 变量，通过 `depends_on` 指定“用 hyperfocal 公式、把本卡的 f/N/c
    映射过去”先算出来，再参与景深计算。返回 (补全后的变量, 派生记录, 步骤文本)。
    """
    values = dict(provided)
    derived: List[Dict[str, Any]] = []
    steps: List[str] = []

    for var in _derived_defs(card):
        symbol = var["symbol"]
        if symbol in values:
            continue  # 用户直接给了该派生量（如 H），无需再推导

        dep_spec = (card.get("depends_on") or {}).get(symbol)
        if not dep_spec:
            raise MissingParameterError([var_meta(var, "派生变量缺少依赖公式")])
        dep_id = dep_spec.get("formula_id")
        dep_card = formulas.get(dep_id)
        if not dep_card:
            raise EvaluationError(f"依赖公式不存在：{dep_id}")

        # 把当前卡的输入映射到依赖公式的输入（input_map: 依赖符号 -> 当前符号）
        input_map = dep_spec.get("input_map") or {}
        dep_inputs: Dict[str, float] = {}
        missing: List[Dict[str, Any]] = []
        for dep_symbol, current_symbol in input_map.items():
            if current_symbol in values:
                dep_inputs[dep_symbol] = values[current_symbol]
            else:
                target_var = get_variable(card, current_symbol)
                missing.append(var_meta(target_var, f"用于由 {dep_card['name']} 推导 {symbol}"))
        if missing:
            raise MissingParameterError(missing)

        # 递归调用 evaluate_card：依赖公式自己也可能有派生变量。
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
    """把表达式中的变量名替换成带括号的数值，生成“代入过程”文本。

    替换时用 `(?<![A-Za-z_])` / `(?![A-Za-z_])` 保证整词匹配，
    避免把 `t` 误替换进 `tan`，或把 `N` 误替换进 `N_eff`。
    """
    text = expression
    # 长符号优先替换，避免 `EV100` 先被 `EV` 截断。
    for symbol in sorted(values, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z_]){re.escape(symbol)}(?![A-Za-z_])",
                      f"({format_number(values[symbol], 8)})", text)
    for name, value in ALLOWED_CONSTANTS.items():
        text = re.sub(rf"(?<![A-Za-z_]){name}(?![A-Za-z_])", format_number(value, 8), text)
    return text


def _fill_constants(card: Dict[str, Any], provided: Dict[str, float]) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """自动填充公式卡声明的物理常数（如 K=12.5、2.44、500）。

    只填充 role=constant 且带 default 的变量；这些是公式自带的定义，
    不属于“用户没给就猜”的缺参数。
    """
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
    """计算单张公式卡。

    参数
    ----
    card:
        公式卡字典（来自 formulas.json）。
    provided_values:
        已换算到卡片声明单位的输入值（服务层/求解器负责换算）。
    formulas:
        全部公式卡，供派生变量递归引用。
    allow_output_unit:
        可选的输出单位；与卡片单位不同则做一次换算并记录步骤。

    返回包含 output / inputs / derived / steps / conditions / source 的字典。
    """
    if not isinstance(provided_values, Mapping):
        raise InvalidInputError("参数必须是 名称->数值 的映射")

    # 规范化输入：键转字符串，值必须是有限数字。
    provided: Dict[str, float] = {}
    for key, value in provided_values.items():
        provided[str(key)] = _ensure_number(value, f"参数 {key}")

    # 0) 填充公式卡自带的物理常数。
    provided, constants = _fill_constants(card, provided)

    # 1) 检查 input 角色是否齐全；缺了就抛 MissingParameterError 让服务层追问。
    missing: List[Dict[str, Any]] = []
    for var in _input_defs(card):
        if var["symbol"] not in provided:
            missing.append(var_meta(var))
    if missing:
        raise MissingParameterError(missing)

    # 2) 解析 derived 变量（例如由 f/N/c 推导 H）。
    values, derived, steps = _resolve_dependencies(card, provided, formulas)

    # 3) 范围校验：只校验实际参与计算的变量。
    used_symbols = {v["symbol"] for v in _input_defs(card)} | {v["symbol"] for v in _derived_defs(card)}
    used_symbols |= {v["symbol"] for v in card.get("variables", []) if v.get("role") == "constant"}
    for symbol in used_symbols:
        if symbol in values:
            validate_range(get_variable(card, symbol), values[symbol])
    for var in _dependency_defs(card):
        if var["symbol"] in provided and var.get("role") == "dependency":
            validate_range(var, provided[var["symbol"]])

    # 3.5) 适用条件校验（变量之间的关系）。
    _check_conditions(card, values)

    # 4) 安全求值。
    try:
        raw_result = evaluate_expression(card["expression"], values)
    except CalcError:
        raise
    except Exception as exc:
        raise EvaluationError(f"公式求值失败：{type(exc).__name__}: {exc}") from exc

    # 5) 输出变量范围校验与可选输出单位换算。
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

    # 6) 生成代入与计算步骤，便于回答中展示“真的算了”。
    substitution = f"{card.get('display', card['expression'])} → {_substitute(card['expression'], values)}"
    steps.append(f"代入：{_substitute(card['expression'], values)}")
    steps.append(f"计算：{format_number(output_value)} {allow_output_unit or output_unit}")
    steps.append("范围与适用条件校验通过")

    # 7) 汇总实际使用的输入（用于自校验重算和回答展示）。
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
