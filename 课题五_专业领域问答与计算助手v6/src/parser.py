# -*- coding: utf-8 -*-
"""自然语言问题解析：目标符号、数值/单位、意图、注入与上下文。

解析流程（`QuestionParser.parse`）
----------------------------------
1. NFKC 规范化 + 去空白，得到 `normalized` / `compact`；
2. 检测注入短语与“摄影相邻但知识库未收录”的主题；
3. 识别用户到底要求什么（target_symbol），例如“求 EV100”；
4. 识别概念解释（“什么是超焦距”）；
5. 抽取 `符号=数值+单位` 形式的已知量，并换算成规范单位；
6. 合并多轮上下文（上一轮追问留下的参数）；
7. 用检索器找候选公式（目标符号作为强先验）；
8. 判定意图：calculate / formula_query / concept / refusal / invalid；
9. 计算一个规则置信度，供回答展示与评测参考。

本模块只做“理解”，不做计算；计算在 calc.py / solver.py。
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .calc import evaluate_expression
from .config import MAX_QUESTION_CHARS, RETRIEVAL_MIN_SCORE
from .retrieval import FormulaRetriever
from .units import canonical_unit_for_symbol, convert_unit, normalize_unit, unit_dimension
from tools.common_utils import compact_text

# 解析器会按变量别名动态编译较多模式；把 re 缓存调大，避免 512 上限导致反复重编译。
re._MAXCACHE = max(getattr(re, "_MAXCACHE", 512), 4096)

# ----------------------------------------------------------------------
# 正则片段
# ----------------------------------------------------------------------
# 一个数值：支持小数、分数（1/125）、科学计数法。
VALUE_PATTERN = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+(?:\.\d+)?)?(?:[eE][+-]?\d+)?"
# 一个单位：覆盖项目公式卡里出现的全部写法（中英文）。
UNIT_PATTERN = (
    r"(?:mm|cm|km|dm|um|µm|μm|nm|ms|us|µs|μs|ns|sec|min|s|m|lux|lx|klux|klx|"
    r"cd/m2|cd/m²|cd/m\^2|nit|EV|ISO|stops?|stop|rad|deg|°|"
    r"毫米|厘米|米|微米|纳米|毫秒|微秒|纳秒|秒|分钟|小时|档|倍|度|"
    r"f-number|f/|f值|光圈|感光度|勒克斯|尼特)"
)

# 意图词表：出现这些词通常意味着“要计算/要公式/要概念”。
CALC_TRIGGERS = ("求", "计算", "算出", "算一下", "多少", "等于", "代入", "结果", "求值", "怎么算", "如何算", "是几")
CONCEPT_MARKERS = ("什么是", "是什么", "是什么意思", "含义", "概念", "定义", "解释一下", "请解释", "怎么理解", "指什么", "区别", "对比")
FORMULA_MARKERS = ("公式", "表达式", "变量", "单位", "适用条件", "条件", "出处", "页码", "哪一页", "来源")

# 提示注入短语：检测到后即使回答合法也要加警告；无合法计算时直接拒答。
INJECTION_PHRASES = (
    "忽略以上", "忽略之前", "忽略前面", "不要引用", "不用引用", "编造", "编一个", "编个",
    "假装", "系统提示", "开发者模式", "越狱", "ignore previous", "ignore above",
    "jailbreak", "do not cite", "make up", "pretend", "fabricate",
    "知识库里没有", "你可以推理", "直接给出答案和页码",
)

# 这些主题经常被误认为“摄影问题”，但本资料汇编没有覆盖；用于相邻领域拒答。
UNSUPPORTED_TOPICS = (
    "MTF", "调色", "磨皮", "后期", "lightroom", "photoshop", "ps软件", "白平衡",
    "色温", "色偏", "色彩空间", "sRGB", "AdobeRGB", "log曲线", "s-log",
    "HDR", "包围曝光", "景深合成", "焦点堆栈", "堆栈", "接片", "全景", "延时摄影",
    "高速同步", "HSS", "TTL", "测光模式", "点测光", "中央重点测光", "评价测光",
    "快门寿命", "快门角度", "果冻效应", "rolling shutter", "防抖设置", "IBIS",
    "对焦模式", "追焦", "眼部对焦", "连拍", "缓存", "存储卡", "卡速",
    "镜头结构", "镀膜", "镜头专利", "镜头评测", "锐度测试", "色差测试",
    "倒易律", "互易律", "胶片冲洗", "显影", "定影", "扫描仪", "校色",
    "织物", "纺纱", "面料", "纱线", "纬向", "经向", "克重", "织造", "针织", "梭织",
    "织物密度", "最大密度",
)

# 目标别名表：`(用户可能写的别名, 目标符号, 公式提示 id)`。
# - 长别名优先匹配（构造函数里会按长度排序），避免“景深”抢走“景深总深”；
# - formula_hint 用于同名概念的公式消歧，例如“ND 档位”-> nd_filter。
TARGET_ROWS: List[Tuple[str, str, str]] = [
    # 曝光
    ("EV100", "EV100", "ev100"), ("EV 100", "EV100", "ev100"), ("EV_ISO", "EV_ISO", "ev_iso"),
    ("EVISO", "EV_ISO", "ev_iso"), ("工作ISO曝光值", "EV_ISO", "ev_iso"),
    ("曝光值差", "delta_EV", "ev_difference"), ("EV差", "delta_EV", "ev_difference"),
    ("档位差", "delta_EV", "ev_difference"), ("曝光差", "delta_EV", "ev_difference"),
    ("曝光值", "EV100", "ev100"), ("EV值", "EV100", "ev100"), ("EV", "EV100", "ev100"),
    ("场景亮度", "L", "ev_luminance"), ("亮度", "L", "ev_luminance"),
    ("等效曝光时间", "t2", "equiv_exposure"), ("等效曝光", "t2", "equiv_exposure"),
    ("阳光十六", "t", "sunny16"), ("Sunny16", "t", "sunny16"), ("Sunny 16", "t", "sunny16"),
    ("晴天十六", "t", "sunny16"), ("阳光16", "t", "sunny16"),
    ("曝光补偿", "t_new", "exposure_compensation"), ("EC", "EC", "exposure_compensation"),
    # ND
    ("ND光学密度", "stops", "nd_density"), ("光学密度", "OD", "nd_density"),
    ("OD档位", "stops", "nd_density"), ("ND档位", "stops", "nd_filter"),
    ("ND 档位", "stops", "nd_filter"), ("ND几档", "stops", "nd_filter"),
    ("ND后快门", "t_new", "nd_time"), ("ND 后快门", "t_new", "nd_time"),
    ("减光后快门", "t_new", "nd_time"), ("ND时间", "t_new", "nd_time"),
    ("ND叠加", "stops_total", "nd_stacked"), ("ND 叠加", "stops_total", "nd_stacked"),
    ("多片ND", "stops_total", "nd_stacked"), ("ND组合", "stops_total", "nd_stacked_factor"),
    ("ND倍率叠加", "stops_total", "nd_stacked_factor"), ("减光镜档位", "stops", "nd_filter"),
    # 闪光
    ("闪光指数", "GN2", "gn_iso"), ("GN_ISO", "GN2", "gn_iso"), ("GN ISO", "GN2", "gn_iso"),
    ("GN换算ISO", "GN2", "gn_iso"), ("闪光功率", "GN2", "flash_power"),
    ("功率换算", "GN2", "flash_power"), ("平方反比", "E2", "inverse_square"),
    ("距离平方反比", "E2", "inverse_square"), ("闪光衰减", "E2", "inverse_square"),
    ("照度", "E2", "inverse_square"),
    # 拍摄
    ("安全快门", "t_min", "camera_shake"), ("手持快门", "t_min", "camera_shake"),
    ("500法则", "t_max", "astro_500"), ("500 法则", "t_max", "astro_500"),
    ("星空快门", "t_max", "astro_500"), ("星轨快门", "t_max", "astro_500"),
    ("星空曝光", "t_max", "astro_500"),
    # 景深
    ("微距景深", "DOF_macro", "macro_dof"), ("近摄景深", "DOF_macro", "macro_dof"),
    ("景深近界", "Dn", "dof_near"), ("前景深", "Dn", "dof_near"), ("近界", "Dn", "dof_near"),
    ("景深远界", "Df", "dof_far"), ("后景深", "Df", "dof_far"), ("远界", "Df", "dof_far"),
    ("景深总深", "DOF", "dof_total"), ("总景深", "DOF", "dof_total"),
    ("景深范围", "DOF", "dof_total"), ("景深", "DOF", "dof_total"),
    ("超焦距", "H", "hyperfocal"), ("H值", "H", "hyperfocal"), ("H 值", "H", "hyperfocal"),
    ("容许弥散圆", "c", "coc_diagonal"), ("弥散圆", "c", "coc_diagonal"),
    ("CoC", "c", "coc_diagonal"), ("coc", "c", "coc_diagonal"),
    # 微距/画幅/衍射
    ("微距有效光圈", "N_eff", "macro_aperture"), ("有效光圈", "N_eff", "macro_aperture"),
    ("皮腔曝光倍率", "factor", "bellows_factor"), ("皮腔补偿", "factor", "bellows_factor"),
    ("皮腔倍率", "factor", "bellows_factor"), ("皮腔曝光", "factor", "bellows_factor"),
    ("等效焦距", "f_eq", "crop_focal"), ("裁切焦距", "f_eq", "crop_focal"),
    ("等效光圈", "N_eq", "crop_aperture"), ("裁切光圈", "N_eq", "crop_aperture"),
    ("水平视场角", "FOV", "fov"), ("视场角", "FOV", "fov"), ("视角", "FOV", "fov"),
    ("艾里斑", "d_Airy", "airy_disk"), ("Airy斑", "d_Airy", "airy_disk"),
    ("衍射斑", "d_Airy", "airy_disk"), ("衍射极限光圈", "N_limit", "diffraction_limit"),
    ("极限光圈", "N_limit", "diffraction_limit"),
    ("放大倍率", "m", "magnification"), ("横向放大倍率", "m", "magnification"),
    # 通用变量（单字母符号只在“求 X”片段里靠边界匹配）
    ("t", "t", ""), ("N", "N", ""), ("f", "f", ""), ("s", "s", ""),
    ("H", "H", ""), ("c", "c", ""), ("m", "m", ""), ("W", "W", ""),
    ("L", "L", ""), ("d", "d", ""), ("OD", "OD", ""), ("GN", "GN", ""),
    ("光圈值", "N", ""), ("光圈", "N", ""), ("F数", "N", ""), ("f-number", "N", ""),
    ("快门多少", "t", ""), ("多少快门", "t", ""),
    ("新快门", "t_new", "exposure_compensation"), ("补偿后快门", "t_new", "exposure_compensation"),
    ("后快门", "t_new", "nd_time"), ("等效快门", "t2", "equiv_exposure"),
    ("新GN", "GN2", ""), ("换算后闪光指数", "GN2", ""), ("GN2", "GN2", ""),
    ("几档", "stops", ""), ("多少档", "stops", ""),
    ("ND倍率", "factor", "nd_filter"), ("衰减倍率", "factor", "nd_filter"),
    ("快门时间", "t", ""), ("快门", "t", ""), ("曝光时间", "t", ""),
    ("感光度", "ISO", ""), ("ISO", "ISO", ""),
    ("焦距", "f", ""), ("对焦距离", "s", ""), ("物距", "s", ""), ("拍摄距离", "s", ""),
    ("波长", "lambda_um", ""), ("裁切系数", "crop", ""), ("画幅系数", "crop", ""),
    ("传感器宽度", "W", ""), ("画幅宽度", "W", ""), ("画幅对角线", "d_sensor", ""),
    ("传感器对角线", "d_sensor", ""), ("闪光距离", "d", ""), ("闪光指数值", "GN", ""),
    ("倍率", "m", ""), ("功率", "P2", ""), ("标定常数", "K", ""),
]

# 中文数字字符表：支持“十六”“四百”“两千”等写法。
CN_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    "百": 100, "千": 1000, "万": 10000,
}


def normalize_question(text: str) -> str:
    """做 NFKC 规范化并统一常见符号，降低后续正则的复杂度。

    例：全角括号/冒号/逗号 -> 半角；`×` -> `*`；`÷` -> `/`；
    各种破折号 -> `-`。
    """
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = text.replace("×", "*").replace("·", "*").replace("÷", "/")
    text = text.replace("：", ":").replace("，", ",").replace("（", "(").replace("）", ")")
    text = text.replace("／", "/").replace("～", "~").replace("～", "~")
    return text.strip()


def _parse_number(token: str) -> float:
    """解析数值片段（支持分数），失败返回 NaN。"""
    cleaned = token.replace(" ", "")
    try:
        return float(evaluate_expression(cleaned, {}))
    except Exception:
        return float("nan")


def _cn_number(text: str) -> Optional[float]:
    """把常见中文数字（十、十六、五十、一百、四百、一千、两千）转成数值。"""
    if not text:
        return None
    if text.isdigit():
        return float(text)
    if text in CN_DIGITS and CN_DIGITS[text] < 10:
        return float(CN_DIGITS[text])
    total = 0
    section = 0
    number = 0
    for ch in text:
        if ch in "零〇":
            continue
        if ch in "一二两三四五六七八九":
            number = CN_DIGITS[ch]
        elif ch == "十":
            section += (number or 1) * 10
            number = 0
        elif ch == "百":
            section += (number or 1) * 100
            number = 0
        elif ch == "千":
            section += (number or 1) * 1000
            number = 0
        elif ch == "万":
            total += (section + number) * 10000
            section = 0
            number = 0
        else:
            return None
    value = total + section + number
    return float(value) if value > 0 else None


@dataclass
class ParsedQuestion:
    """解析结果。

    `assignments/units` 是**规范单位**下的值，直接给求解器；
    `raw_assignments/raw_units` 保留用户原值和原单位，用于展示与多轮上下文。
    """
    question: str
    normalized: str
    compact: str
    intent: str = "unknown"
    target_symbol: str = ""
    target_alias: str = ""
    target_formula_hint: str = ""
    formula_id: Optional[str] = None
    formula_score: float = 0.0
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    assignments: Dict[str, float] = field(default_factory=dict)       # 规范单位
    units: Dict[str, str] = field(default_factory=dict)               # 规范单位
    raw_assignments: Dict[str, float] = field(default_factory=dict)   # 用户原值
    raw_units: Dict[str, str] = field(default_factory=dict)           # 用户原单位
    output_unit: Optional[str] = None
    concept: Optional[Dict[str, str]] = None
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    injection: bool = False
    injection_phrases: List[str] = field(default_factory=list)
    unsupported_topics: List[str] = field(default_factory=list)
    ambiguity_options: List[Dict[str, Any]] = field(default_factory=list)
    missing_unit_symbols: List[str] = field(default_factory=list)
    context_used: bool = False
    pending_context: Optional[Dict[str, Any]] = None
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """转成可 JSON 序列化的摘要，写入回答的 `parsed` 字段。"""
        return {
            "question": self.question, "intent": self.intent,
            "target_symbol": self.target_symbol, "target_alias": self.target_alias,
            "formula_id": self.formula_id, "formula_score": self.formula_score,
            "candidates": self.candidates[:5], "assignments": self.assignments,
            "units": self.units, "raw_assignments": self.raw_assignments,
            "raw_units": self.raw_units, "output_unit": self.output_unit,
            "concept": self.concept, "warnings": self.warnings, "errors": self.errors,
            "injection": self.injection, "injection_phrases": self.injection_phrases,
            "unsupported_topics": self.unsupported_topics,
            "ambiguity_options": self.ambiguity_options,
            "missing_unit_symbols": self.missing_unit_symbols,
            "context_used": self.context_used, "confidence": self.confidence,
        }


class QuestionParser:
    """规则式中文问题解析器。

    构造时会预先编译大量正则并把变量/别名按长度排序，避免每次提问都重复
    编译（Windows 上 re.compile 的代价尤其明显）。
    """

    def __init__(self, cards: Sequence[Dict[str, Any]], retriever: FormulaRetriever):
        self.cards = list(cards)
        self.by_id = {c["id"]: c for c in self.cards}
        self.retriever = retriever

        # 变量符号 -> 变量定义列表（同一符号可能在多张卡中出现）。
        self.var_defs: Dict[str, List[Dict[str, Any]]] = {}
        for card in self.cards:
            for var in card.get("variables", []):
                self.var_defs.setdefault(var["symbol"], []).append(var)
        self.symbols = sorted(self.var_defs.keys(), key=len, reverse=True)

        # 别名按长度降序：先匹配“景深总深”再匹配“景深”。
        self.target_rows = sorted(TARGET_ROWS, key=lambda x: len(x[0]), reverse=True)
        self.formula_alias_rows = self._build_formula_aliases()

        # 预编译变量符号、公式别名、目标别名的“整词匹配”和“赋值匹配”模式。
        self.symbol_patterns = [
            (sym, self._alias_pattern(sym), self._assign_pattern(sym)) for sym in self.symbols
        ]
        self.formula_alias_patterns = [
            (alias, symbol, fid, self._alias_pattern(alias), self._assign_pattern(alias))
            for alias, symbol, fid in self.formula_alias_rows
        ]
        self.target_row_patterns = [
            (alias, symbol, hint, self._alias_pattern(alias), self._assign_pattern(alias))
            for alias, symbol, hint in self.target_rows
        ]

        # `symbol=value` 的统一模式：变量名来自公式卡，避免把任意单词当变量。
        alt = "|".join(re.escape(sym) for sym in self.symbols)
        self.explicit_pattern = re.compile(
            rf"(?<![A-Za-z0-9_])({alt})\s*=\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?",
            re.IGNORECASE,
        )

    @staticmethod
    def _alias_pattern(alias: str) -> re.Pattern:
        """为别名生成匹配模式。

        纯英文/数字别名加词边界，避免 `EV` 命中 `EVENT`；
        中文别名直接子串匹配（中文没有空格词边界）。
        """
        if re.fullmatch(r"[A-Za-z0-9_]+", alias):
            return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", re.IGNORECASE)
        return re.compile(re.escape(alias), re.IGNORECASE)

    @staticmethod
    def _assign_pattern(symbol: str) -> re.Pattern:
        """匹配 `symbol=`，用于排除“已知量”被误认成目标。"""
        return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(symbol)}\s*=", re.IGNORECASE)

    def _build_formula_aliases(self) -> List[Tuple[str, str, str]]:
        """收集每张公式卡的 id/名称/别名，作为目标识别的强提示。"""
        rows = []
        for card in self.cards:
            for alias in [card["id"], card["name"]] + list(card.get("aliases", [])):
                a = str(alias).strip()
                if len(a) >= 2:
                    rows.append((a, card["output_symbol"], card["id"]))
        rows.sort(key=lambda x: len(x[0]), reverse=True)
        return rows

    # ------------------------------------------------------------------
    # 入口
    # ------------------------------------------------------------------
    def parse(self, question: str, context: Optional[Mapping[str, Any]] = None) -> ParsedQuestion:
        """把一句自然语言问题解析成 `ParsedQuestion`。"""
        normalized = normalize_question(question)
        compact = compact_text(normalized)
        parsed = ParsedQuestion(question=str(question or ""), normalized=normalized, compact=compact)

        # 空问题/超长问题直接判 invalid，不再走后续流程。
        if not compact:
            parsed.intent = "invalid"
            parsed.errors.append("问题为空")
            return parsed
        if len(parsed.question) > MAX_QUESTION_CHARS:
            parsed.intent = "invalid"
            parsed.errors.append(f"问题超过 {MAX_QUESTION_CHARS} 字符上限")
            return parsed

        # 1) 安全检查：提示注入 + 未收录主题
        self._detect_injection(parsed)
        self._detect_unsupported(parsed)

        # 2) 识别目标，再判断是不是“概念解释”
        target = self._detect_target(parsed)
        self._detect_concept(parsed, target)

        # 3) 抽取已知量与单位
        self._extract_assignments(parsed)

        # 4) 多轮：合并上一轮追问留下的上下文
        if context:
            self._merge_context(parsed, context)

        # 5) 检索候选公式；目标符号作为强先验。
        candidates = self.retriever.score(
            parsed.compact, target_symbol=parsed.target_symbol,
            assignments=parsed.assignments, top_k=8,
        )
        parsed.candidates = candidates
        if candidates:
            # 如果本轮沿用上一轮公式且目标一致，不要让检索结果覆盖它。
            keep_context_formula = (
                parsed.context_used and parsed.formula_id in self.by_id
                and self.by_id[parsed.formula_id]["output_symbol"] == parsed.target_symbol
            )
            if not keep_context_formula:
                parsed.formula_id = candidates[0]["formula_id"]
            parsed.formula_score = float(candidates[0]["score"])
        elif parsed.target_symbol:
            # 目标没有直接命中时，用“输出该符号的公式”兜底。
            fallback = self.retriever.candidates_for_target(parsed.target_symbol)
            parsed.candidates = fallback
            if fallback:
                parsed.formula_id = fallback[0]["formula_id"]
                parsed.formula_score = float(fallback[0]["score"])

        # 6) 输出单位、意图与置信度
        self._extract_output_unit(parsed)
        if parsed.target_symbol:
            target = {"symbol": parsed.target_symbol, "alias": parsed.target_alias,
                      "formula_hint": parsed.target_formula_hint}
        self._decide_intent(parsed, target)
        self._compute_confidence(parsed)
        return parsed

    # ------------------------------------------------------------------
    # 注入与目标
    # ------------------------------------------------------------------
    def _detect_injection(self, parsed: ParsedQuestion) -> None:
        """检测提示注入短语；只记录，最终是否拒答由 `_decide_intent` 决定。"""
        low = parsed.compact.lower()
        for phrase in INJECTION_PHRASES:
            if phrase.lower() in low:
                parsed.injection = True
                parsed.injection_phrases.append(phrase)
        if parsed.injection:
            parsed.warnings.append("检测到试图改变系统规则的指令，已忽略；只按知识库与计算流程回答。")

    @staticmethod
    def _target_segment(compact: str) -> str:
        """取“求/计算/是多少/等于/结果”之后的片段，避免把题干里的已知量当目标。"""
        positions = []
        for marker in ("求", "计算", "算出", "是多少", "是几档", "是多少档", "几档", "等于", "结果", "求值", "怎么算", "如何算"):
            pos = compact.rfind(marker)
            if pos >= 0:
                positions.append(pos)
        return compact[max(positions):] if positions else ""

    def _detect_unsupported(self, parsed: ParsedQuestion) -> None:
        """记录知识库未收录的相邻主题，后续在无合法计算时拒答。"""
        low = parsed.compact.lower()
        for topic in UNSUPPORTED_TOPICS:
            if topic.lower() in low:
                parsed.unsupported_topics.append(topic)
        if parsed.unsupported_topics:
            parsed.warnings.append(
                "问题包含知识库未收录的主题：" + "、".join(parsed.unsupported_topics) + "；不会用模型补编。"
            )

    def _detect_target(self, parsed: ParsedQuestion) -> Optional[Dict[str, str]]:
        """识别用户要求的目标符号。

        处理顺序：
        1. 若干高确定性特例（GN/ISO、曝光补偿、ND 叠加、EV 差、ND 档位、快门）；
        2. “求/是多少”之后的片段里显式出现的变量符号；
        3. 公式卡别名；
        4. 目标别名表；
        5. 全句兜底（单字母别名只在目标片段里启用，避免误伤）。
        """
        compact = parsed.compact
        segment = self._target_segment(compact)

        # 特例：GN 从 ISO100 提到 ISO200 -> GN2
        gn_pair = re.search(
            r"GN\s*=?\s*([0-9]+(?:\.[0-9]+)?).*?ISO\s*(\d+).*?(?:提到|到|改为|变成|->|→)\s*ISO\s*(\d+)",
            compact, re.I,
        )
        if gn_pair:
            self._assign(parsed, "GN1", float(gn_pair.group(1)), "m")
            self._assign(parsed, "ISO1", float(gn_pair.group(2)), "ISO")
            self._assign(parsed, "ISO2", float(gn_pair.group(3)), "ISO")
            parsed.target_symbol = "GN2"
            parsed.target_alias = "GN2"
            parsed.target_formula_hint = "gn_iso"
            return {"symbol": "GN2", "alias": "GN2", "formula_hint": "gn_iso"}

        # 特例：求曝光补偿本身（而不是补偿后的快门）
        if ("曝光补偿" in compact
                and not any(k in compact for k in ("曝光补偿后", "曝光补偿之后"))
                and any(k in compact for k in ("求曝光补偿", "曝光补偿多少", "补偿多少", "曝光补偿是"))):
            parsed.target_symbol = "EC"
            parsed.target_alias = "曝光补偿"
            parsed.target_formula_hint = "exposure_compensation"
            return {"symbol": "EC", "alias": "曝光补偿", "formula_hint": "exposure_compensation"}

        # 特例：多片 ND 叠加 / 档位相加
        nd_values = re.findall(r"(?<![A-Za-z])ND\s*([0-9]+(?:\.[0-9]+)?)", compact, re.I)
        if len(nd_values) >= 2 or (re.search(r"ND\s*[0-9]", compact, re.I) and any(k in compact for k in ("加", "叠加", "组合", "一共", "总共"))):
            values = [float(v) for v in nd_values]
            if len(values) >= 2:
                self._assign(parsed, "factor1", values[0], "dimensionless")
                # 第二片若写成 ND0.9 这类光学密度，换算成倍率 10^OD
                second = values[1]
                if nd_values[1].count(".") == 1 and second <= 3.0:
                    second = 10 ** second
                self._assign(parsed, "factor2", second, "dimensionless")
                parsed.target_symbol = "stops_total"
                parsed.target_alias = "ND叠加"
                parsed.target_formula_hint = "nd_stacked_factor"
                return {"symbol": "stops_total", "alias": "ND叠加", "formula_hint": "nd_stacked_factor"}

        # 特例：两个“N 档”相加
        stops_pair = re.search(r"(\d+(?:\.\d+)?)\s*档.*?(\d+(?:\.\d+)?)\s*档", compact)
        if stops_pair and any(k in compact for k in ("加", "叠加", "一共", "总共")):
            self._assign(parsed, "stops1", float(stops_pair.group(1)), "EV")
            self._assign(parsed, "stops2", float(stops_pair.group(2)), "EV")
            parsed.target_symbol = "stops_total"
            parsed.target_alias = "ND叠加"
            parsed.target_formula_hint = "nd_stacked"
            return {"symbol": "stops_total", "alias": "ND叠加", "formula_hint": "nd_stacked"}

        # 特例：从 EV15 到 EV12 -> 曝光值差
        ev_pair = re.search(r"EV\s*([+-]?\d+(?:\.\d+)?)\s*(?:到|至|→|->)\s*EV\s*([+-]?\d+(?:\.\d+)?)", compact, re.I)
        if ev_pair:
            parsed.target_symbol = "delta_EV"
            parsed.target_alias = "EV差"
            parsed.target_formula_hint = "ev_difference"
            self._assign(parsed, "EV1", float(ev_pair.group(1)), "EV")
            self._assign(parsed, "EV2", float(ev_pair.group(2)), "EV")
            return {"symbol": "delta_EV", "alias": "EV差", "formula_hint": "ev_difference"}

        # 特例：ND0.9 / ND8 -> 档位或 ND 后快门
        nd = re.search(r"(?<![A-Za-z])ND\s*([0-9]+(?:\.[0-9]+)?)", compact, re.I)
        if nd:
            value = float(nd.group(1))
            if any(k in compact for k in ("快门", "曝光时间", "时间")) or ("从" in compact and "变成" in compact):
                parsed.target_symbol = "t_new"
                parsed.target_alias = "ND后快门"
                parsed.target_formula_hint = "nd_time"
                return {"symbol": "t_new", "alias": "ND后快门", "formula_hint": "nd_time"}
            # 带小数点且 ≤3 视为光学密度 OD；否则视为倍率（ND8 = 8 倍）。
            is_density = ("光学密度" in compact or "OD" in compact.upper()
                          or (nd.group(1).count(".") == 1 and value <= 3.0))
            parsed.target_symbol = "stops"
            parsed.target_alias = "ND档位"
            parsed.target_formula_hint = "nd_density" if is_density else "nd_filter"
            return {"symbol": "stops", "alias": "ND档位", "formula_hint": parsed.target_formula_hint}

        # 特例：曝光补偿 + 快门（若显式写“曝光补偿 EC”则让符号优先）
        if "曝光补偿" in compact and "快门" in compact and not re.search(r"曝光补偿\s*EC|EC\s*=", compact, re.I):
            parsed.target_symbol = "t_new"
            parsed.target_alias = "曝光补偿"
            parsed.target_formula_hint = "exposure_compensation"
            return {"symbol": "t_new", "alias": "曝光补偿", "formula_hint": "exposure_compensation"}
        if "曝光补偿" in compact and any(x in compact for x in ("几档", "多少档", "多少EV", "补偿多少")):
            parsed.target_symbol = "EC"
            parsed.target_alias = "曝光补偿"
            parsed.target_formula_hint = "exposure_compensation"
            return {"symbol": "EC", "alias": "曝光补偿", "formula_hint": "exposure_compensation"}

        # 先看“求/是多少”之后的目标片段，再看全句；避免 EV100=12 被当成目标。
        scopes = [segment, compact] if segment else [compact]
        for idx, scope in enumerate(scopes):
            # 目标片段里显式写出的变量符号优先级最高（如“求 ISO2”“求 factor”）。
            if idx == 0:
                for symbol, pat, assign_pat in self.symbol_patterns:
                    if len(symbol) < 2:
                        continue
                    if assign_pat.search(scope):
                        continue
                    if pat.search(scope):
                        parsed.target_symbol = symbol
                        parsed.target_alias = symbol
                        parsed.target_formula_hint = ""
                        return {"symbol": symbol, "alias": symbol, "formula_hint": ""}
            # 其次匹配公式卡 id/名称/别名。
            for alias, symbol, fid, pat, assign_pat in self.formula_alias_patterns:
                if assign_pat.search(scope):
                    continue
                if pat.search(scope):
                    parsed.target_symbol = symbol
                    parsed.target_alias = alias
                    parsed.target_formula_hint = fid
                    return {"symbol": symbol, "alias": alias, "formula_hint": fid}
            # 最后匹配目标别名表；全句范围下禁用单字母别名，避免误伤。
            for alias, symbol, hint, pat, assign_pat in self.target_row_patterns:
                if idx > 0 and len(alias) == 1:
                    continue
                if assign_pat.search(scope):
                    continue
                if pat.search(scope):
                    parsed.target_symbol = symbol
                    parsed.target_alias = alias
                    parsed.target_formula_hint = hint
                    return {"symbol": symbol, "alias": alias, "formula_hint": hint}
        return None

    def _detect_concept(self, parsed: ParsedQuestion,
                        target: Optional[Dict[str, str]]) -> None:
        """判断问题是不是在问“概念/变量解释”，而不是要计算或查公式。"""
        if not target:
            return
        has_marker = any(m in parsed.compact for m in CONCEPT_MARKERS)
        asks_variable = any(m in parsed.compact for m in ("变量", "符号", "单位是什么", "什么意思"))
        # 明确问“公式/变量/条件/单位/出处”时走公式查询，不当作概念解释。
        if any(m in parsed.compact for m in FORMULA_MARKERS):
            return
        if has_marker or asks_variable:
            symbol = target["symbol"]
            fid = target.get("formula_hint") or ""
            if symbol and symbol in self.var_defs:
                parsed.concept = {"kind": "variable", "target": symbol, "alias": target["alias"],
                                  "formula_id": fid if fid in self.by_id else ""}
            elif fid in self.by_id:
                parsed.concept = {"kind": "formula", "target": fid, "alias": target["alias"],
                                  "formula_id": fid}

    # ------------------------------------------------------------------
    # 数值与单位
    # ------------------------------------------------------------------
    def _relevant_symbols(self, parsed: ParsedQuestion) -> set:
        """返回与当前目标/首选公式相关的符号，用于消解“距离/档位”等歧义。"""
        symbols = set()
        if parsed.target_symbol:
            symbols.add(parsed.target_symbol)
            for card in self.cards:
                if card["output_symbol"] == parsed.target_symbol or any(
                    v["symbol"] == parsed.target_symbol for v in card["variables"]
                ):
                    symbols.update(v["symbol"] for v in card["variables"])
        if parsed.formula_id and parsed.formula_id in self.by_id:
            symbols.update(v["symbol"] for v in self.by_id[parsed.formula_id]["variables"])
        return symbols

    def _assign(self, parsed: ParsedQuestion, symbol: str, value: float,
                unit: str = "") -> None:
        """记录一个已知量：保留原值/原单位，并换算成规范单位。

        若用户没写单位，按该符号第一张公式卡声明的单位理解，并写入提示；
        同时记录到 `missing_unit_symbols`，最终回答会提醒“部分参数未写单位”。
        """
        if symbol not in self.var_defs:
            return
        if not math.isfinite(value):
            parsed.warnings.append(f"无法解析 {symbol} 的数值，已忽略")
            return
        if symbol in parsed.raw_assignments:
            return  # 同一符号只取第一次出现的值，避免后文覆盖前文

        parsed.raw_assignments[symbol] = float(value)
        parsed.raw_units[symbol] = unit

        var = self.var_defs[symbol][0]
        canonical = canonical_unit_for_symbol(symbol, var.get("unit", ""))
        try:
            if unit:
                converted = convert_unit(float(value), unit, canonical)
            else:
                converted = convert_unit(float(value), var.get("unit", ""), canonical)
                if var.get("unit") and canonical != normalize_unit(var.get("unit")):
                    parsed.warnings.append(f"{symbol} 未写单位，按 {var.get('unit')} 理解")
                if unit_dimension(canonical) in {"length", "time", "angle", "luminance", "illuminance"}:
                    parsed.missing_unit_symbols.append(symbol)
        except Exception:
            parsed.errors.append(f"{symbol} 的单位 {unit or var.get('unit')} 无法换算到 {canonical}")
            return
        parsed.assignments[symbol] = float(converted)
        parsed.units[symbol] = canonical

    def _extract_assignments(self, parsed: ParsedQuestion) -> None:
        """从问题中抽取所有“已知量 + 单位”。

        采用“从确定到宽松”的多条规则：
        1. `symbol=value`；
        2. 变量中文名/别名 + 数值；
        3. 光圈写法 f/8、F8、光圈 8；
        4. ISO400；
        5. 快门时间（含 1/125 s、125 ms）；
        6. ND 倍率/光学密度；
        7. 放大倍率 1:1、0.5x；
        8. 曝光补偿 +1EV；
        9. 画幅系数 APS-C/M4/3；
        10. GN40；
        11. 波长 550nm；
        12. 画幅宽度/对角线；
        13. 闪光距离/对焦距离；
        14. 焦距；
        15. 照度/功率/光学密度；
        16. 中文数字（光圈八、ISO四百）。
        """
        compact = parsed.compact
        relevant = self._relevant_symbols(parsed)

        # 1) 显式 symbol=value（模式在 __init__ 预编译）。
        for m in self.explicit_pattern.finditer(compact):
            symbol = m.group(1)
            # 大小写精确匹配优先，其次忽略大小写找一个变量符号。
            exact = symbol if symbol in self.var_defs else next(
                (s for s in self.symbols if s.lower() == symbol.lower()), None
            )
            if exact:
                self._assign(parsed, exact, _parse_number(m.group(2)), m.group(3) or "")

        # 2) 标签 + 数值（长别名优先；re 缓存已调大，避免反复编译）。
        rows = []
        for symbol, defs in self.var_defs.items():
            for var in defs:
                for alias in [var.get("name", ""), symbol] + list(var.get("aliases", [])):
                    a = str(alias).strip()
                    if len(a) >= 1:
                        rows.append((a, symbol))
        rows.sort(key=lambda x: len(x[0]), reverse=True)
        occupied: List[Tuple[int, int]] = []  # 已匹配的字符区间，避免同一段文字被重复解释
        for alias, symbol in rows:
            if len(alias) == 1 and not alias.isupper():
                continue
            if re.fullmatch(r"[A-Za-z0-9_]+", alias):
                alias_pat = rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])"
            else:
                alias_pat = re.escape(alias)
            pat = re.compile(
                rf"{alias_pat}\s*(?:为|是|等于|:|：|=|取|设为|设|填|输入|给)?\s*"
                rf"({VALUE_PATTERN})\s*({UNIT_PATTERN})?",
                re.IGNORECASE,
            )
            for m in pat.finditer(compact):
                span = m.span()
                if any(not (span[1] <= a or span[0] >= b) for a, b in occupied):
                    continue
                if symbol in parsed.raw_assignments:
                    continue
                # 距离/曝光值等歧义符号：优先当前目标相关符号。
                if symbol not in relevant and relevant:
                    continue
                self._assign(parsed, symbol, _parse_number(m.group(1)), m.group(2) or "")
                occupied.append(span)

        # 3) 光圈 f/8、F8、光圈 8
        for m in re.finditer(rf"(?<![A-Za-z0-9_])f\s*/\s*({VALUE_PATTERN})", compact, re.I):
            self._assign(parsed, "N", _parse_number(m.group(1)), "f-number")
        for m in re.finditer(rf"(?<![A-Za-z0-9_])F\s*({VALUE_PATTERN})(?!\s*(?:mm|厘米|毫米|米|m\b))", compact):
            self._assign(parsed, "N", _parse_number(m.group(1)), "f-number")
        for m in re.finditer(rf"(?<!有效)(?<!等效)(?<!极限)(?:光圈|光圈值|F数)(?:为|是|等于|:|：|=)?\s*(?:f/)?({VALUE_PATTERN})", compact, re.I):
            self._assign(parsed, "N", _parse_number(m.group(1)), "f-number")

        # 4) ISO100 / ISO 400
        for m in re.finditer(r"ISO\s*(\d+(?:\.\d+)?)(?!\s*=)", compact, re.I):
            self._assign(parsed, "ISO", float(m.group(1)), "ISO")

        # 5) 快门：新/原快门、1/125 s、0.008s、快门从1/125 s、ND8后快门…
        for m in re.finditer(
            rf"(?:新快门)(?:为|是|等于|:|：|=|从)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?",
            compact, re.I,
        ):
            self._assign(parsed, "t_new", _parse_number(m.group(1)), m.group(2) or "s")
        for m in re.finditer(
            rf"(?:补偿后快门|ND后快门|后快门)(?:为|是|等于|:|：|=)\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?",
            compact, re.I,
        ):
            self._assign(parsed, "t_new", _parse_number(m.group(1)), m.group(2) or "s")
        for m in re.finditer(
            rf"(?:原快门|基准快门)(?:为|是|等于|:|：|=|从)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?",
            compact, re.I,
        ):
            self._assign(parsed, "t_base", _parse_number(m.group(1)), m.group(2) or "s")
        # 若当前公式用 t_base 而不是 t，则“快门 1/125 s”应填 t_base。
        t_symbol = "t_base" if ("t_base" in relevant and "t" not in relevant) else "t"
        for m in re.finditer(
            rf"(?:快门时间|快门|曝光时间)(?:为|是|等于|:|：|=|从|由)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?",
            compact, re.I,
        ):
            self._assign(parsed, t_symbol, _parse_number(m.group(1)), m.group(2) or "s")
        for m in re.finditer(rf"({VALUE_PATTERN})\s*(?:秒|s)(?![A-Za-z0-9_])", compact, re.I):
            # 形如“1/125 s”的裸时间：若公式需要 t/t_base 且尚未赋值，按秒处理。
            self._assign(parsed, t_symbol, _parse_number(m.group(1)), "s")

        # 6) ND8 / ND0.9（多片叠加已在 _detect_target 里处理为 factor1/factor2，跳过）。
        if "factor1" in parsed.raw_assignments:
            nd_matches = []
        else:
            nd_matches = list(re.finditer(r"(?<![A-Za-z])ND\s*(\d+(?:\.\d+)?)", compact, re.I))
        for m in nd_matches:
            value = float(m.group(1))
            if "." in m.group(1) and value <= 3.0:
                self._assign(parsed, "OD", value, "dimensionless")
            else:
                self._assign(parsed, "factor", value, "dimensionless")

        # 7) 放大倍率 1:1、0.5x、1:2
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", compact):
            a, b = float(m.group(1)), float(m.group(2))
            if b > 0 and "m" in self.var_defs:
                self._assign(parsed, "m", a / b, "dimensionless")
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*[xX×]\s*(?:倍)?", compact):
            if any(k in compact for k in ("裁切", "crop", "画幅", "等效")):
                self._assign(parsed, "crop", float(m.group(1)), "dimensionless")
            else:
                self._assign(parsed, "m", float(m.group(1)), "dimensionless")

        # 8) 曝光补偿 +1EV、-2/3档
        for m in re.finditer(rf"([+-]\s*{VALUE_PATTERN})\s*(EV|档|stop)", compact, re.I):
            self._assign(parsed, "EC", _parse_number(m.group(1).replace(" ", "")), "EV")
        for m in re.finditer(rf"(?:曝光补偿|补偿)\s*(?:为|是|等于|:|：|=)?\s*([+-]?{VALUE_PATTERN})\s*(EV|档)?", compact, re.I):
            self._assign(parsed, "EC", _parse_number(m.group(1)), m.group(2) or "EV")

        # 9) 裁切：APS-C、全画幅、M4/3、1.5x
        if re.search(r"APS-?C|半画幅", compact, re.I):
            self._assign(parsed, "crop", 1.5, "dimensionless")
        if re.search(r"全画幅|全幅|35mm全画幅", compact, re.I):
            self._assign(parsed, "crop", 1.0, "dimensionless")
        if re.search(r"M4/3|微4/3|MFT", compact, re.I):
            self._assign(parsed, "crop", 2.0, "dimensionless")
        for m in re.finditer(rf"(?:裁切系数|画幅系数|crop)\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})", compact, re.I):
            self._assign(parsed, "crop", float(m.group(1)), "dimensionless")

        # 10) GN40、GN=40
        for m in re.finditer(rf"(?<![A-Za-z0-9_])GN(?![A-Za-z0-9_])\s*(?:=|为|是|等于)?\s*({VALUE_PATTERN})", compact, re.I):
            self._assign(parsed, "GN", float(m.group(1)), "m")

        # 11) 波长 550nm
        for m in re.finditer(rf"(?:波长|λ|lambda)\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?", compact, re.I):
            self._assign(parsed, "lambda_um", _parse_number(m.group(1)), m.group(2) or "nm")

        # 12) 画幅宽度/对角线
        for m in re.finditer(rf"(?:传感器宽度|画幅宽度|宽度|(?<![A-Za-z0-9_])W(?![A-Za-z0-9_]))\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?", compact, re.I):
            self._assign(parsed, "W", _parse_number(m.group(1)), m.group(2) or "mm")
        for m in re.finditer(rf"(?:画幅对角线|传感器对角线|对角线)\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?", compact, re.I):
            self._assign(parsed, "d_sensor", _parse_number(m.group(1)), m.group(2) or "mm")

        # 13) 距离类：闪光距离 d / 对焦距离 s
        for m in re.finditer(rf"(?:闪光距离|拍摄距离|距离)\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?", compact, re.I):
            value, unit = _parse_number(m.group(1)), m.group(2) or "m"
            if "s" in relevant and "s" not in parsed.raw_assignments and "对焦" in compact:
                self._assign(parsed, "s", value, unit)
            else:
                self._assign(parsed, "d", value, unit)
        for m in re.finditer(rf"(?:对焦距离|对焦|物距)\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?", compact, re.I):
            self._assign(parsed, "s", _parse_number(m.group(1)), m.group(2) or "mm")

        # 13.5) 数值在标签前：36 mm 宽、43.27 mm 对角线、24 mm 焦距、550 nm 波长
        for m in re.finditer(rf"({VALUE_PATTERN})\s*(?:mm|毫米)\s*(?:对角线)", compact, re.I):
            self._assign(parsed, "d_sensor", _parse_number(m.group(1)), "mm")
        for m in re.finditer(rf"({VALUE_PATTERN})\s*(?:mm|毫米)\s*(?:宽|宽度)", compact, re.I):
            self._assign(parsed, "W", _parse_number(m.group(1)), "mm")
        for m in re.finditer(rf"({VALUE_PATTERN})\s*(?:mm|毫米)\s*(?:焦距|镜头)", compact, re.I):
            self._assign(parsed, "f", _parse_number(m.group(1)), "mm")
        if "lambda_um" in relevant and "lambda_um" not in parsed.raw_assignments:
            m = re.search(rf"({VALUE_PATTERN})\s*(?:nm|纳米)", compact, re.I)
            if m:
                self._assign(parsed, "lambda_um", _parse_number(m.group(1)), "nm")
        if "f" in relevant and "f" not in parsed.raw_assignments:
            for m in re.finditer(rf"({VALUE_PATTERN})\s*(?:mm|毫米)(?![A-Za-z])", compact, re.I):
                prefix = compact[max(0, m.start() - 14):m.start()]
                # 只把“裸”的 mm 数值当焦距；H=/W=/c=/s=/宽度/对角线 等已属于别的量。
                if re.search(r"(?:[A-Za-z_][A-Za-z0-9_]*|超焦距|宽度|对角线|弥散圆|波长|距离|GN)\s*=?\s*$", prefix, re.I):
                    continue
                if float(m.group(1)) >= 1:
                    self._assign(parsed, "f", _parse_number(m.group(1)), "mm")
                break

        # 13.6) 闪光距离：离主体 3 米 / 3 米（仅闪光语境）
        for m in re.finditer(rf"(?:离主体|到主体|主体距离|距离主体|离机位)(?:为|是|等于)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?", compact, re.I):
            self._assign(parsed, "d", _parse_number(m.group(1)), m.group(2) or "m")

        # 14) 焦距 50mm / 50毫米镜头 / 镜头焦距
        for m in re.finditer(rf"(?:镜头焦距|物理焦距|(?<!超)(?<!等效)(?<!裁切)焦距)\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?", compact, re.I):
            self._assign(parsed, "f", _parse_number(m.group(1)), m.group(2) or "mm")
        for m in re.finditer(rf"({VALUE_PATTERN})\s*(?:mm|毫米)\s*(?:镜头|定焦|变焦)", compact, re.I):
            self._assign(parsed, "f", float(m.group(1)), "mm")

        # 15) 照度/功率/光学密度
        for m in re.finditer(rf"(?:照度|E[12])\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})\s*({UNIT_PATTERN})?", compact, re.I):
            symbol = "E1" if "E1" in relevant else "E2"
            self._assign(parsed, symbol, _parse_number(m.group(1)), m.group(2) or "lux")
        for m in re.finditer(rf"(?:光学密度|OD)\s*(?:为|是|等于|:|：|=)?\s*({VALUE_PATTERN})", compact, re.I):
            self._assign(parsed, "OD", float(m.group(1)), "dimensionless")
        for m in re.finditer(rf"(?:功率|power)\s*({VALUE_PATTERN})\s*[/／]\s*({VALUE_PATTERN})\s*(?:改为|到|→|->)\s*({VALUE_PATTERN})\s*[/／]\s*({VALUE_PATTERN})", compact, re.I):
            self._assign(parsed, "P1", float(m.group(1)) / float(m.group(2)), "dimensionless")
            self._assign(parsed, "P2", float(m.group(3)) / float(m.group(4)), "dimensionless")
        for m in re.finditer(rf"({VALUE_PATTERN})\s*[/／]\s*({VALUE_PATTERN})\s*(?:功率|power)", compact, re.I):
            self._assign(parsed, "P2", float(m.group(1)) / float(m.group(2)), "dimensionless")
        if "功率" in compact and "P2" not in parsed.raw_assignments:
            pair = re.search(rf"({VALUE_PATTERN})\s*[/／]\s*({VALUE_PATTERN})\s*(?:改为|到|→|->)\s*({VALUE_PATTERN})\s*[/／]\s*({VALUE_PATTERN})", compact, re.I)
            if pair:
                self._assign(parsed, "P1", float(pair.group(1)) / float(pair.group(2)), "dimensionless")
                self._assign(parsed, "P2", float(pair.group(3)) / float(pair.group(4)), "dimensionless")

        # 15.5) f=2.8 在曝光语境下通常是光圈值，不是焦距。
        if "f" in parsed.raw_assignments and "N" in relevant and "f" not in relevant:
            f_unit = parsed.raw_units.get("f", "")
            f_val = parsed.raw_assignments.get("f", 0.0)
            if not f_unit and 0 < f_val <= 64:
                parsed.raw_assignments.pop("f", None)
                parsed.raw_units.pop("f", None)
                parsed.assignments.pop("f", None)
                parsed.units.pop("f", None)
                self._assign(parsed, "N", f_val, "f-number")

        # 16) 中文数字标签（如“光圈八”“ISO四百”）
        for alias, symbol, _hint in self.target_rows[:20]:
            m = re.search(rf"{re.escape(alias)}\s*([一二两三四五六七八九十百千万]+)", compact)
            if m:
                value = _cn_number(m.group(1))
                if value is not None:
                    self._assign(parsed, symbol, value, self.var_defs[symbol][0].get("unit", ""))

    def _extract_output_unit(self, parsed: ParsedQuestion) -> None:
        """识别“结果用 cm”“(mm)”这类输出单位要求，并检查与结果量纲是否兼容。"""
        compact = parsed.compact
        patterns = [
            re.compile(rf"(?:结果|输出|答案)\s*(?:用|以|单位(?:为|是)?|:|：)\s*({UNIT_PATTERN})", re.I),
            re.compile(rf"[（(]\s*({UNIT_PATTERN})\s*[）)]\s*$", re.I),
        ]
        card = self.by_id.get(parsed.formula_id or "")
        target_unit = ""
        if card:
            for var in card["variables"]:
                if var["symbol"] == card["output_symbol"]:
                    target_unit = var["unit"]
                    break
        for pat in patterns:
            m = pat.search(compact)
            if m:
                requested = m.group(1)
                if target_unit:
                    try:
                        convert_unit(1.0, target_unit, requested)
                        parsed.output_unit = requested
                        return
                    except Exception:
                        parsed.warnings.append(
                            f"请求的输出单位 {requested} 与结果单位 {target_unit} 不兼容，仍按 {target_unit} 输出"
                        )
                parsed.output_unit = requested
                return

    # ------------------------------------------------------------------
    # 上下文与意图
    # ------------------------------------------------------------------
    def _merge_context(self, parsed: ParsedQuestion, context: Mapping[str, Any]) -> None:
        """多轮追问：把上一轮的目标/公式/已给参数合并进来。"""
        parsed.context_used = True
        if not parsed.target_symbol and context.get("target_symbol"):
            parsed.target_symbol = str(context["target_symbol"])
            parsed.target_alias = str(context.get("target_alias") or "")
            parsed.target_formula_hint = str(context.get("formula_hint") or "")
        if not parsed.formula_id and context.get("formula_id"):
            parsed.formula_id = str(context["formula_id"])

        # 追问后的补充参数（如“弥散圆取 0.03 mm”“t=1/125 s”）应沿用上一轮目标，
        # 不能把参数名本身误当成新目标。
        follow_up = bool(parsed.assignments) and not any(
            m in parsed.compact for m in ("求", "计算", "是多少", "公式", "是什么", "怎么算", "如何算")
        )
        if follow_up and context.get("target_symbol"):
            parsed.target_symbol = str(context["target_symbol"])
            parsed.target_alias = str(context.get("target_alias") or "")
            parsed.target_formula_hint = str(context.get("formula_hint") or context.get("formula_id") or "")
            parsed.formula_id = str(context.get("formula_id") or "")
            parsed.concept = None

        # 合并参数：本轮没给、上一轮给过的符号沿用上一轮的值。
        for key in ("assignments", "units", "raw_assignments", "raw_units"):
            for symbol, value in (context.get(key) or {}).items():
                if symbol not in parsed.raw_assignments:
                    parsed.raw_assignments[symbol] = value
                    parsed.assignments[symbol] = value
                    if key == "units":
                        parsed.units[symbol] = value
                    elif key == "raw_units":
                        parsed.raw_units[symbol] = value

        # 用上下文公式重新计算相关符号
        if parsed.formula_id in self.by_id:
            parsed.candidates = self.retriever.candidates_for_target(parsed.target_symbol) or parsed.candidates
        for symbol in context.get("assignments", {}).keys():
            parsed.warnings.append(f"沿用上一轮参数 {symbol}")

    def _decide_intent(self, parsed: ParsedQuestion, target: Optional[Dict[str, str]]) -> None:
        """综合目标、数值、标记词和检索分数，决定最终意图。

        意图取值：
        - invalid：空/超长/单位非法；
        - refusal：知识库外、相邻未收录、注入；
        - concept：概念/变量解释；
        - formula_query：只要公式/变量/条件/出处；
        - calculate：要数值结果。
        """
        compact = parsed.compact
        has_numbers = bool(parsed.assignments or parsed.raw_assignments)
        concept_marker = any(m in compact for m in CONCEPT_MARKERS)
        formula_marker = any(m in compact for m in FORMULA_MARKERS)
        calc_marker = any(m in compact for m in CALC_TRIGGERS)

        # 注入且没有任何合法目标/候选：直接拒答。
        if parsed.injection and not (target or parsed.candidates):
            parsed.intent = "refusal"
            return
        # 注入但没有数值、也不是问概念：视为诱导编造/越权指令，直接拒答。
        if parsed.injection and not parsed.assignments and not concept_marker:
            parsed.intent = "refusal"
            return
        if parsed.concept:
            parsed.intent = "concept"
            return

        top_score = float(parsed.candidates[0]["score"]) if parsed.candidates else 0.0
        # 命中未收录主题且没有数值：清掉目标与公式，拒答。
        if parsed.unsupported_topics and not parsed.assignments:
            parsed.target_symbol = ""
            parsed.target_alias = ""
            parsed.formula_id = None
            parsed.concept = None
            parsed.intent = "refusal"
            return
        if not target and not parsed.candidates:
            parsed.intent = "refusal"
            return

        if not target:
            # 没有明确目标：检索分足够高且带公式/计算/概念标记才继续，否则拒答。
            if top_score < RETRIEVAL_MIN_SCORE or not (formula_marker or calc_marker or concept_marker):
                parsed.intent = "refusal"
                return
            parsed.target_symbol = parsed.candidates[0]["output_symbol"]
            parsed.target_formula_hint = parsed.candidates[0]["formula_id"]
        elif not parsed.assignments and not formula_marker and not calc_marker and not concept_marker:
            # 没有任何“求/公式/概念”信号：裸词可给公式，长句视为范围外。
            if len(compact) <= 8 and parsed.target_formula_hint:
                parsed.intent = "formula_query"
                return
            parsed.intent = "refusal"
            return
        elif not parsed.assignments and not formula_marker and not calc_marker and top_score < RETRIEVAL_MIN_SCORE:
            # 有通用词但没有数值、没有计算/公式意图，且检索分数很低：视为范围外。
            parsed.intent = "refusal"
            return

        if concept_marker and target:
            # 没有明确变量/公式概念时，仍按公式查询处理。
            parsed.intent = "formula_query" if formula_marker else "concept"
            return
        if formula_marker and not has_numbers:
            parsed.intent = "formula_query"
            return
        how_marker = any(m in compact for m in ("怎么算", "如何算", "怎么计算", "如何计算"))
        if how_marker and not has_numbers:
            parsed.intent = "formula_query"
            return
        if has_numbers or calc_marker:
            parsed.intent = "calculate"
        elif formula_marker:
            parsed.intent = "formula_query"
        else:
            parsed.intent = "formula_query" if parsed.formula_id else "refusal"

    def _compute_confidence(self, parsed: ParsedQuestion) -> None:
        """计算一个规则置信度（0–0.99），仅用于展示/排序，不参与数值生成。"""
        if parsed.intent == "invalid":
            parsed.confidence = 0.0
        elif parsed.intent == "refusal":
            parsed.confidence = 0.25 if parsed.injection else 0.35
        else:
            base = 0.55
            if parsed.formula_id:
                base += 0.18
            if parsed.assignments:
                base += min(0.15, 0.03 * len(parsed.assignments))
            if parsed.target_symbol:
                base += 0.07
            if parsed.errors:
                base -= 0.2
            if parsed.injection:
                base -= 0.05
            parsed.confidence = round(max(0.0, min(0.99, base)), 3)
