# -*- coding: utf-8 -*-
"""全局配置：路径、固定演示时间、画像匹配词表与评分权重。

所有路径都相对项目根目录，不写死任何本机绝对路径。
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PAGES_DIR = RAW_DIR / "pages"
PAGES_V2_DIR = RAW_DIR / "pages_v2"
PROFILE_PATH = RAW_DIR / "profile.json"
SOURCES_PATH = RAW_DIR / "sources.json"
SOURCES_V2_PATH = RAW_DIR / "sources_v2.json"
KNOWLEDGE_DIR = DATA_DIR / "knowledge"
EXPORTS_DIR = DATA_DIR / "exports"
LOGS_DIR = PROJECT_ROOT / "logs"
DB_PATH = DATA_DIR / "campus.db"
DEMO_LOG_PATH = LOGS_DIR / "demo_output.txt"
AGENT_TRACE_PATH = LOGS_DIR / "agent_trace.jsonl"

# 演示使用固定的“当前时间”，保证构建、筛选、监测可复现。
DEFAULT_NOW = "2026-10-27T09:00:00"


def parse_now(value: str | None = None) -> datetime:
    """解析 --now / CAMPUS_NOW，默认 2026-10-27 09:00:00。"""
    raw = value or os.environ.get("CAMPUS_NOW") or DEFAULT_NOW
    raw = raw.strip().replace(" ", "T")
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        raise ValueError(f"无法解析时间：{raw!r}，请使用 YYYY-MM-DDTHH:MM:SS")


# 通知主题词表：主题 -> 命中关键词
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "竞赛": ["竞赛", "比赛", "大赛", "程序设计", "挑战赛"],
    "实习": ["实习", "企业实习", "实习意向"],
    "考研": ["考研", "推免", "推荐免试", "保研", "研究生招生"],
    "考试": ["期末考试", "考试", "缓考", "考场", "准考证"],
    "就业": ["双选会", "招聘", "就业", "用人单位", "求职"],
    "讲座": ["讲座", "报告会", "工作坊", "沙龙", "宣讲会"],
    "奖学金": ["奖学金", "助学金", "资助", "评奖评优"],
    "社会实践": ["社会实践", "志愿服务", "实践团队"],
    "创新创业": ["创新创业", "大创", "训练计划", "项目申报"],
    "文学": ["唐诗", "诗词", "文学", "吟诵", "人文素养"],
}

# 画像兴趣 -> {主题: 权重}
INTEREST_TOPICS: dict[str, dict[str, float]] = {
    "竞赛": {"竞赛": 1.0, "创新创业": 0.9, "社会实践": 0.4},
    "实习": {"实习": 1.0, "就业": 0.7, "社会实践": 0.4},
    "考研": {"考研": 1.0, "讲座": 0.2},
}

# 其他专业词：出现且未出现本人专业时，视为受众不匹配
OTHER_MAJORS = [
    "汉语言文学", "新闻学", "法学", "经济学", "管理学", "英语", "日语",
    "机械工程", "化学", "数学", "物理学", "历史学", "哲学", "视觉传达设计",
    "临床医学", "建筑学", "环境工程",
]

# 面向全校/不限专业的开放表述
OPEN_AUDIENCE_TERMS = [
    "全体本科生", "全校本科生", "全体学生", "全校学生", "所有学生",
    "各学院", "不限专业", "专业不限", "年级不限", "全校师生",
]

DEGREE_TERMS = ["本科生", "研究生", "博士生", "硕士生", "专科生"]
GRADE_TERMS = ["大一", "大二", "大三", "大四", "研一", "研二", "研三"]

# 相关性打分权重（受众、兴趣、紧急度、完整度，合计 1.0）
SCORE_WEIGHTS = {"audience": 0.35, "interest": 0.30, "urgency": 0.20, "completeness": 0.15}

# 待办动作：主题 -> 建议动作
ACTION_BY_TOPIC = {
    "竞赛": "报名参加竞赛并提交材料",
    "创新创业": "组队申报项目并提交申报书",
    "实习": "投递实习申请并提交材料",
    "就业": "报名参会并准备简历",
    "考研": "参加政策宣讲并完成预报名",
    "考试": "确认考试安排，必要时申请缓考",
    "讲座": "报名参加讲座",
    "奖学金": "提交奖学金申请材料",
    "社会实践": "提交社会实践材料",
}

FIELD_LABELS = {
    "title": "标题",
    "posted_at": "发布时间",
    "deadline": "截止时间",
    "event_time": "活动时间",
    "audience": "面向对象",
    "materials": "所需材料",
    "location": "地点",
    "contact": "联系人",
    "organization": "发布单位",
    "summary": "内容摘要",
}

# 单条通知完整度评估使用的字段
COMPLETENESS_FIELDS = ["title", "audience", "deadline", "materials", "url", "organization", "summary"]
