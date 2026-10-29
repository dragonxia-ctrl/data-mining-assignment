# -*- coding: utf-8 -*-
"""把 docs/*.md 转成可提交的 Word 文档。

支持：标题、段落、粗体、行内代码、无序/有序列表、管道表格、代码块、
图片（含图注）、引用块、分隔线、封面、目录域、页眉页脚页码。
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

INK = RGBColor(0x0B, 0x0B, 0x0B)
MUTED = RGBColor(0x52, 0x51, 0x4E)
ACCENT = RGBColor(0x12, 0x3B, 0x5C)
ACCENT2 = RGBColor(0x1E, 0x4F, 0x73)
LIGHT = "EEF4F8"
HEADER_FILL = "E6EFF5"
CODE_FILL = "F3F3F1"


def set_cn_font(run, name: str = "宋体", size: float = 10.5, bold: bool = False,
                color: Optional[RGBColor] = None, mono: bool = False):
    run.font.name = "Consolas" if mono else "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), "Consolas" if mono else name)


def shade(element, fill: str):
    tcPr = element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def shade_paragraph(p, fill: str):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def para_border(p, color: str = "123B5C", size: str = "8"):
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), color)
    pBdr.append(bottom)
    pPr.append(pBdr)


def add_field(paragraph, field: str, placeholder: str = ""):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = field
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(text)
    run._r.append(fld_end)


def add_toc(doc: Document):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_field(p, 'TOC \\o "1-3" \\h \\z \\u', "右键此处选择“更新域”生成目录")
    for run in p.runs:
        set_cn_font(run, "宋体", 10.5, color=MUTED)


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("第 ")
    set_cn_font(run, "宋体", 8.5, color=MUTED)
    add_field(p, "PAGE", "1")
    run = p.add_run(" 页 / 共 ")
    set_cn_font(run, "宋体", 8.5, color=MUTED)
    add_field(p, "NUMPAGES", "1")
    run = p.add_run(" 页")
    set_cn_font(run, "宋体", 8.5, color=MUTED)


def add_header(section, title: str):
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run(title)
    set_cn_font(run, "微软雅黑", 8, color=MUTED)
    para_border(p, color="D9D9D9", size="4")


def inline_runs(paragraph, text: str, size: float = 10.5, base_bold: bool = False):
    """处理 **bold**、`code`、[text](url)。"""
    pos = 0
    pattern = re.compile(r"(\*\*.+?\*\*|`.+?`|\[[^\]]+\]\([^)]+\))")
    for m in pattern.finditer(text):
        if m.start() > pos:
            run = paragraph.add_run(text[pos:m.start()])
            set_cn_font(run, "宋体", size, bold=base_bold)
        token = m.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_cn_font(run, "宋体", size, bold=True)
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_cn_font(run, "Consolas", size - 0.5, mono=True, color=RGBColor(0x7A, 0x3E, 0x00))
        else:
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token).groups()
            run = paragraph.add_run(label)
            set_cn_font(run, "宋体", size, bold=base_bold, color=ACCENT2)
        pos = m.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_cn_font(run, "宋体", size, bold=base_bold)


def add_paragraph(doc: Document, text: str, size: float = 10.5, indent: bool = True,
                  color: Optional[RGBColor] = None, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(3)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    inline_runs(p, text, size=size)
    if color:
        for run in p.runs:
            run.font.color.rgb = color
    return p


def add_heading(doc: Document, text: str, level: int):
    p = doc.add_paragraph()
    p.style = doc.styles[f"Heading {min(level, 3)}"]
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(text)
    if level == 1:
        set_cn_font(run, "微软雅黑", 18, bold=True, color=ACCENT)
        para_border(p, color="9BB7CC", size="8")
    elif level == 2:
        set_cn_font(run, "微软雅黑", 14, bold=True, color=ACCENT)
    else:
        set_cn_font(run, "微软雅黑", 11.5, bold=True, color=ACCENT2)
    return p


def add_list(doc: Document, text: str, ordered: bool = False, level: int = 0):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.8 + 0.6 * level)
    p.paragraph_format.first_line_indent = Cm(-0.4)
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(2)
    prefix = "" if not ordered else ""
    inline_runs(p, text, size=10.2)
    return p


def add_code(doc: Document, lines: List[str]):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.line_spacing = 1.05
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    shade_paragraph(p, CODE_FILL)
    for i, line in enumerate(lines):
        run = p.add_run(line)
        set_cn_font(run, "Consolas", 8.2, mono=True, color=RGBColor(0x20, 0x20, 0x20))
        if i < len(lines) - 1:
            run.add_break(WD_BREAK.LINE)


def add_table(doc: Document, header: List[str], rows: List[List[str]]):
    if not rows:
        return
    cols = len(header)
    size = 8.8 if cols <= 5 else (8.0 if cols <= 7 else 7.2)
    table = doc.add_table(rows=1, cols=cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    hdr = table.rows[0].cells
    for i, text in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        run = p.add_run(text)
        set_cn_font(run, "微软雅黑", size, bold=True, color=INK)
        shade(hdr[i]._tc, HEADER_FILL)
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row[:cols]):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            inline_runs(p, text, size=size)
    # 表后留白
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_image(doc: Document, path: Path, caption: str):
    if not path.exists():
        add_paragraph(doc, f"[图片缺失：{path}]", color=RGBColor(0xC0, 0x00, 0x00), indent=False)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    try:
        run.add_picture(str(path), width=Cm(16.2))
    except Exception:
        add_paragraph(doc, f"[图片无法插入：{path}]", color=RGBColor(0xC0, 0x00, 0x00), indent=False)
        return
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = cap.add_run(caption)
        set_cn_font(run, "宋体", 9, color=MUTED)


def parse_table(lines: List[str], start: int) -> Tuple[List[str], List[List[str]], int]:
    rows = []
    i = start
    while i < len(lines) and lines[i].strip().startswith("|"):
        raw = lines[i].strip().strip("|")
        cells = [c.strip() for c in raw.split("|")]
        rows.append(cells)
        i += 1
    if len(rows) >= 2 and all(re.fullmatch(r":?-{2,}:?", c) for c in rows[1]):
        header = rows[0]
        body = rows[2:]
    else:
        header = rows[0]
        body = rows[1:]
    return header, body, i


def convert(md_path: Path, out_path: Path, doc_title: str, subtitle: str):
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    doc = Document()

    # 页面设置
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)

    # 默认样式
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # 页眉页脚
    add_header(section, "课题五 · 摄影光学与曝光计算助手（改进版）")
    add_page_number_footer(section)

    # 封面：取第一个 # 标题；收集到第一个 ## 之前的 > 引用作为副标题/版本信息
    title = ""
    meta_lines = []
    body_start = len(lines)
    title_idx = None
    for i, line in enumerate(lines):
        if line.strip().startswith("# "):
            title_idx = i
            title = line.strip()[2:].strip()
            break
    if title_idx is not None:
        for i in range(title_idx + 1, len(lines)):
            s = lines[i].strip()
            if s.startswith("## "):
                body_start = i
                break
            if s.startswith(">"):
                text = s.lstrip(">").strip()
                if text:
                    meta_lines.append(text)
    else:
        title = doc_title
        body_start = 0
    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title_para.paragraph_format.space_before = Pt(90)
    run = title_para.add_run(title)
    set_cn_font(run, "微软雅黑", 26, bold=True, color=ACCENT)
    sub_para = doc.add_paragraph()
    sub_para.paragraph_format.space_before = Pt(10)
    run = sub_para.add_run(subtitle)
    set_cn_font(run, "微软雅黑", 14, color=ACCENT2)
    rule = doc.add_paragraph()
    rule.paragraph_format.space_before = Pt(8)
    run = rule.add_run(" ")
    set_cn_font(run, "宋体", 10)
    para_border(rule, color="123B5C", size="12")
    meta_lines = [m for m in meta_lines if not m.startswith("基于") and not m.startswith("课题五")]
    meta = doc.add_paragraph()
    meta.paragraph_format.space_before = Pt(18)
    for i, line in enumerate(meta_lines[:4]):
        run = meta.add_run(line.replace("`", ""))
        set_cn_font(run, "宋体", 10, color=MUTED)
        if i < len(meta_lines[:4]) - 1:
            run.add_break(WD_BREAK.LINE)
    date_para = doc.add_paragraph()
    date_para.paragraph_format.space_before = Pt(26)
    run = date_para.add_run("数据挖掘课程大作业 · 2026 年 10 月 · 项目组")
    set_cn_font(run, "宋体", 10, color=MUTED)
    doc.add_page_break()

    # 目录
    toc_title = doc.add_paragraph()
    run = toc_title.add_run("目　录")
    set_cn_font(run, "微软雅黑", 18, bold=True, color=ACCENT)
    para_border(toc_title, color="9BB7CC", size="8")
    add_toc(doc)
    doc.add_page_break()

    # 正文
    i = body_start
    first_h1 = True
    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if not s:
            i += 1
            continue
        if s.startswith("<!--"):
            i += 1
            continue
        if s.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            add_code(doc, code)
            continue
        if s.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
            if m:
                alt, rel = m.groups()
                img_path = (md_path.parent / rel).resolve()
                add_image(doc, img_path, alt)
            i += 1
            continue
        if s.startswith("# "):
            # 正文中的一级标题（通常不会出现）
            add_heading(doc, s[2:].strip(), 1)
            i += 1
            continue
        if s.startswith("## "):
            if not first_h1:
                doc.add_page_break()
            add_heading(doc, s[3:].strip(), 1)
            first_h1 = False
            i += 1
            continue
        if s.startswith("### "):
            add_heading(doc, s[4:].strip(), 2)
            i += 1
            continue
        if s.startswith("#### "):
            add_heading(doc, s[5:].strip(), 3)
            i += 1
            continue
        if s.startswith("|"):
            header, rows, nxt = parse_table(lines, i)
            if header:
                add_table(doc, header, rows)
            i = nxt
            continue
        if s.startswith("- "):
            while i < len(lines) and lines[i].strip().startswith("- "):
                add_list(doc, lines[i].strip()[2:], ordered=False)
                i += 1
            continue
        if re.match(r"^\d+\.\s+", s):
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                add_list(doc, re.sub(r"^\d+\.\s+", "", lines[i].strip()), ordered=True)
                i += 1
            continue
        if s.startswith("> "):
            p = add_paragraph(doc, s[2:].strip(), size=9.8, indent=False,
                              align=WD_ALIGN_PARAGRAPH.LEFT)
            shade_paragraph(p, LIGHT)
            for run in p.runs:
                run.italic = True
                run.font.color.rgb = MUTED
            i += 1
            continue
        if s == "---":
            p = doc.add_paragraph()
            para_border(p, color="D9D9D9", size="6")
            i += 1
            continue
        # 普通段落
        add_paragraph(doc, s)
        i += 1

    # 更新域
    settings = doc.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)

    doc.core_properties.title = title
    doc.core_properties.subject = subtitle
    doc.core_properties.author = "项目组"
    doc.core_properties.comments = "数据挖掘课程大作业 · 课题五 · Semantica"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    print(f"- {out_path}")
    return out_path


def main() -> int:
    jobs = [
        (DOCS / "设计文档.md", ROOT / "设计文档.docx",
         "课题五 专业领域问答与计算助手", "基于 Semantica 公式知识图谱的摄影光学计算助手"),
        (DOCS / "期末报告.md", ROOT / "期末报告.docx",
         "课题五 专业领域问答与计算助手", "基于 Semantica 公式知识图谱的摄影光学计算助手"),
        (DOCS / "实验评测记录.md", ROOT / "实验评测记录.docx",
         "课题五 专业领域问答与计算助手", "60 题逐题得分、基线、消融与鲁棒性"),
        (DOCS / "复现文档.md", ROOT / "复现文档.docx",
         "课题五 专业领域问答与计算助手", "数据准备、安装、构建、测试与评测"),
    ]
    outputs = []
    for md, out, title, subtitle in jobs:
        if not md.exists():
            print(f"跳过（缺少 {md}）")
            continue
        outputs.append(convert(md, out, title, subtitle))
    # 同步一份到 docs/
    for out in outputs:
        shutil.copy2(out, DOCS / out.name)
        print(f"- copy -> {DOCS / out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
