# -*- coding: utf-8 -*-
"""把资料汇编 Markdown 转成每页固定 A4 的 HTML，并调用 Edge/Chrome 打印 PDF。

页码与 Markdown 的 `<!-- page: N -->` 一一对应；生成后会尝试统计 PDF 页数。
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MANUAL_HTML_PATH, MANUAL_PATH, MANUAL_PDF_PATH  # noqa: E402
from src.extract import split_manual_pages  # noqa: E402

EDGE_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
]


def inline(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    return text


def markdown_to_html(text: str) -> str:
    lines = text.splitlines()
    out = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()
        if not line or line.startswith("<!--"):
            i += 1
            continue
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{inline(line[level:].strip())}</h{level}>")
            i += 1
            continue
        if re.match(r"^\|.*\|$", line):
            rows = []
            while i < len(lines) and re.match(r"^\|.*\|$", lines[i].strip()):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            if len(rows) >= 2 and all(re.fullmatch(r":?-{2,}:?", c) for c in rows[1]):
                header = rows[0]
                body = rows[2:]
                out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr></thead><tbody>")
                for row in body:
                    out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>")
                out.append("</tbody></table>")
            continue
        if line.startswith("- "):
            out.append("<ul>")
            while i < len(lines) and lines[i].strip().startswith("- "):
                out.append(f"<li>{inline(lines[i].strip()[2:])}</li>")
                i += 1
            out.append("</ul>")
            continue
        if line.startswith(">"):
            out.append(f"<blockquote>{inline(line.lstrip('>').strip())}</blockquote>")
            i += 1
            continue
        # paragraph: collect until blank/heading/list/table
        para = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith(("#", "- ", "|", ">", "<!--")):
                break
            para.append(nxt)
            i += 1
        out.append(f"<p>{inline(' '.join(para))}</p>")
    return "\n".join(out)


def build_html(font_size: str = "10pt") -> str:
    text = MANUAL_PATH.read_text(encoding="utf-8")
    pages = split_manual_pages(text)
    sections = []
    for page in sorted(pages):
        body = markdown_to_html(pages[page])
        sections.append(
            f'<section class="page" data-page="{page}"><div class="page-body">{body}</div>'
            f'<div class="page-footer">{page} / {len(pages)} · 摄影光学与曝光计算资料汇编</div></section>'
        )
    css = f"""
    @page {{ size: A4; margin: 0; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: "Microsoft YaHei", "SimSun", serif; color: #111; }}
    .page {{ width: 210mm; height: 297mm; padding: 15mm 17mm 12mm 17mm; page-break-after: always;
             position: relative; overflow: hidden; background: #fff; }}
    .page:last-child {{ page-break-after: auto; }}
    .page-body {{ font-size: {font_size}; line-height: 1.55; }}
    h1 {{ font-size: 20pt; margin: 0 0 8pt; color: #123b5c; }}
    h2 {{ font-size: 15pt; margin: 10pt 0 6pt; color: #123b5c; border-bottom: 1px solid #9bb7cc; padding-bottom: 3pt; }}
    h3 {{ font-size: 12pt; margin: 8pt 0 4pt; color: #1e4f73; }}
    p {{ margin: 4pt 0; text-align: justify; }}
    blockquote {{ margin: 6pt 0; padding: 4pt 8pt; background: #eef4f8; border-left: 3px solid #4a7fa5; font-size: 9pt; }}
    table {{ border-collapse: collapse; width: 100%; margin: 5pt 0; font-size: 8pt; }}
    th, td {{ border: 1px solid #b9c9d6; padding: 2pt 3pt; vertical-align: top; }}
    th {{ background: #e6eff5; }}
    code {{ background: #f2f2f2; padding: 0 2pt; font-family: Consolas, monospace; }}
    ul {{ margin: 3pt 0 3pt 14pt; padding: 0; }}
    li {{ margin: 1pt 0; }}
    .page-footer {{ position: absolute; bottom: 6mm; left: 17mm; right: 17mm; font-size: 8pt;
                    color: #666; border-top: 1px solid #ccc; padding-top: 2pt; text-align: right; }}
    """
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>摄影光学与曝光计算资料汇编</title><style>{css}</style></head>
<body>{''.join(sections)}</body></html>"""


def find_browser() -> str:
    for p in EDGE_PATHS:
        if Path(p).exists():
            return p
    raise FileNotFoundError("未找到 Edge/Chrome，无法打印 PDF；HTML 仍已生成。")


def count_pdf_pages(path: Path) -> int:
    data = path.read_bytes()
    # 简单统计；Edge 生成的 PDF 通常保留 /Type /Page 对象
    return len(re.findall(rb"/Type\s*/Page[^s]", data))


def main() -> int:
    MANUAL_HTML_PATH.write_text(build_html(), encoding="utf-8")
    print(f"HTML: {MANUAL_HTML_PATH}")
    try:
        browser = find_browser()
    except FileNotFoundError as exc:
        print(exc)
        return 0
    cmd = [
        browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
        f"--print-to-pdf={MANUAL_PDF_PATH}", MANUAL_HTML_PATH.as_uri(),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if result.returncode != 0:
        print("PDF 打印失败：", result.returncode, result.stderr[-500:])
        return 1
    pages = count_pdf_pages(MANUAL_PDF_PATH) if MANUAL_PDF_PATH.exists() else 0
    print(f"PDF: {MANUAL_PDF_PATH}（统计页数 {pages}）")
    if pages != 30:
        print("警告：PDF 统计页数与 Markdown 页标记不一致；请检查字体/内容溢出。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
