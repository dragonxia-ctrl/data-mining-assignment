# 数据挖掘大作业 · 五课题设计与代码（Semantica 版）

本目录包含课程 PPT《数据挖掘大作业选题-Semantica》中课题的完整设计与可运行代码。每个课题独立成目录，均包含：

- `设计文档.docx`：可提交的 Word 设计文档（封面、目录、Semantica 集成设计、架构图、算法、评测与真实结果）。
- `main.py` + `src/`：Python 项目，**真实使用 Semantica**（GraphBuilder / ContextGraph / ProvenanceManager / 导出器）。
- `data/raw/`：合成示例数据；`data/knowledge/`：Semantica 构建出的 `kg.json`、`kg.ttl`、`kg.graphml`、`context_graph.json`、`provenance.db`。
- `eval/`：60 题评测集、完整系统与基线对比、逐题结果与报告。
- `tests/`：标准库 `unittest` 测试。
- `README.md`：5 分钟上手、命令、Semantica 使用说明。
- `.env.example`：可选 LLM 配置模板（不含真实密钥）。

## 目录

| 目录 | 课题 | 一句话说明 |
|---|---|---|
| [`00_五课题分析与Semantica选型.docx`](00_五课题分析与Semantica选型.docx) | 总览 | 五课题多维度对比、Semantica 模块使用矩阵与选型建议 |
| [`课题五_专业领域问答与计算助手/`](课题五_专业领域问答与计算助手/) | 课题五 | 摄影公式 → 公式/变量/条件图、检索、计算、引用、拒答 |

## 环境

本项目必须使用本机已安装 Semantica 的 conda 环境 `sem`（Python 3.12 + Semantica 0.7.0）：

```bash
conda activate sem
python -c "import semantica; print(semantica.__version__)"
```

默认 Python 3.14 环境没有 Semantica，不能运行本项目。测试使用标准库 `unittest`，不依赖 pytest。

## 快速运行（任一课题）

```bash
conda activate sem
cd 课题一_期末复习助手
python main.py build          # 用 Semantica 重建知识图谱
python main.py demo           # 端到端演示（含图规模/中心性/溯源）
python -m unittest discover -s tests -v
python eval/build_eval_set.py # 生成 60 题
python eval/run_eval.py       # 完整系统 vs 基线
```

各课题的具体命令见其 `README.md`。

## Semantica 使用方式

五个项目共享同一套集成模式：

1. **读进来**：`semantica.ingest.FileIngestor` 读取原始文件，`semantica.split.TextSplitter` 切块。
2. **提炼**：领域中文规则抽取器输出 Semantica 兼容的 `entities` / `relationships`。Semantica 内置 NER 对中文支持有限，PPT 第 2 页也明确允许“自己写一个抽取方式接上去”。
3. **连成网**：`semantica.kg.GraphBuilder(merge_entities=True)` 构建知识图谱；`CentralityCalculator`/`GraphAnalyzer` 做图分析。
4. **用起来**：`semantica.context.ContextGraph` 做邻居/条件/状态查询，`ProvenanceManager` 记录来源血链，`JSONExporter`/`RDFExporter`/`GraphExporter` 导出；Agent 每次工具调用通过 `ContextGraph.record_decision` 写审计记录。

每个项目的 `src/semantica_kb.py` 是这一层的实现，`README.md` 与设计文档中均有“Semantica 集成设计”专章。

## 说明

- 所有示例数据均为**合成数据**，不代表真实课程、学校、商家或个人信息。
- 评测结果为合成数据上的流程验证结果，不作为真实场景效果承诺。
- LLM 为可选增强，通过 `.env.example` 中的 `LLM_*` 配置；未配置时全部走规则/检索，项目仍可完整运行。

## 版本说明

- v1，最初版，相对简单
- v2，最复杂版，文档有不同格式的重复，实现也是最全面，有的功能没有必要
- v3，v2的精简版，去掉重复文档，并对不必要的功能进行了精简
- v4，对v3进行修改，文档去掉AI生成的迹象，对代码进行整理和精简，去掉从来未使用的变量和函数
- v5，改进尽可能使用semantica内置功能，少手动编程造轮子，比如 _BM25、_CharTfidf等不需要再实现
- v6，在v5基础上为全部代码补充易懂中文注释；`.env` 改用 python-dotenv 自动加载且 `.env` 优先，运行 LLM 基线无需手动设置环境变量；通用小工具尽量改用成熟库（numpy/math/graphlib/ast/dict）

