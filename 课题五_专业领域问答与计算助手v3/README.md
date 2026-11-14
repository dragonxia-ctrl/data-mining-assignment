# 课题五 · 专业领域问答与计算助手

> 版本：V3.0
>
> 领域：摄影光学与曝光计算。
>
> 知识库：30 页《摄影光学与曝光计算资料汇编》+ 32 张公式卡 → Semantica 知识图谱（214 实体、427 关系）。
>
> 核心承诺：**只回答知识库里的内容；数值必须真的算出来；每条结论都能回到页码与原文；知识库没有的必须说“没有”。**

本项目面向摄影光学与曝光计算，把 30 页资料汇编与 32 张公式卡整理成 Semantica 知识图谱，并在其上实现检索、计算、引用、拒答与自校验。所有文档统一为 Markdown，一种内容只保留一份。

## 1. 快速开始

```bash
conda activate sem
python -c "import semantica; print(semantica.__version__)"   # 期望 0.7.0

python tools/validate_data.py     # 数据一致性
python main.py build              # Semantica 建图 + 导出
python main.py demo               # 端到端演示
python -m unittest discover -s tests -v   # 90 个测试

python eval/build_eval_set.py     # 生成 60 题
python eval/run_eval.py           # 完整系统 vs 朴素/检索基线
```

如果默认 `python` 不是 3.12 的 `sem` 环境，请使用：

```bash
C:/Users/joshu/anaconda3/envs/sem/python.exe main.py build
```

详细环境、数据准备、逐条命令与故障排查见 [`docs/复现文档.md`](docs/复现文档.md)。

## 2. 常用命令

```bash
python main.py ask "使用 N=8、t=1/125 s，求 EV100"
python main.py ask "EV_ISO=14、ISO=400、N=8，求快门 t" --trace
python main.py ask "1:1 微距、镜头标称 f/8，有效光圈是多少" --json
python main.py chat                    # 多轮：缺参数后可补充
python main.py solve t --set EV100=12 --set N=8
python main.py calc dof_total --set f=50 --set N=8 --set c=0.03 --set s=3000 --output-unit cm
python main.py formula hyperfocal
python main.py list
python main.py stats
python main.py provenance ev100
python main.py graph-path hyperfocal dof_total
python main.py batch eval/questions.jsonl --output logs/batch_results.jsonl --retries 2
```

## 3. 结果摘要

| 指标 | 完整系统 | 朴素基线 | 检索基线 | LLM closed-book | LLM RAG |
|---|---:|---:|---:|---:|---:|
| 综合平均分 | **1.0000** | 0.1400 | 0.2100 | 0.3333 | 0.7021 |
| 严格正确率 | **100.0%** | 11.7% | 1.7% | 5.0% | 55.0% |
| 出处页码准确率 | **100.0%** | 15.0% | 83.3% | 15.0% | 85.0% |
| 知识库外拒答 | **100.0%** | 83.3% | 16.7% | 16.7% | 83.3% |

### 3.1 完整系统 / 朴素基线 / 检索基线

| 名称 | 一句话解释 | 具体做法 | 60 题均分 |
|---|---|---|---:|
| **完整系统** | 项目真正交付的助手 | 检索公式 → 代入数值计算/跨公式求解 → 单位与适用条件校验 → 给页码和原文 → 自校验 → 知识库外拒答 | **1.0000** |
| **朴素基线** | 故意做得很弱的对照组 | 只用关键词选公式；把题目里的数字按出现顺序硬填给参数；缺参数就填 1；不换算单位、不校验条件、不拒答、不给页码 | 0.1400 |
| **检索基线** | 只“找公式”、不“算”的对照组 | 只返回最匹配的公式 id 和页码，不给出数值结果 | 0.2100 |

简单说：

- **完整系统**：既会找公式，也会算、会校验、会引用、会拒答。
- **朴素基线**：只会关键词找公式和硬填数字，用来证明“没有单位/条件/拒答/页码”会大量失败。
- **检索基线**：只会找公式和页码，用来证明“检索对了”不等于“算对了”。

三条结果对比说明：本项目的提升主要来自**确定性计算、单位/条件校验、出处校验和拒答**，而不只是检索。

- 60 题：15 数值 + 8 链式 + 7 单位 + 5 缺参 + 5 非法 + 5 公式 + 4 概念 + 3 范围外 + 3 相邻 + 3 对抗 + 2 多轮。
- 完整系统 60/60 满分；逐题得分、耗时、自校验与基线失败案例见 [`docs/实验评测记录.md`](docs/实验评测记录.md)。
- 主评测数字由 `eval/run_eval.py` 实际运行生成；LLM 基线为可选的 DeepSeek `deepseek-flash[1m]` 独立运行（closed-book / RAG 同题集），原始回答在 `eval/llm_raw/`；配置 `LLM_*` 后可运行 `eval/run_llm_baseline.py` 重跑。

## 4. 目录

```text
课题五_专业领域问答与计算助手v3/
├── README.md                  # 本文件：总览、快速开始、文件来源说明
├── main.py                    # CLI 入口
├── requirements.txt           # 直接依赖
├── .env.example               # 可选 LLM 基线配置模板（不含真实密钥）
├── src/                       # 原始代码
│   ├── config.py              # 路径、领域常量、阈值
│   ├── units.py               # 单位/量纲/规范单位
│   ├── calc.py                # AST 安全求值、范围/条件、派生变量
│   ├── parser.py              # 目标/意图/数值/单位/多轮上下文
│   ├── retrieval.py           # 别名 + BM25 + 字符 TF-IDF + 图扩展
│   ├── solver.py              # 跨公式链式 + 单变量数值反解
│   ├── render.py              # 统一回答格式
│   ├── verify.py              # 重算/页码/引文/结构自校验
│   ├── services.py            # 业务编排：检索→计算/求解→追问/拒答→渲染→校验
│   ├── agent.py               # 8 个工具、规则规划、重试、轨迹、Semantica 决策记录
│   ├── batch.py               # 逐条隔离、重试、可恢复批量
│   ├── session.py             # 多轮追问
│   ├── semantica_kb.py        # Semantica 建图/查询/分析/溯源/导出
│   ├── extract.py             # 公式卡 → 图实体/关系；手册分页
│   ├── store.py               # 作答/轨迹/状态日志
│   ├── jsonutil.py            # JSON 序列化工具
│   ├── pipeline.py            # 构建入口
│   └── llm.py                 # 可选 LLM 基线客户端（不参与主系统）
├── data/
│   ├── raw/                   # 原始资料
│   │   ├── formulas.json      # 32 张公式卡
│   │   ├── sources.json       # 24 条来源元数据
│   │   └── library/摄影光学与曝光计算资料汇编.md   # 30 页正文
│   └── knowledge/             # Semantica 构建产物（程序生成）
├── eval/                      # 60 题评测
│   ├── expected.py            # 独立参考实现
│   ├── build_eval_set.py      # 生成 60 题
│   ├── run_eval.py            # 主评测 + 对比基线 + 生成实验记录
│   ├── run_llm_baseline.py    # 可选 LLM 基线
│   ├── questions.jsonl        # 60 题（程序生成）
│   ├── results.json           # 逐题结果（程序生成）
│   ├── per_question.csv       # 逐题分数表（程序生成）
│   └── llm_results.json / llm_raw/   # 可选 LLM 基线产物
├── tests/                     # 90 个 unittest
├── tools/validate_data.py     # 数据一致性校验
├── docs/
│   ├── 设计文档.md            # 需求、架构、模块、数据、接口、错误处理、测试设计
│   ├── 期末报告.md            # 问题背景、实验设计、结果分析与结论
│   ├── 复现文档.md            # 环境、数据、构建、运行、评测
│   └── 实验评测记录.md        # 60 题逐题得分/耗时/基线（程序生成）
└── logs/                      # 运行日志（程序生成）
```

## 5. 文件来源说明（原始 vs 程序生成）

### 5.1 原始文件（人工编写/整理）

| 路径 | 说明 |
|---|---|
| `README.md` | 本说明 |
| `main.py`、`src/*.py`（20 个） | 系统源码 |
| `tests/*.py`（9 个） | 单元测试 |
| `eval/expected.py` | 独立参考实现（期望值） |
| `eval/build_eval_set.py` | 60 题生成脚本 |
| `eval/run_eval.py` | 主评测脚本 |
| `eval/run_llm_baseline.py` | 可选 LLM 基线脚本 |
| `tools/validate_data.py` | 数据校验脚本 |
| `data/raw/formulas.json` | 32 张公式卡（人工整理的知识源） |
| `data/raw/sources.json` | 24 条来源元数据 |
| `data/raw/library/摄影光学与曝光计算资料汇编.md` | 30 页正文知识源 |
| `docs/设计文档.md` | 设计文档 |
| `docs/期末报告.md` | 期末报告 |
| `docs/复现文档.md` | 复现文档 |
| `requirements.txt`、`.env.example`、`.gitignore` | 依赖与环境模板 |

### 5.2 程序生成（运行命令后产生）

| 路径 | 生成命令 | 说明 |
|---|---|---|
| `data/knowledge/kg.json` | `python main.py build` | Semantica 规范图谱 |
| `data/knowledge/kg.ttl` | `python main.py build` | RDF/Turtle 导出 |
| `data/knowledge/context_graph.json` | `python main.py build` | ContextGraph 持久化 |
| `data/knowledge/provenance.db` | `python main.py build` | 实体/关系血链（SQLite） |
| `data/knowledge/chunks.jsonl` | `python main.py build` | 57 个分块（页码/章节/来源） |
| `data/knowledge/build_report.json` | `python main.py build` | 建图、校验、中心性、社区、溯源统计 |
| `eval/questions.jsonl` | `python eval/build_eval_set.py` | 60 题及期望字段 |
| `eval/results.json` | `python eval/run_eval.py` | 逐题记录、汇总、失败案例 |
| `eval/per_question.csv` | `python eval/run_eval.py` | 60 题逐题分数 |
| `docs/实验评测记录.md` | `python eval/run_eval.py` | 可提交的实验评测记录 |
| `logs/demo_output.txt` | `python main.py demo` | 端到端演示全文 |
| `logs/agent_trace.jsonl` | `demo/ask/chat/batch` | Agent 每步工具轨迹 + 决策 ID |
| `logs/answers.jsonl`、`logs/state.json` | `ask/chat/demo` | 作答记录与状态快照 |
| `logs/eval_console.txt` | `python eval/run_eval.py` | 评测控制台摘要 |
| `logs/unittest.txt` | `python -m unittest ... > logs/unittest.txt` | 测试日志 |
| `logs/batch_results.jsonl` | `python main.py batch ...` | 批量逐条结果（可选） |
| `eval/llm_results.json`、`eval/llm_raw/*.jsonl`、`logs/llm_calls.jsonl` | `python eval/run_llm_baseline.py` | 可选 LLM 基线原始回答与调用日志 |

说明：

- `data/knowledge/`、`eval/questions.jsonl`、`eval/results.json`、`docs/实验评测记录.md`、`logs/` 已随项目保留一份，便于直接查看；删除后按上表命令可完整重建。
- `eval/llm_results.json` 与 `eval/llm_raw/` 使用同一套 60 题，由可选基线脚本实际调用 DeepSeek 得到；原始回答保留供复核，配置 `LLM_*` 后可重跑。
- `__pycache__/`、`*.pyc` 为解释器缓存，不属于提交内容。

### 5.3 相同内容只保留一份

| 内容 | 唯一位置 |
|---|---|
| 需求、架构、模块契约、数据 schema、接口、错误码、测试设计 | `docs/设计文档.md` |
| 问题背景、实验设计、结果分析、讨论、结论 | `docs/期末报告.md` |
| 环境安装、数据准备、构建、运行、评测命令 | `docs/复现文档.md` |
| 60 题逐题得分、平均分、耗时、基线对比 | `docs/实验评测记录.md` |
| 项目总览、快速开始、文件来源 | `README.md` |


## 6. 设计范围

本项目聚焦“知识库内的可信问答与计算”，范围如下：

- **知识范围**：只覆盖 30 页汇编、32 张公式卡与 8 个类别；范围外问题一律拒答。
- **文档范围**：`设计文档.md` 写设计；`期末报告.md` 写背景/实验/分析；`复现文档.md` 写环境与命令；`实验评测记录.md` 由评测脚本生成。文档统一 Markdown，一种内容只保留一份。
- **评测范围**：60 题主评测 + 朴素/检索/可选 LLM 基线；不包含检索指标、消融、鲁棒性、挑战集等额外评测。
- **工具范围**：只保留 `tools/validate_data.py`；不包含 Word/PDF/图表/清单生成器。
- **知识导出**：保留 `kg.json`、`kg.ttl`、`context_graph.json`、`provenance.db`、`chunks.jsonl`、`build_report.json` 六个文件。
- **Agent 工具**：检索、公式详情、计算、求解、列表、变量解释、原文检索、图路径 8 个工具；不包含公式对比、独立校验、统计工具与 LLM 规划器。
- **批量运行**：逐条隔离、重试、可恢复；不启用线程池并发。
- **LLM 边界**：LLM 只用于可选评测基线，不参与主系统的数值、页码或拒答。

## 7. 数据与许可

- 中文正文、公式卡、代码由项目组编写；上游短引文来自 Wikipedia 英文条目，按 **CC BY-SA 4.0** 署名，修订号、访问日期与链接见 `data/raw/sources.json` 和资料汇编第 30 页。
- 参考资料背景：ISO 2720:1974、ISO 12232:2019、ISO 517:2008（未直接复制原文）。
- 公式采用薄透镜/近轴近似；实际镜头/器材可能有差异。本项目用于课程作业与教学演示，不替代厂商说明书或专业测量服务。
- 代码采用 MIT；文档与汇编文字采用 CC BY-SA 4.0。

## 8. 文档索引

- [`docs/设计文档.md`](docs/设计文档.md)：设计目标、需求追踪、总体架构、模块设计、数据设计、接口、错误处理与安全、测试设计、设计取舍。
- [`docs/期末报告.md`](docs/期末报告.md)：问题背景、领域与数据、系统设计概览、实验设计、结果分析、讨论、结论。
- [`docs/复现文档.md`](docs/复现文档.md)：环境与依赖、数据准备、构建、运行、测试、评测、批量、故障排查。
- [`docs/实验评测记录.md`](docs/实验评测记录.md)：60 题逐题得分、平均分、耗时、自校验、基线对比（程序生成）。
