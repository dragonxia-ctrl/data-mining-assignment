# 课题一：期末复习助手（Semantica 知识图谱）

以《数据结构》期末复习为场景，把分散的讲义、教学大纲和往年题整理成可查询、可溯源、可出题的复习助手。项目**真实调用本机安装的 Semantica 0.7.0** 完成文件摄入、切块、建图、图查询、中心性分析、审计决策和溯源导出；中文概念/关系由项目内的规则抽取器生成。

> **合成数据声明**：`data/raw/` 下的 5 讲讲义、复习大纲和往年题均为本项目编写的**合成教学资料**，不对应任何真实学校、真实课程或真实考试。评测是基于这批合成数据的示例评测，数字只用于说明系统行为，不代表真实教学效果。项目不联网、不调用外部大模型、不使用任何真实个人信息。

## 1. 环境与运行

本机环境：Windows 11 + Conda 环境 `sem`（Python 3.12）+ `semantica==0.7.0`。无需联网，也无需重新安装依赖。

```powershell
conda activate sem
cd "C:/Users/joshu/workspace/数据挖掘大作业/课题一_期末复习助手"

# 1) 重建 Semantica 知识图谱（会清空 data/knowledge 后重建）
python main.py build

# 2) 端到端演示：建图 → 提纲 → 出题 → 提交 → 错题本 → 定位问答 + 溯源
python main.py demo

# 3) 单元测试（unittest，不是 pytest）
python -m unittest discover -s tests -v

# 4) 确定性生成 60 道评测题
python eval/build_eval_set.py

# 5) 完整系统 vs 三个基线，输出 results.json 与 report.md
python eval/run_eval.py
```

如果系统里的默认 `python` 指向 Python 3.14，请显式使用：

```powershell
C:/Users/joshu/anaconda3/envs/sem/python.exe main.py build
```

### 其他命令

```powershell
python main.py outline                         # 按讲次复习提纲
python main.py quiz --n 10 --show-answers      # 填空/选择/简答，含答案、解析、出处
python main.py quiz --n 10 --json              # 机器可读
python main.py answer --qid Q042-01 --answer 栈 # 提交一道 quiz 题并判分
python main.py wrongbook                       # 错题本：错误次数 + 最近一次错误
python main.py ask "栈在哪一讲"                 # 定位问答，必须带出处
python main.py ask "学习深度优先搜索之前需要掌握什么"
python main.py stats                           # 图规模、中心性 Top10、重点 Top10
python main.py provenance 栈                   # ProvenanceManager 溯源链
python main.py batch --input eval/questions.jsonl --output logs/batch_output.json
```

`demo` 会先清空 SQLite 中的作答/错题业务状态（不触碰 Semantica 图），以保证演示结果可重复；完整演示文本保存在 `logs/demo_output.txt`。

## 2. Semantica 在哪里被真实使用

核心封装在 `src/semantica_kb.py`，类名为 `SemanticaKB`。不是把 JSON 当作“图”自娱自乐：

| 阶段 | Semantica 类/方法 | 项目中的用途 |
|---|---|---|
| 摄入与切块 | `FileIngestor.ingest_file`、`TextSplitter(method="recursive", chunk_size=600, chunk_overlap=60)` | 读取 7 个 Markdown 文件，按讲义小节切块，保存 36 个 chunk |
| 建图 | `GraphBuilder(merge_entities=True, enable_temporal=True, entity_resolution={"similarity_threshold": 0.85}).build(...)` | 节点 33、边 151；实体合并与时序信息开启 |
| 图查询 | `ContextGraph.add_nodes/add_edges/find_nodes/get_neighbors` | 概念定位、邻居扩展、选择题干扰项来源、图扩展检索 |
| 图分析 | `CentralityCalculator.calculate_degree_centrality`、`GraphAnalyzer.analyze_graph` | 度中心性用于重点排序的 0.3 权重；报告密度/平均度 |
| 溯源 | `ProvenanceManager.track_entity/get_lineage` | 每次实体出现都记录来源文档、位置、原文，支持 `provenance <实体>` |
| 审计 | `ContextGraph.record_decision` | 每次 Agent.run 写一条决策记录到 `context_graph.json` |
| 导出 | `JSONExporter`、`RDFExporter`、`GraphExporter` | `kg.json`、`kg.ttl`、`kg.graphml`，另有 `context_graph.json`、`provenance.db` |

中文抽取**不伪装成 Semantica 的英文 NER**：`src/extract.py` 用别名词表和中文句式规则抽概念、定义、包含、先修和同章共现关系；每个实体带 `metadata.source/page/section/quote`，每条关系带证据。Semantica 负责图基础设施、查询、分析、溯源和导出。

构建后的实测规模（2026-10-27 本机执行 `python main.py build`）：

- 7 个文档 / 5 讲 / 36 节 / 596 次概念提及；
- 33 个实体（32 个核心概念 + 1 门先修课程）、151 条关系；
- 图密度 0.2386，平均度 7.6364；
- 度中心性 Top5：时间复杂度 0.6250、遍历 0.5312、树 0.4375、图 0.4375、链表 0.3750。

## 3. 功能与规则

- **重点排序**：`score = 0.4 × 提及频率 + 0.3 × Semantica 度中心性 + 0.3 × 往年题命中`，输出每一分项贡献；权重定义在 `src/config.py`。
- **复习提纲**：按 5 讲组织概念，标注本讲提及次数、综合重点分、小节和原文。
- **出题**：填空（原文挖空）、选择（原文正确项 + 图邻居/其他概念干扰项）、简答（定义或图关系）。每题都有答案、解析、`source/page/section/quote`，不使用虚构出处。
- **判分**：选择题按字母/正确项文本；填空按别名归一化匹配；简答按核心概念命中 + 二元词重合度。错题本记录错误次数和最近一次错误。
- **概念定位问答**：`ask`/`locate_concept` 用别名识别 + Semantica 图节点 + ProvenanceManager；找不到可核验出处时统一返回“资料中没有找到相关知识点。”，不拼接看似合理的假来源。
- **Agent**：`src/agent.py` 实现 `Tool`、`ToolRegistry`、`Agent`，注册 8 个工具（`ingest/search/get_outline/generate_quiz/submit_answer/get_wrongbook/locate_concept/explain_importance`）；最多 6 步，异常被工具层捕获，每次 run 写 `logs/agent_trace.jsonl` 并调用 `kb.record_decision(...)`。
- **SQLite 边界**：`src/store.py` 只保存 `attempts` 和 `wrongbook`，不保存知识图谱，不替代 Semantica。

## 4. 目录结构

```text
课题一_期末复习助手/
├── main.py                     # 命令行入口
├── requirements.txt
├── README.md
├── 设计文档.docx               # 由 docs/设计文档.md 生成
├── data/
│   ├── raw/                    # 5 讲合成讲义 + 大纲 + 往年题
│   ├── aliases.json            # 33 个概念及别名
│   ├── knowledge/              # kg.json / kg.ttl / kg.graphml / context_graph.json / provenance.db
│   └── review_state.db         # SQLite 业务状态（运行时生成）
├── src/
│   ├── config.py
│   ├── extract.py              # 中文规则抽取
│   ├── semantica_kb.py         # Semantica 封装
│   ├── store.py                # SQLite 业务状态
│   ├── services.py             # 重点/提纲/出题/判分/定位
│   ├── agent.py                # Tool / ToolRegistry / Agent
│   └── cli.py
├── tests/                      # unittest，至少 15 个测试方法
├── eval/
│   ├── seed_questions.jsonl    # 20 道种子题
│   ├── build_eval_set.py       # 确定性扩展为 60 题
│   ├── questions.jsonl         # 生成结果
│   ├── run_eval.py
│   ├── results.json
│   └── report.md
├── docs/
│   ├── 设计文档.md
│   ├── architecture.png
│   ├── semantica_pipeline.png
│   ├── architecture_spec.json
│   └── semantica_pipeline_spec.json
└── logs/
    ├── demo_output.txt
    ├── agent_trace.jsonl
    ├── unittest_output.txt
    └── batch_output.json
```

## 5. 评测

`eval/seed_questions.jsonl` 有 20 道人工种子题，覆盖定位、定义、先修、重点解释、多概念约束、别名、拒答和无效输入；`build_eval_set.py` 用固定前缀**确定性扩展为 60 题**（无随机数）。`run_eval.py` 对比：

1. 完整系统（Semantica 图 + 出处 + 重点排序）；
2. 关键词检索基线（纯段落匹配，不建图）；
3. 无图扩展基线（BM25，`expand=False`）；
4. 无溯源基线（保留答案，去掉 sources）。

评分公式：`score = 0.6 × 答案关键词覆盖率 + 0.4 × 出处正确`，`score ≥ 0.8` 计为准确。实际数字见 `eval/report.md` 与 `eval/results.json`；设计文档引用的是本机实际运行结果。

## 6. 已知限制

- 语料全部是合成数据，规模小（33 实体/151 边），评测只能说明工程链路，不代表真实课程效果。
- 中文抽取依赖别名词表和句式，覆盖不到词表外的新概念；同义表达和跨段关系可能漏抽。
- 简答题判分是概念命中 + 二元词重合度的规则分数，不等价于人工语义评分。
- `FileIngestor` 对 `.md` 会提示“不支持的文件类型”，项目保留其文本读取并做了 UTF-8 回退；这不是伪造摄入，告警会在构建摘要中记录。
- 没有调用大模型，不能回答资料之外的开放问题；这是“不编造出处”的代价。
