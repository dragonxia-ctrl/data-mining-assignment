# 课题四 群组信息整理助手

校园二手交易、招聘、活动、拼单群聊的信息整理助手。项目把中文群聊消息整理成可查询的物品/岗位/活动条目，识别“已出 / 已定 / 已招满 / 已结束”等状态，并提供带来源证据的搜索、详情、统计和消息草稿。知识层**真实使用本机 Semantica 0.7.0**：`GraphBuilder` 建图、`ContextGraph` 图查询、`DuplicateDetector` + `EntityMerger` 去重、`ProvenanceManager` 溯源。

> 数据说明：`data/raw/` 中的群聊、昵称、电话、微信、QQ 全部为**合成示例**，不包含任何真实个人信息。手机号/微信号/QQ/邮箱/`@昵称` 默认脱敏，SQLite 只保存脱敏文本和“用户A/B…”别名。

## 1. 环境

```bash
conda activate sem
python --version          # 3.12
python -c "import semantica; print(semantica.__version__)"   # 0.7.0
```

不要使用默认 Python 3.14，它无法导入 Semantica。依赖见 `requirements.txt`。

## 2. 快速开始

在项目根目录（本 README 所在目录）执行：

```bash
# 1) 清空并全量构建：脱敏 -> SQLite -> 状态匹配 -> Semantica 去重/建图 -> 导出
python main.py build

# 2) 端到端演示（同时保存 logs/demo_output.txt）
python main.py demo

# 3) 运行全部单元/集成测试（标准库 unittest，57 个测试方法）
python -m unittest discover -s tests -v

# 4) 生成 18 个种子问题扩展到 60 条，并与基线对比评测
python eval/build_eval_set.py
python eval/run_eval.py
```

`build` 成功后，`data/knowledge/` 生成 5 个核心知识文件：

| 文件 | 内容 |
|---|---|
| `kg.json` | GraphBuilder 知识图谱（230 实体 / 343 关系） |
| `context_graph.json` | ContextGraph 图结构与 `record_decision` 审计记录 |
| `provenance.db` | ProvenanceManager 溯源链 |
| `chunks.jsonl` | FileIngestor + TextSplitter 的脱敏文本块 |
| `build_report.json` | 构建/去重/图算法报告 |

其余导出：`kg.ttl`、`kg.graphml`、`kg_export.json`，以及 `data/processed/exports/items.csv`、`items.md`。

## 3. CLI

```bash
python main.py build
python main.py demo
python main.py ask "有没有人出自行车？"
python main.py list --category 二手书 --max-price 20
python main.py search "有没有人出自行车"
python main.py search "高数上" --include-sold
python main.py detail "高等数学上册 同济第7版（用户A）"
python main.py draft "自行车（用户K）" --kind inquiry
python main.py draft "开源技术分享会（用户H）" --kind signup
python main.py stats
python main.py provenance "高等数学上册 同济第7版（用户A）"
python main.py ingest data/raw/chat_2026_09_jobs.txt
python main.py batch --dir data/raw
```

说明：

- `list` / `search` 默认只返回 **available**（在售/在招/报名中/拼单中），已出、已定、已招满、已结束默认不展示。用 `--include-sold` 或 `list --status 已出` 查看下架条目。
- `ingest` / `batch` 幂等：同一 `(timestamp, sender_hash, text_hash)` 不会重复入库。
- `ask` 是规则路由 Agent，能调用 `search_items` / `list_items` / `item_detail` / `draft_message` / `stats` 等工具。

## 4. Semantica 用在哪里

| 阶段 | Semantica 类 | 项目代码 | 作用 |
|---|---|---|---|
| 摄入切块 | `FileIngestor`, `TextSplitter` | `src/semantica_kb.py::ingest_file/ingest_text` | 只读取 `data/processed/masked/*.txt` 脱敏语料 |
| 同卖家去重 | `DuplicateDetector`, `EntityMerger` | `src/semantica_kb.py::dedupe_seller_listings` | 按卖家分桶找候选，领域校验后 `merge_entity_group(..., strategy="keep_most_complete")` |
| 建图分析 | `GraphBuilder`, `CentralityCalculator`, `GraphAnalyzer` | `src/semantica_kb.py::build/analyze` | `merge_entities=True`、`entity_resolution_strategy="exact"`；输出度中心性 |
| 查询溯源导出 | `ContextGraph`, `ProvenanceManager`, `JSONExporter`, `RDFExporter`, `GraphExporter` | `search_items`, `neighbors`, `provenance`, `record_decision`, `export_all` | 图邻居扩展、状态节点读取、来源链、JSON/TTL/GraphML 导出 |

中文实体不要依赖 Semantica 内置 NER：本项目用 `src/extract.py` 的领域词表、别名表、价格/成色/状态规则完成中文抽取，再转成 Semantica 兼容的 `entities` / `relationships`。这也满足课题要求的“为什么中文抽取要外挂”。

### 图 schema

- 实体：`Item`、`Seller`、`Message`、`Category`、`Status`
- 关系：`POSTED_BY`、`MENTIONED_IN`、`HAS_STATUS`、`IN_CATEGORY`、`SIMILAR_TO`
- 物品名称带卖家别名（如 `高等数学上册 同济第7版（用户A）`），避免 GraphBuilder 将不同卖家的同款书合并；同款书之间用 `SIMILAR_TO` 连接。
- 当前构建：55 条 listing → 35 个条目；`DuplicateDetector` 候选 26 对，领域校验确认 26 对，`EntityMerger` 合并 15 组、消除 20 条重复；图 230 实体 / 343 关系。

## 5. 真实评测结果（合成数据）

60 条问题 = 18 个种子问法 × 同义扩展。完整系统 vs 正则基线（不去重、不识别状态、不使用 Semantica 图）：

| 指标 | 完整系统 | 正则基线 |
|---|---:|---:|
| 平均得分 | 1.0000 | 0.4298 |
| 准确率（score≥0.8） | 100.0% | 10.0% |
| P50 延迟 | 0.388 ms | 0.026 ms |
| P95 延迟 | 7.137 ms | 0.167 ms |
| 重复条目率 | 0.0% | 36.36% |
| 状态准确率（35 条目） | 100.0% (35/35) | 54.29% (19/35) |

以上是 `eval/results.json` / `eval/report.md` 的实际输出。完整系统在受控合成题上满分，不代表开放世界泛化能力；基线与完整系统的差异主要来自去重、状态传播、图查询和溯源。详见 `eval/report.md`。

## 6. 测试结果

```text
Ran 57 tests in 18.523s
OK
```

覆盖：聊天格式解析、脱敏、别名规范化、状态规则、SQLite 幂等、同卖家去重、不同卖家不合并、状态匹配与待确认、筛选、搜索、草稿、统计、CSV/Markdown 导出、Semantica 图/邻居/溯源、Agent 工具与异常捕获、流水线幂等。完整输出见 `logs/unittest.txt`。

## 7. 目录结构

```text
课题四_群组信息整理助手/
├── README.md
├── requirements.txt
├── .env.example
├── main.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── extract.py          # 中文解析/别名/字段/状态/脱敏
│   ├── semantica_kb.py     # Semantica 知识层
│   ├── services.py         # 状态匹配/筛选/搜索/草稿/统计/导出
│   ├── store.py            # SQLite 消息、状态事件、待确认队列
│   ├── pipeline.py         # 全量/增量构建流水线
│   ├── agent.py            # Tool/ToolRegistry/Agent
│   └── cli.py
├── data/
│   ├── raw/                # 3 个合成群聊文件，共 161 条消息
│   ├── processed/          # 脱敏语料、SQLite、导出
│   └── knowledge/          # Semantica 5 个核心知识文件 + 3 个导出
├── eval/
│   ├── seed_questions.jsonl
│   ├── build_eval_set.py
│   ├── questions.jsonl
│   ├── run_eval.py
│   ├── status_gold.json
│   ├── results.json
│   └── report.md
├── tests/                  # 57 个 unittest 测试方法
├── docs/
│   ├── 设计文档.md
│   ├── architecture.png
│   ├── semantica_pipeline.png
│   └── *.json
├── 设计文档.docx
└── logs/                   # demo_output.txt, unittest.txt, agent_trace.jsonl 等
```

## 8. 隐私与合规

- 所有原始数据均为合成；不采集、不接入真实群聊。
- 默认脱敏：手机号保留前三后四，微信/QQ/邮箱打码，`@昵称` 映射到“用户X”；SQLite 中不保存原始昵称列。
- 昵称哈希加盐（`GROUP_CHAT_SALT`），别名按首次出现顺序稳定分配；同一昵称跨文件映射一致。
- 原始群聊只读，不修改；`data/processed/masked/` 是 Semantica 实际摄入的脱敏副本。
- 本项目为课程作业，不构成生产级隐私、权限或审计方案。

## 9. 已知局限

1. 合成数据只有 161 条消息、35 个条目，评测 100% 只说明在本数据与题集上正确，不能外推到真实校园群。
2. 中文抽取基于规则/词表，未覆盖未登录物品、复杂口语、方言和错别字；新增品类需扩展 `src/extract.py` 词表。
3. 状态匹配采用“物品名/同卖家/最近在售”的保守策略；多个候选间隔小于 30 分钟时进入待确认队列而不是自动下架。
4. 群聊接入、图片/文件消息、权限隔离、人工确认界面未实现。
5. SQLite 未加密；虽然只存脱敏文本，生产部署仍需磁盘加密和访问控制。
6. 评测延迟只包含查询阶段，不包含建图和初始加载；基线为教学对照，不是工业最优基线。

## 10. 设计文档

- `docs/设计文档.md`：完整设计说明（含 Semantica 集成、图 schema、算法、Agent、评测、风险）。
- `docs/architecture.png`：分层架构图。
- `docs/semantica_pipeline.png`：Semantica 四阶段流水线图。
- `设计文档.docx`：由 `_build/build_docx.py` 生成，可用 `pandoc 设计文档.docx -t plain` 验证可读。
