# AI 使用说明（按课程 PPT 要求披露）

课程 PPT 明确要求：如使用参考项目、外部代码或 AI 工具，应在报告中明确说明使用方式与修改内容。本文档如实说明。

## 1. 使用了什么 AI 工具

- **Claude Code（Claude 模型）**：用于代码骨架、模块拆分、测试草稿、文档草稿、图表脚本与调试建议。
- **DeepSeek `deepseek-flash[1m]`**：仅用于“通用大模型基线”的 60 题 closed-book / RAG 实际调用，以及可选的 Agent 规划器（`--llm`）。不作为最终数值、页码、引文的来源。

## 2. AI 参与了哪些部分

| 部分 | AI 参与方式 | 人工/程序核验 |
|---|---|---|
| 代码骨架 | 模块拆分、接口草稿、部分实现 | 全部代码在本地运行；102 个 unittest 通过 |
| 公式卡/资料 | 结构化草稿、公式说明文字 | 每条公式卡示例由独立参考实现复算；引文在对应页逐字校验 |
| 评测集 | 题目草稿、类别设计 | 期望值由 `eval/expected.py` 独立计算；60 题逐题运行 |
| 文档 | 章节草稿、表格/图注 | 所有数字来自 `eval/*.json` 与 `logs/`；与代码/结果交叉核对 |
| 图表 | matplotlib 脚本 | 数据来自评测结果；配色使用 dataviz 参考调色板 |
| DeepSeek 基线 | 调用 API 获得原始回答 | 原始回答保存 `eval/llm_raw/`；按同一评分脚本计分 |

## 3. AI 没有参与哪些部分

- **没有**让 AI 直接生成最终数值或页码；最终数值来自公式卡 + AST 求值器/求解器，页码/引文来自资料汇编与 Semantica 图谱。
- **没有**让 AI 编造评测结果；所有分数来自本地实际运行，可复现。
- **没有**使用真实用户数据、个人信息或密钥；`.env.example` 不含真实密钥。
- **没有**把 Wikipedia 长文直接复制进项目；短引文按 CC BY-SA 4.0 署名，中文正文重写。

## 4. 如何核验 AI 参与的部分

1. **数据**：`python tools/validate_data.py` 检查 32 张卡的引文、示例、来源、依赖。
2. **代码**：`python -m unittest discover -s tests -v`（102 个测试）。
3. **评测**：`python eval/build_eval_set.py && python eval/run_eval.py`，期望值独立计算。
4. **LLM 基线**：`eval/llm_raw/*.jsonl` 保存原始回答；`eval/llm_results.json` 保存解析与分数，可逐题复核。
5. **图谱**：`data/knowledge/build_report.json` 含 GraphValidator/Centrality/Community/Provenance 统计；`kg.ttl`/`kg.graphml`/CSV 可外部检查。

## 5. 修改内容说明

- 若参考了 Semantica 官方示例/文档，仅使用其公开 API（GraphBuilder/ContextGraph/ProvenanceManager/Exporter 等），未复制其源码。
- 若参考了 Wikipedia 的公式/定义，已在 `data/raw/sources.json` 与资料汇编第 30 页逐条署名（条目、修订号、URL、CC BY-SA 4.0）。
- 若使用了第三方 Python 包，列在 `requirements.txt`，版本固定。
- 本项目代码为课程作业用途，按 MIT 许可；文档按 CC BY-SA 4.0。

## 6. 声明

本项目对 AI 生成内容做了人工审查与程序校验，但仍可能存在疏漏；读者应以 `data/raw/`、`data/knowledge/`、`eval/` 与 `logs/` 中的原始产物为准。若发现公式、页码或结果不一致，请以资料汇编与上游来源为准并提交 issue/修订。
