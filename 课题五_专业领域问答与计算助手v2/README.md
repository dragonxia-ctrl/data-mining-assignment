# 课题五 · 摄影光学与曝光计算助手（改进版）

> 一个“只回答知识库里有的内容、必须真的算出结果、每条结论都能回到页码”的专业领域问答与计算助手。
>
> **32 张公式卡 / 30 页资料汇编 / 214 实体 / 427 关系 / 60 题评测 1.0000（严格 100%）**
>
> 完整系统 vs 通用大模型：DeepSeek closed-book 0.3333，RAG 0.7021，本系统 1.0000。

## 这个项目做了什么

通用大模型能背出“EV = log2(N²/t)”，但很容易在单位、适用条件、缺参数、知识库外拒答和页码引用上出错。本项目把摄影光学与曝光计算拆成一套可核验的流水线：

1. **资料**：30 页中文资料汇编，32 张公式卡，变量/单位/范围/适用条件/例题/页码/上游修订号齐全；短引文来自 Wikipedia（CC BY-SA 4.0），中文正文由项目组重写。
2. **知识图谱**：Semantica `FileIngestor → TextSplitter → GraphBuilder → GraphValidator → ContextGraph → ProvenanceManager → 导出器`；214 实体、427 关系、7 个社区、度中心性/介数/接近/特征向量/PageRank。
3. **检索**：公式别名/变量/关键词 + BM25 + 字符 TF-IDF + ContextGraph 图扩展；Recall@1 0.980、Recall@3 1.000、MRR 0.990。
4. **计算**：AST 白名单安全求值器 + 跨公式前向链式 + 单变量数值反解；单位统一到规范单位，范围/适用条件/除零/多根全部校验。
5. **回答**：统一输出结论、公式、变量、代入、过程、结果、单位、条件、出处页码、原文引文、上游链接、校验徽章。
6. **可信**：每条回答都做重算、页码、引文逐字命中与结构校验；校验不通过时不输出数值/页码，降级为错误或拒答。
7. **Agent**：11 个工具、规则规划、可选 LLM 规划、单工具重试、逐条隔离、可恢复批量、多轮追问、JSONL 轨迹与 Semantica 决策审计。

## 5 分钟上手

```bash
conda activate sem
python -c "import semantica; print(semantica.__version__)"   # 0.7.0

python tools/validate_data.py     # 数据一致性
python main.py build              # 用 Semantica 重建图谱
python main.py demo               # 端到端演示（含图谱/血链/多轮）
python -m unittest discover -s tests -v   # 102 个测试

python eval/build_eval_set.py     # 生成 60 题
python eval/run_eval.py           # 完整系统 vs 朴素/检索基线
python eval/run_retrieval_eval.py # 检索指标
python eval/run_ablation.py       # 消融
python eval/build_challenge_set.py && python eval/run_challenge.py  # 24 题挑战集
python eval/run_robustness.py     # 等价改写鲁棒性
python eval/run_llm_baseline.py   # 可选：通用大模型基线（需配置 LLM_*）
```

如果默认 `python` 是 3.14 且没有 Semantica，请显式使用：

```bash
C:/Users/joshu/anaconda3/envs/sem/python.exe main.py build
```

## 常用命令

```bash
python main.py ask "使用 N=8、t=1/125 s，求 EV100"
python main.py ask "EV_ISO=14、ISO=400、N=8，求 t" --trace
python main.py ask "1:1 微距、镜头标称 f/8，有效光圈是多少" --json
python main.py chat                    # 多轮：缺参数后可补充
python main.py solve t --set EV100=12 --set N=8
python main.py calc dof_total --set f=50 --set N=8 --set c=0.03 --set s=3000
python main.py formula hyperfocal
python main.py list
python main.py stats
python main.py provenance ev100
python main.py graph-path hyperfocal dof_total
python main.py batch eval/questions.jsonl --output logs/batch_results.jsonl --workers 2
```

## 结果摘要

| 指标 | 完整系统 | 朴素基线 | 检索基线 | LLM closed-book | LLM RAG |
|---|---:|---:|---:|---:|---:|
| 综合平均分 | **1.0000** | 0.1400 | 0.2100 | 0.3333 | 0.7021 |
| 严格正确率 | **100.0%** | 11.7% | 1.7% | 5.0% | 55.0% |
| 数值准确率 | **100.0%** | 0.0% | 0.0% | 56.3% | 71.9% |
| 出处页码准确率 | **100.0%** | 15.0% | 83.3% | 15.0% | 85.0% |
| 知识库外拒答 | **100.0%** | 83.3% | 16.7% | 16.7% | 83.3% |
| P50 延迟 | 28.8 ms | 0.09 ms | 4.4 ms | 3352.7 ms | 3045.0 ms |

- 检索：Recall@1 0.980、Recall@3 1.000、Recall@5 1.000、MRR 0.990、nDCG@5 0.993（51 道有期望公式的题）。
- 消融：完整 1.0000；去求解器 0.8767；去图扩展/去字符 TF-IDF 在本评测集上为 1.0000（公式别名信号强，出现天花板效应；检索指标另见 `eval/retrieval_report.md`）。
- 鲁棒性：单位中文化/符号改写/空格全角三类等价改写均为 1.0000（57 道非多轮题）。
- 挑战集：24 道改写/反解/混合表示题（未参与主 60 题调参）最终 1.0000（严格 100%）；详见 `eval/challenge_report.md`。
- 详细报告：`eval/report.md`、`eval/llm_report.md`、`eval/retrieval_report.md`、`eval/ablation_report.md`、`eval/robustness_report.md`。

## 目录结构

```text
课题五_专业领域问答与计算助手改进/
├── main.py                     # CLI 入口
├── src/
│   ├── config.py               # 路径/阈值/LLM 环境变量
│   ├── units.py                # 单位、量纲、规范单位
│   ├── calc.py                 # AST 安全求值、条件/范围、派生变量
│   ├── parser.py               # 目标/意图/数值/单位/多轮上下文
│   ├── retrieval.py            # 别名 + BM25 + 字符 TF-IDF + 图扩展
│   ├── solver.py               # 跨公式链式 + 数值反解
│   ├── render.py               # 统一回答格式
│   ├── verify.py               # 重算/页码/引文自校验
│   ├── services.py             # 业务编排
│   ├── agent.py                # 工具注册/规划/重试/轨迹
│   ├── batch.py                # 可恢复批量
│   ├── session.py              # 多轮追问
│   ├── llm.py                  # 可选 LLM 客户端/规划器/基线
│   ├── semantica_kb.py         # Semantica 知识层
│   ├── extract.py              # 公式卡 → 图实体/关系
│   └── store.py                # 业务日志/运行清单
├── data/raw/
│   ├── formulas.json           # 32 张公式卡
│   ├── sources.json            # 24 条 Wikipedia 来源元数据 + ISO 背景
│   └── library/                # 30 页资料汇编（md/html/pdf）
├── data/knowledge/             # Semantica 导出（kg.json/ttl/graphml/csv/...）
├── eval/                       # 60 题、独立期望值、基线/消融/鲁棒性/图表
├── tests/                      # 102 个 unittest
├── tools/                      # 数据校验、PDF、图表、Word 报告
├── docs/                       # 设计文档、期末报告、复现、环境、AI 说明
└── logs/                       # 运行日志、轨迹、评测控制台输出
```

## Semantica 集成

- **读进来**：`FileIngestor` + `TextSplitter`，30 页按页标记切分为 57 个分块，保留页码/章节/来源 ID。
- **提炼**：中文 NER 对领域公式效果有限，按 PPT 允许的方式外挂领域规则抽取器；输出 `FORMULA / VARIABLE / UNIT / CONDITION / SOURCE / CATEGORY / CONSTANT` 七类实体和 `HAS_VARIABLE / IN_UNIT / APPLIES_WHEN / CITES / RELATED_TO / BELONGS_TO / USES_CONSTANT / DEPENDS_ON` 八类关系。
- **连成网**：`GraphBuilder(merge_entities=True)` 合并同义变量；`GraphValidator` 校验（0 error，104 个二部图环为 info）；`CommunityDetector` 得到 7 个社区（modularity 0.659）；`CentralityCalculator` 计算度/介数/接近/特征向量/PageRank。
- **用起来**：`ContextGraph` 做邻居/路径/决策审计；`ProvenanceManager` 记录公式→页码→引文的实体级与关系级血链，`verify_chain` 完整性通过；导出 `kg.json / kg.ttl / kg.graphml / kg_entities.csv / kg_relationships.csv / context_graph.json / provenance.db`。

## 数据与许可

- 中文正文、公式卡、代码由项目组编写；上游短引文来自 Wikipedia 英文条目，按 **CC BY-SA 4.0** 署名，修订号、访问日期与链接见 `data/raw/sources.json` 和资料汇编第 30 页。
- 参考资料背景：ISO 2720:1974、ISO 12232:2019、ISO 517:2008（未直接复制原文）。
- 公式采用薄透镜/近轴近似；实际镜头/器材可能有差异。本项目用于课程作业与教学演示，不替代厂商说明书或专业测量服务。
- 代码采用 MIT；文档采用 CC BY-SA 4.0。详见 `LICENSE-NOTICE.md`。

## AI 使用说明

本项目在 Claude Code（Claude 模型）辅助下完成代码骨架、文档草稿与图表脚本；所有公式、页码、评测数字均由本地代码实际运行/校验生成，未使用 AI 编造结果。LLM 基线使用环境配置的 DeepSeek 接口实际调用，原始回答保存在 `eval/llm_raw/`。详见 `docs/AI使用说明.md`。

## 文档

- `docs/设计文档.md` / `设计文档.docx`：系统设计与 Semantica 集成。
- `docs/期末报告.md` / `期末报告.docx`：完整实验报告。
- `docs/复现文档.md` / `复现文档.docx`：数据准备、安装、运行、评测。
- `docs/环境与依赖.md`：版本矩阵、conda 环境、LLM 配置。
- `docs/实验评测记录.md` / `实验评测记录.docx`：60 题逐题分数 + 基线/消融/鲁棒性。
- `docs/提交清单.md`：提交材料对照表。
- `docs/答辩提纲.md`：演示与答辩流程。
