# 课题五 专业领域问答与计算助手

摄影曝光与景深计算助手：把 18 张公式卡整理成 Semantica 知识图谱，检索公式后用 AST 白名单求值器计算，展示变量/单位/适用条件/章节页码；知识库没有的必须拒答。

## 环境与运行

```bash
conda activate sem
python main.py build
python main.py demo
python -m unittest discover -s tests -v
python eval/build_eval_set.py
python eval/run_eval.py
```

如默认 python 是 3.14，请使用 `C:/Users/joshu/anaconda3/envs/sem/python.exe`。

## 常用命令

```bash
python main.py ask "f/2.8 1/125 ISO100 的 EV 是多少"
python main.py ask "50mm f/8 对焦3米 景深多少"
python main.py formula ev100
python main.py list
python main.py calc ev100 --var N=2.8 --var t=0.008
python main.py stats
python main.py provenance ev100
```

## 目录

- `src/semantica_kb.py`：FileIngestor/TextSplitter、GraphBuilder、ContextGraph、ProvenanceManager、导出。
- `src/calc.py`：AST 安全求值、单位换算、条件校验。
- `src/services.py`：问题解析、公式检索、追问/拒答、回答格式化。
- `data/raw/formulas.json`：18 张公式卡；`data/raw/library/`：合成示例手册。
- `eval/report.md`：60 题评测；完整系统 1.0，基线 0.46。

公式、页码、手册均为合成示例资料，不冒充出版教材；实际使用请替换为选定教材并核验页码。
