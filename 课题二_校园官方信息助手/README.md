# 课题二 校园官方信息助手

把校园官网通知整理成“面向谁 / 是什么事 / 什么时候 / 要准备什么材料”，按学生画像过滤、生成待办、附原文链接并监测变化。知识层真实使用 Semantica 0.7.0（GraphBuilder / ContextGraph / ProvenanceManager）。

## 环境与运行

```bash
conda activate sem
python main.py build      # 构建 v1 知识库
python main.py demo       # 端到端演示，写入 logs/demo_output.txt
python -m unittest discover -s tests -v
python eval/build_eval_set.py
python eval/run_eval.py
```

如默认 python 是 3.14，请使用 `C:/Users/joshu/anaconda3/envs/sem/python.exe`。

## 常用命令

```bash
python main.py list                 # 按画像列出相关通知
python main.py todo                 # 生成待办
python main.py detail p01           # 通知详情与溯源
python main.py sync                 # 同步 v2 并做变化 diff
python main.py search 竞赛           # BM25 + 图扩展检索
python main.py stats                # 图规模/中心性
python main.py provenance p01       # 溯源血链
python main.py batch --input eval/questions.jsonl
```

## 目录

- `src/semantica_kb.py`：Semantica 摄入、切块、建图、查询、溯源、导出。
- `src/extract.py`：HTML 四要素抽取。
- `src/services.py`：画像匹配、待办、变化监测、检索。
- `data/raw/`：合成 HTML 通知与画像；`data/knowledge/`：Semantica 生成的知识文件。
- `eval/report.md`：60 题评测与基线对比。

所有示例数据均为合成数据，URL 使用 `example.edu.cn` 占位域名，不代表真实学校或通知。
