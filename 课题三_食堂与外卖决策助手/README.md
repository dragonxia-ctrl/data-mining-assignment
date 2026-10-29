# 课题三 食堂与外卖决策助手

先按过敏原/忌口/预算/辣度做硬过滤，再用 Semantica ContextGraph 做配料安全遍历，最后软打分 + MMR 给出 2~3 个带理由的推荐。知识层真实使用 Semantica 0.7.0。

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
python main.py recommend -q "清淡 15 元"
python main.py profile
python main.py menu --tag 高蛋白
python main.py rate --dish D01 --stars 2
python main.py order --dishes D01,D35
python main.py stats
python main.py provenance D04
python main.py batch --input data/batch_example.jsonl
```

## 目录

- `src/semantica_kb.py`：GraphBuilder 建图、ContextGraph 配料安全遍历、ProvenanceManager 溯源、导出。
- `src/services.py`：硬约束、六维打分、MMR、推荐理由、反馈/黑名单。
- `data/raw/menu.json`：37 道菜、6 个窗口/店铺的合成菜单。
- `eval/report.md`：60 题评测；完整系统 60/60，基线 59 条过敏原推荐。

过敏与忌口必须人工再次确认；本系统不能替代医疗或食品安全判断。
