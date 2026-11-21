# -*- coding: utf-8 -*-
"""课题五 CLI 入口。

真正的命令行解析与子命令实现都在 `src/cli.py`；本文件只做两件事：
1. 保证以 `python main.py ...` 运行时，项目根目录在模块搜索路径中；
2. 把 `src.cli.main()` 的返回值作为进程退出码，便于脚本判断成功/失败。
"""
from __future__ import annotations

import sys

from src.cli import main


if __name__ == "__main__":
    # main() 返回 0/1/2/130 等退出码；sys.exit 把它传给操作系统。
    sys.exit(main())
