"""启动供 AI agent 调用的 HTTP 服务。

    python run_server.py                    # http://127.0.0.1:8765 ，OSC 控制 9000
    python run_server.py --no-osc           # 只看不动
    python run_server.py --port 9001 --window VRChat

先访问根路径看能力清单：
    curl http://127.0.0.1:8765/
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
