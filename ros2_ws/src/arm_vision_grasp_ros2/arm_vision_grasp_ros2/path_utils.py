"""ROS 2 节点共享路径工具：定位主项目根目录并加入 sys.path。"""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_project_on_path(param_root: str = "") -> Path:
    """自动向上定位包含 configs/sim_v1.yaml 的项目根目录，避免硬编码路径或重复代码。"""
    if param_root:
        root = Path(param_root).resolve()
    else:
        cur = Path(__file__).resolve()
        root = next((p for p in cur.parents if (p / "configs" / "sim_v1.yaml").exists()), Path.cwd())
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
