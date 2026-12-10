"""配置加载与启动安全安检模块（Stage 1 积木 1）。

作用（大白话）：
1. 把 YAML 配置文件读进 Python 字典里，让其他模块随时取用参数；
2. 开机先做“安全安检”——比如手滑把桌面最低安全高度 z_min_m 写成负数（会撞桌！），
   或者把重试次数写成 100 次（会死循环！），在机械臂通电前直接报错拦住！
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_and_validate_config(config_path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置文件，并执行安全红线校验。"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到配置文件：{path.resolve()}")

    with path.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    # --- 下面全部是“开机安全安检”（对应项目实战安全红线！）---
    _validate_decision_rules(cfg["decision"])
    _validate_arm_safety(cfg["arm"])
    _validate_camera_and_detector(cfg["camera"], cfg["detector"])
    return cfg


def _validate_decision_rules(decision: dict[str, Any]) -> None:
    """检查置信度三段路由与重试上限是否合理。"""
    low = float(decision["low_conf_thresh"])
    high = float(decision["high_conf_thresh"])
    retries = int(decision["max_retries"])

    if not (0.0 < low < high <= 1.0):
        raise ValueError(
            f"[安检拦截] 置信度三段路由门槛不合法：必须满足 0 < low({low}) < high({high}) <= 1"
        )
    if not (1 <= retries <= 5):
        raise ValueError(
            f"[安检拦截] 最大重试次数 max_retries={retries} 超出安全范围 [1, 5]，防止死循环！"
        )


def _validate_arm_safety(arm: dict[str, Any]) -> None:
    """检查机械臂速度与工作空间软限位（防止砸桌子！）。"""
    mode = arm["mode"]
    if mode not in {"sim", "real"}:
        raise ValueError(f"[安检拦截] arm.mode 只能是 'sim' 或 'real'，当前为：{mode!r}")

    speed = float(arm["speed_ratio"])
    if not (0.05 <= speed <= 1.0):
        raise ValueError(f"[安检拦截] 机械臂速度比例 speed_ratio={speed} 必须在 [0.05, 1.0] 之间")

    bounds = arm["workspace_bounds_m"]
    if bounds["z_min_m"] < 0.0:
        raise ValueError(
            f"[安检拦截] 桌面最低安全高度 z_min_m={bounds['z_min_m']}m < 0，存在撞桌风险，拒绝启动！"
        )
    if bounds["x_min_m"] >= bounds["x_max_m"] or bounds["y_min_m"] >= bounds["y_max_m"] or bounds["z_min_m"] >= bounds["z_max_m"]:
        raise ValueError("[安检拦截] 工作空间边界 min 必须严格小于 max！")


def _validate_camera_and_detector(camera: dict[str, Any], detector: dict[str, Any]) -> None:
    """检查实时流模式与推理后端。"""
    if camera["queue_mode"] not in {"latest", "fifo"}:
        raise ValueError(f"[安检拦截] queue_mode 只能是 'latest' 或 'fifo'，当前为：{camera['queue_mode']!r}")
    if detector["backend"] not in {"pytorch", "onnx"}:
        raise ValueError(f"[安检拦截] detector.backend 只能是 'pytorch' 或 'onnx'，当前为：{detector['backend']!r}")


if __name__ == "__main__":
    # 直接运行本文件做一次自检：python src/config_loader.py
    default_cfg_path = Path(__file__).resolve().parent.parent / "configs" / "sim_v1.yaml"
    config = load_and_validate_config(default_cfg_path)
    print("✅ 配置安全安检全部通过！")
    print(f"   版本: {config['meta']['config_version']} | 环境: {config['meta']['environment']}")
    print(f"   机械臂模式: {config['arm']['mode']} | 安全最低高度 z_min: {config['arm']['workspace_bounds_m']['z_min_m']} m")
    print(f"   三段路由门槛: 低<{config['decision']['low_conf_thresh']} / 中复核 / 高>={config['decision']['high_conf_thresh']} | 重试上限: {config['decision']['max_retries']} 次")
