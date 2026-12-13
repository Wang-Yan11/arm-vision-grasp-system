"""Gazebo Harmonic 3D 桌面随机工件生成器（支持一键随机刷新桌面布局！）。

功能：
1. 生成带真实质量、转动惯量和高摩擦表面的 4 类 3D 工件刚体（red_block / blue_cylinder / green_bolt_box / yellow_cap）；
2. 在安全抓取工作区内随机采样互不重叠的位置 (x, y) 与旋转角 yaw；
3. 支持 `--reset` 先清空旧工件再重新随机生成，方便演示多场景泛化或跑 40 轮 Gazebo 物理 Benchmark！
"""

from __future__ import annotations

import argparse
import math
import random
import subprocess
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkpieceSpec:
    name: str
    shape: str                  # "box" | "cylinder"
    size: tuple[float, ...]     # box: (lx, ly, lz); cylinder: (radius, length)
    mass_kg: float
    rgba: tuple[float, float, float, float]


WORKPIECE_SPECS: list[WorkpieceSpec] = [
    WorkpieceSpec("red_block", "box", (0.044, 0.044, 0.044), 0.065, (0.86, 0.14, 0.14, 1.0)),
    WorkpieceSpec("blue_cylinder", "cylinder", (0.022, 0.048), 0.060, (0.14, 0.36, 0.88, 1.0)),
    WorkpieceSpec("green_bolt_box", "box", (0.056, 0.036, 0.036), 0.070, (0.15, 0.68, 0.24, 1.0)),
    WorkpieceSpec("yellow_cap", "cylinder", (0.021, 0.032), 0.045, (0.94, 0.78, 0.12, 1.0)),
]


def build_workpiece_sdf(spec: WorkpieceSpec) -> str:
    """生成带合理惯量张量与高摩擦表面的单个工件 SDF XML 字符串。"""
    m = spec.mass_kg
    r, g, b, a = spec.rgba
    if spec.shape == "box":
        lx, ly, lz = spec.size
        ixx = m * (ly * ly + lz * lz) / 12.0
        iyy = m * (lx * lx + lz * lz) / 12.0
        izz = m * (lx * lx + ly * ly) / 12.0
        geom_xml = f"<box><size>{lx:.4f} {ly:.4f} {lz:.4f}</size></box>"
    else:
        rad, length = spec.size
        ixx = iyy = m * (3 * rad * rad + length * length) / 12.0
        izz = m * rad * rad / 2.0
        geom_xml = f"<cylinder><radius>{rad:.4f}</radius><length>{length:.4f}</length></cylinder>"

    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{spec.name}">
    <static>false</static>
    <link name="link">
      <inertial>
        <mass>{m:.4f}</mass>
        <inertia>
          <ixx>{ixx:.6f}</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>{iyy:.6f}</iyy><iyz>0</iyz>
          <izz>{izz:.6f}</izz>
        </inertia>
      </inertial>
      <collision name="collision">
        <geometry>{geom_xml}</geometry>
        <surface>
          <friction>
            <ode><mu>2.2</mu><mu2>2.2</mu2></ode>
          </friction>
          <contact>
            <ode><kp>100000.0</kp><kd>40.0</kd><min_depth>0.001</min_depth></ode>
          </contact>
        </surface>
      </collision>
      <visual name="visual">
        <geometry>{geom_xml}</geometry>
        <material>
          <ambient>{r:.2f} {g:.2f} {b:.2f} {a:.2f}</ambient>
          <diffuse>{r:.2f} {g:.2f} {b:.2f} {a:.2f}</diffuse>
          <specular>0.12 0.12 0.12 1</specular>
        </material>
      </visual>
    </link>
    <plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher">
      <publish_link_pose>false</publish_link_pose>
      <publish_model_pose>true</publish_model_pose>
      <publish_nested_model_pose>false</publish_nested_model_pose>
      <use_pose_vector_msg>false</use_pose_vector_msg>
      <update_frequency>10</update_frequency>
    </plugin>
  </model>
</sdf>"""


def sample_non_overlapping_poses(
    specs: list[WorkpieceSpec],
    seed: int | None = None,
    randomize: bool = True,
) -> list[tuple[WorkpieceSpec, float, float, float, float]]:
    """采样互不重叠且避开两侧分拣区的桌面随机位姿 (spec, x, y, z, yaw)。"""
    if not randomize:
        fixed = [
            (0.28, 0.00, 0.35),
            (0.34, 0.09, 0.00),
            (0.24, 0.10, -0.45),
            (0.35, -0.07, 0.20),
        ]
        out = []
        for spec, (x, y, yaw) in zip(specs, fixed):
            hz = (spec.size[2] if spec.shape == "box" else spec.size[1]) / 2.0 + 0.003
            out.append((spec, x, y, hz, yaw))
        return out

    rng = random.Random(seed)
    placed: list[tuple[float, float]] = []
    results: list[tuple[WorkpieceSpec, float, float, float, float]] = []

    for spec in specs:
        hz = (spec.size[2] if spec.shape == "box" else spec.size[1]) / 2.0 + 0.003
        for _ in range(100):
            x = round(rng.uniform(0.20, 0.38), 3)
            y = round(rng.uniform(-0.11, 0.11), 3)
            if all(math.hypot(x - px, y - py) >= 0.095 for px, py in placed):
                placed.append((x, y))
                yaw = round(rng.uniform(-math.pi / 2.0, math.pi / 2.0), 3)
                results.append((spec, x, y, hz, yaw))
                break
    return results


def remove_existing_workpieces(world: str = "desktop_grasp_world") -> None:
    """调用 Gazebo Harmonic remove 服务移除旧工件，支持无重启连续刷场景。"""
    for spec in WORKPIECE_SPECS:
        cmd = [
            "gz",
            "service",
            "-s",
            f"/world/{world}/remove",
            "--reqtype",
            "gz.msgs.Entity",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            "1500",
            "--req",
            f'name: "{spec.name}" type: MODEL',
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    time.sleep(0.25)


def spawn_scene_in_gazebo(
    world: str = "desktop_grasp_world",
    seed: int | None = None,
    randomize: bool = True,
    reset: bool = False,
) -> list[dict]:
    """在运行中的 Gazebo Harmonic 世界中生成全套 3D 工件刚体。"""
    if reset:
        remove_existing_workpieces(world)

    placements = sample_non_overlapping_poses(WORKPIECE_SPECS, seed=seed, randomize=randomize)
    spawned = []
    for spec, x, y, z, yaw in placements:
        sdf_xml = build_workpiece_sdf(spec)
        cmd = [
            "ros2",
            "run",
            "ros_gz_sim",
            "create",
            "-world",
            world,
            "-name",
            spec.name,
            "-string",
            sdf_xml,
            "-x",
            f"{x:.4f}",
            "-y",
            f"{y:.4f}",
            "-z",
            f"{z:.4f}",
            "-Y",
            f"{yaw:.4f}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        ok = res.returncode == 0
        spawned.append({"name": spec.name, "x": x, "y": y, "z": round(z, 4), "yaw_rad": yaw, "ok": ok})
        tag = "✅" if ok else "⚠️"
        print(f"{tag} 生成 3D 工件 {spec.name:15s} @ (x={x:.3f}, y={y:+.3f}, z={z:.3f}, yaw={math.degrees(yaw):+.1f}°)")
    return spawned


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="Gazebo Harmonic 随机 3D 桌面工件生成器")
    parser.add_argument("--world", type=str, default="desktop_grasp_world")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（留空则每次不同）")
    parser.add_argument("--fixed", action="store_true", help="使用确定性初始摆放而非随机位置")
    parser.add_argument("--reset", action="store_true", help="先删除旧工件再重新生成随机桌面")
    parser.add_argument("--delay", type=float, default=0.0, help="启动后延时秒数（Launch 时等待 Gazebo 就绪）")
    parsed, _ = parser.parse_known_args()

    if parsed.delay > 0:
        time.sleep(parsed.delay)
    spawn_scene_in_gazebo(
        world=parsed.world,
        seed=parsed.seed,
        randomize=not parsed.fixed,
        reset=parsed.reset,
    )


if __name__ == "__main__":
    main()
