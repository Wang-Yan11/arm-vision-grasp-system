"""Gazebo Harmonic 3D 桌面随机工件生成器（支持 sim 彩色标准件 与 real_desk 真实桌面数字孪生两种模式！）。

模式说明：
- `--mode real_desk`（数字孪生模式）：在用户实拍木纹桌面上生成贴合真实照片纹理的
  茶包 (`tea_pack`)、蓝牙耳机盒 (`earbud_case`)、半透明白盖喷雾瓶 (`spray_bottle`)、空调遥控器 (`remote_control`)，
  直接由用户实拍训练的 `weights/real_desk_best.onnx` 实时检测与抓取！
- `--mode sim`（标准基准件模式）：生成红方块、蓝圆柱、绿零件盒、黄瓶盖 4 类 3D 刚体用于标准物理评测。
"""

from __future__ import annotations

import argparse
import math
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorkpieceSpec:
    name: str
    shape: str                  # "box" | "cylinder" | "bottle"
    size: tuple[float, ...]     # box: (lx, ly, lz); cylinder/bottle: (radius, length)
    mass_kg: float
    rgba: tuple[float, float, float, float]
    top_texture: str = ""       # 可选：worlds/textures/ 下的真实实拍顶部贴图文件名


SIM_WORKPIECE_SPECS: list[WorkpieceSpec] = [
    WorkpieceSpec("red_block", "box", (0.044, 0.044, 0.044), 0.065, (0.86, 0.14, 0.14, 1.0)),
    WorkpieceSpec("blue_cylinder", "cylinder", (0.022, 0.048), 0.060, (0.14, 0.36, 0.88, 1.0)),
    WorkpieceSpec("green_bolt_box", "box", (0.056, 0.036, 0.036), 0.070, (0.15, 0.68, 0.24, 1.0)),
    WorkpieceSpec("yellow_cap", "cylinder", (0.021, 0.032), 0.045, (0.94, 0.78, 0.12, 1.0)),
]

REAL_DESK_SPECS: list[WorkpieceSpec] = [
    WorkpieceSpec("tea_pack", "box", (0.058, 0.050, 0.024), 0.055, (0.62, 0.34, 0.24, 1.0), "tea_pack_top.png"),
    WorkpieceSpec("earbud_case", "box", (0.054, 0.046, 0.026), 0.060, (0.76, 0.80, 0.84, 1.0), "earbud_case_top.png"),
    WorkpieceSpec("spray_bottle", "bottle", (0.020, 0.064), 0.055, (0.92, 0.94, 0.96, 0.58), "spray_bottle_top.png"),
    WorkpieceSpec("remote_control", "box", (0.046, 0.108, 0.024), 0.080, (0.94, 0.94, 0.95, 1.0), "remote_control_top.png"),
]

# 未经 YOLO 训练的随机干扰/遮挡几何体（短边 44~52mm 适配双指夹爪，可完全盖住或半压住桌面目标）
OCCLUDER_SPECS: list[WorkpieceSpec] = [
    WorkpieceSpec("occluder_slab_1", "box", (0.072, 0.052, 0.026), 0.050, (0.18, 0.72, 0.78, 1.0)),
    WorkpieceSpec("occluder_block_2", "box", (0.048, 0.044, 0.028), 0.048, (0.68, 0.24, 0.76, 1.0)),
    WorkpieceSpec("occluder_cyl_3", "cylinder", (0.022, 0.028), 0.045, (0.92, 0.48, 0.16, 1.0)),
]

# 保持向后兼容（供单元测试直接引用）
WORKPIECE_SPECS = SIM_WORKPIECE_SPECS


def _resolve_texture_uri(filename: str) -> str:
    if not filename:
        return ""
    try:
        from ament_index_python.packages import get_package_share_directory

        share_dir = Path(get_package_share_directory("arm_vision_grasp_ros2"))
        p = share_dir / "worlds" / "textures" / filename
        if p.exists():
            return f"file://{p.resolve()}"
    except Exception:
        pass
    # 离线本地回退路径
    local = Path(__file__).resolve().parent.parent / "worlds" / "textures" / filename
    return f"file://{local.resolve()}"


def build_workpiece_sdf(spec: WorkpieceSpec) -> str:
    """生成带合理惯量、高摩擦表面、真实照片 PBR 贴图与 PosePublisher 的 3D 工件 SDF XML。"""
    m = spec.mass_kg
    r, g, b, a = spec.rgba
    tex_uri = _resolve_texture_uri(spec.top_texture)

    if spec.shape == "box":
        lx, ly, lz = spec.size
        ixx = m * (ly * ly + lz * lz) / 12.0
        iyy = m * (lx * lx + lz * lz) / 12.0
        izz = m * (lx * lx + ly * ly) / 12.0
        coll_xml = f"<box><size>{lx:.4f} {ly:.4f} {lz:.4f}</size></box>"
        if tex_uri:
            # 全部 6 个面统一贴合真实照片 PBR 纹理（避免翻面/侧倒后露出空白纯色面导致 YOLO 认不出，支持放入后再取出！）
            visuals_xml = f"""
      <visual name="body_visual">
        <geometry><box><size>{lx:.4f} {ly:.4f} {lz:.4f}</size></box></geometry>
        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <specular>0.08 0.08 0.08 1</specular>
          <pbr>
            <metal>
              <albedo_map>{tex_uri}</albedo_map>
              <roughness>0.65</roughness>
              <metalness>0.05</metalness>
            </metal>
          </pbr>
        </material>
      </visual>"""
        else:
            visuals_xml = f"""
      <visual name="visual">
        <geometry>{coll_xml}</geometry>
        <material>
          <ambient>{r:.2f} {g:.2f} {b:.2f} {a:.2f}</ambient>
          <diffuse>{r:.2f} {g:.2f} {b:.2f} {a:.2f}</diffuse>
          <specular>0.12 0.12 0.12 1</specular>
        </material>
      </visual>"""

    elif spec.shape == "bottle":
        rad, length = spec.size
        ixx = iyy = m * (3 * rad * rad + length * length) / 12.0
        izz = m * rad * rad / 2.0
        coll_xml = f"<cylinder><radius>{rad:.4f}</radius><length>{length:.4f}</length></cylinder>"
        # 逼真双层结构：半透明磨砂瓶身 + 白色喷雾泵头 + 白色顶盖
        visuals_xml = f"""
      <visual name="bottle_body">
        <pose>0 0 -0.012 0 0 0</pose>
        <geometry><cylinder><radius>{rad:.4f}</radius><length>0.048</length></cylinder></geometry>
        <material>
          <ambient>0.90 0.92 0.95 0.55</ambient>
          <diffuse>0.90 0.93 0.96 0.55</diffuse>
          <specular>0.35 0.35 0.35 1</specular>
        </material>
      </visual>
      <visual name="bottle_collar">
        <pose>0 0 0.018 0 0 0</pose>
        <geometry><cylinder><radius>{rad * 0.78:.4f}</radius><length>0.014</length></cylinder></geometry>
        <material>
          <ambient>0.96 0.96 0.96 1</ambient>
          <diffuse>0.98 0.98 0.98 1</diffuse>
        </material>
      </visual>
      <visual name="bottle_cap">
        <pose>0 0 0.026 0 0 0</pose>
        <geometry><cylinder><radius>{rad * 0.72:.4f}</radius><length>0.012</length></cylinder></geometry>
        <material>
          <ambient>0.98 0.98 0.98 1</ambient>
          <diffuse>1.00 1.00 1.00 1</diffuse>
        </material>
      </visual>
      <visual name="bottle_top_photo">
        <pose>0 0 0.0324 0 0 0</pose>
        <geometry><box><size>{rad * 1.9:.4f} {rad * 1.9:.4f} 0.0008</size></box></geometry>
        <material>
          <ambient>1 1 1 1</ambient>
          <diffuse>1 1 1 1</diffuse>
          <pbr>
            <metal>
              <albedo_map>{tex_uri}</albedo_map>
              <roughness>0.55</roughness>
              <metalness>0.05</metalness>
            </metal>
          </pbr>
        </material>
      </visual>"""

    else:
        rad, length = spec.size
        ixx = iyy = m * (3 * rad * rad + length * length) / 12.0
        izz = m * rad * rad / 2.0
        coll_xml = f"<cylinder><radius>{rad:.4f}</radius><length>{length:.4f}</length></cylinder>"
        if tex_uri:
            visuals_xml = f"""
      <visual name="body_visual">
        <geometry>{coll_xml}</geometry>
        <material>
          <ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient>
          <diffuse>{r:.2f} {g:.2f} {b:.2f} 1</diffuse>
          <pbr>
            <metal>
              <albedo_map>{tex_uri}</albedo_map>
              <roughness>0.35</roughness>
              <metalness>0.25</metalness>
            </metal>
          </pbr>
        </material>
      </visual>"""
        else:
            visuals_xml = f"""
      <visual name="visual">
        <geometry>{coll_xml}</geometry>
        <material>
          <ambient>{r:.2f} {g:.2f} {b:.2f} {a:.2f}</ambient>
          <diffuse>{r:.2f} {g:.2f} {b:.2f} {a:.2f}</diffuse>
          <specular>0.12 0.12 0.12 1</specular>
        </material>
      </visual>"""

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
        <geometry>{coll_xml}</geometry>
        <surface>
          <friction>
            <ode><mu>2.2</mu><mu2>2.2</mu2></ode>
          </friction>
          <contact>
            <ode><kp>100000.0</kp><kd>40.0</kd><min_depth>0.001</min_depth></ode>
          </contact>
        </surface>
      </collision>
      {visuals_xml}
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
            (0.28, -0.02, 0.25),
            (0.35, 0.08, 0.10),
            (0.24, 0.09, 0.00),
            (0.34, -0.08, 0.15),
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
        for _ in range(200):
            x = round(rng.uniform(0.19, 0.39), 3)
            y = round(rng.uniform(-0.12, 0.12), 3)
            if all(math.hypot(x - px, y - py) >= 0.095 for px, py in placed):
                placed.append((x, y))
                yaw = round(rng.uniform(-math.pi / 2.0, math.pi / 2.0), 3)
                results.append((spec, x, y, hz, yaw))
                break
    return results


def sample_random_occluder_poses(
    base_placements: list[tuple[WorkpieceSpec, float, float, float, float]],
    seed: int | None = None,
    num_occluders: int = 2,
    occlude_mode: str = "random",
) -> list[tuple[WorkpieceSpec, float, float, float, float, str]]:
    """在已放置的桌面工件上方或邻近随机生成未知遮挡几何体（支持完全压住 / 压住一半 / 自由随机掉落）。

    返回列表每项为: (occ_spec, x, y, z, yaw, occlusion_desc)
    """
    rng = random.Random(None if seed is None else seed + 7919)
    n = max(1, min(len(OCCLUDER_SPECS), int(num_occluders)))
    # 平顶刚体可稳定承载上层压盖物（排除细圆瓶顶盖以免无意义滚远）
    stackable_hosts = [p for p in base_placements if p[0].shape != "bottle"]
    if not stackable_hosts:
        stackable_hosts = list(base_placements)
    rng.shuffle(stackable_hosts)

    chosen_occs = list(OCCLUDER_SPECS[:n])
    if occlude_mode == "random":
        chosen_occs = rng.sample(OCCLUDER_SPECS, k=n)

    out: list[tuple[WorkpieceSpec, float, float, float, float, str]] = []
    for idx, occ in enumerate(chosen_occs):
        occ_h = occ.size[2] if occ.shape == "box" else occ.size[1]
        host_spec, hx, hy, _, hyaw = stackable_hosts[idx % len(stackable_hosts)]
        host_h = host_spec.size[2] if host_spec.shape == "box" else host_spec.size[1]

        if occlude_mode == "full":
            kind = "full" if idx == 0 else "half"
        elif occlude_mode == "half":
            kind = "half"
        else:
            r = rng.random()
            kind = "full" if r < 0.42 else ("half" if r < 0.85 else "free")

        if kind == "full":
            # 完全压住目标：几何体中心对准目标正上方，长边对齐目标长边确保严密遮盖
            ox = round(hx + rng.uniform(-0.003, 0.003), 4)
            oy = round(hy + rng.uniform(-0.003, 0.003), 4)
            oz = round(host_h + occ_h / 2.0 + 0.003, 4)
            # 注意 remote_control 尺寸为 (0.046, 0.108)，长边在局部 Y；occluder_slab_1 为 (0.072, 0.052)，长边在局部 X
            host_long_along_y = host_spec.shape == "box" and host_spec.size[1] > host_spec.size[0]
            occ_long_along_x = occ.shape == "box" and occ.size[0] >= occ.size[1]
            align_offset = (math.pi / 2.0) if (host_long_along_y and occ_long_along_x) else 0.0
            oyaw = round(((hyaw + align_offset + rng.uniform(-0.12, 0.12) + math.pi / 2) % math.pi) - math.pi / 2, 3)
            desc = f"完全压住 {host_spec.name}"
        elif kind == "half":
            # 压住目标一半：沿宿主顶面偏置 15~24mm，使几何体稳坐在目标半边顶面上，露出另一半目标
            if host_spec.shape == "box" and host_spec.size[1] > 0.08:
                local_dx, local_dy = rng.uniform(-0.004, 0.004), rng.choice((-1.0, 1.0)) * rng.uniform(0.022, 0.030)
            else:
                angle = rng.uniform(0.0, 2.0 * math.pi)
                shift = rng.uniform(0.014, 0.019)
                local_dx, local_dy = shift * math.cos(angle), shift * math.sin(angle)
            c, s = math.cos(hyaw), math.sin(hyaw)
            ox = round(hx + c * local_dx - s * local_dy, 4)
            oy = round(hy + s * local_dx + c * local_dy, 4)
            oz = round(host_h + occ_h / 2.0 + 0.003, 4)
            oyaw = round(rng.uniform(-math.pi / 2.0, math.pi / 2.0), 3)
            desc = f"半压住 {host_spec.name}"
        else:
            # 桌面随机投放（可能紧贴挡在目标旁或散落在桌面）
            ox = round(rng.uniform(0.20, 0.35), 4)
            oy = round(rng.uniform(-0.11, 0.11), 4)
            # 若恰好随机落到某个工件正上方附近，自动抬高生成高度以免穿模弹飞
            near_h = max(
                (
                    (ps.size[2] if ps.shape == "box" else ps.size[1])
                    for ps, px, py, _, _ in base_placements
                    if math.hypot(ox - px, oy - py) < 0.065
                ),
                default=0.0,
            )
            oz = round(near_h + occ_h / 2.0 + 0.004, 4)
            oyaw = round(rng.uniform(-math.pi / 2.0, math.pi / 2.0), 3)
            desc = "桌面随机投放"

        out.append((occ, ox, oy, oz, oyaw, desc))
    return out


def remove_existing_workpieces(world: str = "desktop_grasp_world") -> None:
    """移除全部旧工件与随机遮挡几何体（同时兼容 sim、real_desk 与 occluder）。"""
    all_names = (
        [s.name for s in SIM_WORKPIECE_SPECS]
        + [s.name for s in REAL_DESK_SPECS]
        + [s.name for s in OCCLUDER_SPECS]
    )
    for name in all_names:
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
            "1000",
            "--req",
            f'name: "{name}" type: MODEL',
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    time.sleep(0.25)


def spawn_scene_in_gazebo(
    world: str = "desktop_grasp_world",
    seed: int | None = None,
    randomize: bool = True,
    reset: bool = False,
    mode: str = "sim",
    occlude: bool = False,
    num_occluders: int = 2,
    occlude_mode: str = "random",
) -> list[dict]:
    """在运行中的 Gazebo Harmonic 世界中生成全套 3D 工件刚体（可选叠加随机压盖/遮挡几何体）。"""
    if reset:
        remove_existing_workpieces(world)

    specs = REAL_DESK_SPECS if mode == "real_desk" else SIM_WORKPIECE_SPECS
    placements = sample_non_overlapping_poses(specs, seed=seed, randomize=randomize)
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
        print(f"{tag} [{mode}] 生成 3D 物体 {spec.name:15s} @ (x={x:.3f}, y={y:+.3f}, z={z:.3f}, yaw={math.degrees(yaw):+.1f}°)")

    if occlude:
        # 先等待 0.50s 让底层目标工件稳稳落桌静止，再从其顶面轻轻投放随机遮挡几何体
        time.sleep(0.50)
        occ_placements = sample_random_occluder_poses(
            placements, seed=seed, num_occluders=num_occluders, occlude_mode=occlude_mode
        )
        for occ_spec, ox, oy, oz, oyaw, desc in occ_placements:
            sdf_xml = build_workpiece_sdf(occ_spec)
            cmd = [
                "ros2",
                "run",
                "ros_gz_sim",
                "create",
                "-world",
                world,
                "-name",
                occ_spec.name,
                "-string",
                sdf_xml,
                "-x",
                f"{ox:.4f}",
                "-y",
                f"{oy:.4f}",
                "-z",
                f"{oz:.4f}",
                "-Y",
                f"{oyaw:.4f}",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            ok = res.returncode == 0
            spawned.append(
                {"name": occ_spec.name, "x": ox, "y": oy, "z": round(oz, 4), "yaw_rad": oyaw, "role": desc, "ok": ok}
            )
            tag = "🧱" if ok else "⚠️"
            print(
                f"{tag} [随机遮挡体] {occ_spec.name:16s} @ (x={ox:.3f}, y={oy:+.3f}, z={oz:.3f}, yaw={math.degrees(oyaw):+.1f}°) -> {desc}"
            )
    return spawned


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="Gazebo Harmonic 随机 3D 桌面工件与遮挡几何体生成器")
    parser.add_argument("--world", type=str, default="desktop_grasp_world")
    parser.add_argument("--mode", choices=["sim", "real_desk"], default="real_desk", help="sim=彩色方块 | real_desk=真实照片贴图4件套")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--fixed", action="store_true", help="使用确定性初始摆放")
    parser.add_argument("--reset", action="store_true", help="先删除旧工件再重新生成")
    parser.add_argument("--delay", type=float, default=0.0, help="启动延时秒数")
    parser.add_argument("--occlude", action="store_true", help="在桌面上额外随机投放未知遮挡/压盖几何体")
    parser.add_argument("--num-occluders", type=int, default=2, help="随机遮挡几何体数量 (1~3)")
    parser.add_argument(
        "--occlude-mode",
        choices=["random", "full", "half"],
        default="random",
        help="random=随机全压/半压/散落 | full=必含完全盖住目标 | half=半压住目标",
    )
    parsed, _ = parser.parse_known_args()

    if parsed.delay > 0:
        time.sleep(parsed.delay)
    spawn_scene_in_gazebo(
        world=parsed.world,
        seed=parsed.seed,
        randomize=not parsed.fixed,
        reset=parsed.reset,
        mode=parsed.mode,
        occlude=parsed.occlude,
        num_occluders=parsed.num_occluders,
        occlude_mode=parsed.occlude_mode,
    )


if __name__ == "__main__":
    main()
