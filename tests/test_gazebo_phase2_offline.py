"""V2.0 Phase 2 离线全链路安检测试（进 VMware 启动 Gazebo 前在 Windows 一键排雷！）：
1. 检查 arm_vision_grasp_interfaces 自定义 Action 包（PickAndPlace.action / CMakeLists.txt / package.xml）；
2. 检查 desktop_arm_6dof.urdf.xacro XML 语法与几何尺寸和 src/kinematics_6dof.py 1:1 严格一致；
3. 检查 desktop_grasp_world.sdf、桌面贴图 textures/desk_surface.png 及 gazebo_bridge.yaml 桥接完整性；
4. 检查 Gazebo 专用 9 点标定 configs/hand_eye_calib_gazebo.yaml 精度；
5. 检查全部 7 个 ROS 2 节点 + 2 个 Launch 文件 + apply_desk_texture.py 语法与核心纯 Python 逻辑！
"""

from __future__ import annotations

import ast
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.hand_eye_calibration import PlanarHandEyeCalibrator
from src.kinematics_6dof import ArmGeometry
from tools.apply_desk_texture import apply_desk_texture

ROOT = Path(__file__).resolve().parent.parent
IFACE_DIR = ROOT / "ros2_ws" / "src" / "arm_vision_grasp_interfaces"
PKG_DIR = ROOT / "ros2_ws" / "src" / "arm_vision_grasp_ros2"


def test_action_interface_package() -> None:
    for f in (IFACE_DIR / "package.xml", IFACE_DIR / "CMakeLists.txt", IFACE_DIR / "action" / "PickAndPlace.action"):
        assert f.exists(), f"缺少自定义 Action 接口文件：{f}"
    ET.parse(IFACE_DIR / "package.xml")
    action_text = (IFACE_DIR / "action" / "PickAndPlace.action").read_text(encoding="utf-8")
    assert action_text.count("---") == 2, "PickAndPlace.action 必须包含 Goal / Result / Feedback 三段！"
    print("[PASS] ROS 2 自定义 Action 接口包 arm_vision_grasp_interfaces 结构合规！")


def test_urdf_matches_kinematics_1_to_1() -> None:
    xacro_path = PKG_DIR / "urdf" / "desktop_arm_6dof.urdf.xacro"
    root = ET.parse(xacro_path).getroot()
    props = {}
    for elem in root.iter():
        if elem.tag.endswith("property"):
            props[elem.attrib["name"]] = float(elem.attrib["value"])

    geom = ArmGeometry()
    assert math.isclose(props["d1"], geom.d1, abs_tol=1e-6)
    assert math.isclose(props["l2"], geom.l2, abs_tol=1e-6)
    assert math.isclose(props["l3"], geom.l3, abs_tol=1e-6)
    assert math.isclose(props["d_tool"], geom.d_tool, abs_tol=1e-6)
    print("[PASS] Gazebo 6-DOF URDF/Xacro 与 Kinematics6DOF 几何尺寸 (d1/L2/L3/d_tool) 1:1 严格一致！")


def test_world_bridge_and_gazebo_calib() -> None:
    world_sdf = PKG_DIR / "worlds" / "desktop_grasp_world.sdf"
    ET.parse(world_sdf)
    tex_png = PKG_DIR / "worlds" / "textures" / "desk_surface.png"
    assert tex_png.exists(), f"缺少默认桌面贴图：{tex_png}"

    bridge = yaml.safe_load((PKG_DIR / "config" / "gazebo_bridge.yaml").read_text(encoding="utf-8"))
    topics = {item["ros_topic_name"] for item in bridge}
    required = {
        "/clock",
        "/joint_states",
        "/camera/color/image_raw",
        "/camera/camera_info",
        "/arm/joint_1/cmd_pos",
        "/arm/joint_6/cmd_pos",
        "/arm/finger_left/cmd_pos",
        "/arm/finger_right/cmd_pos",
    }
    missing = required - topics
    assert not missing, f"gazebo_bridge.yaml 缺少关键桥接话题：{missing}"

    calib_path = ROOT / "configs" / "hand_eye_calib_gazebo.yaml"
    assert calib_path.exists()
    cal = PlanarHandEyeCalibrator.load(calib_path)
    x, y, z = cal.pixel_to_robot(320.0, 240.0)
    assert math.isclose(x, 0.27, abs_tol=1e-3) and math.isclose(y, 0.0, abs_tol=1e-3)
    print(f"[PASS] Gazebo SDF 世界、{len(bridge)} 路话题桥接与专用手眼标定校验通过（中心点 -> ({x:.3f}, {y:.3f}, {z:.3f})）！")


def test_all_ros2_scripts_syntax_and_spawner_logic() -> None:
    py_files = [
        PKG_DIR / "setup.py",
        PKG_DIR / "launch" / "grasp_system.launch.py",
        PKG_DIR / "launch" / "gazebo_grasp_sim.launch.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "path_utils.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "camera_sim_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "vision_detector_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "grasp_executor_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "grasp_action_server_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "keyboard_arm_teleop_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "nl_command_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "spawn_random_scene.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "gazebo_physics_benchmark.py",
    ]
    for pf in py_files:
        ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))

    # 纯 Python 导入测试随机 3D 场景生成器的 SDF 合法性与防碰撞采样
    import sys

    sys.path.insert(0, str(PKG_DIR))
    from arm_vision_grasp_ros2.spawn_random_scene import WORKPIECE_SPECS, build_workpiece_sdf, sample_non_overlapping_poses

    for spec in WORKPIECE_SPECS:
        ET.fromstring(build_workpiece_sdf(spec))
    poses = sample_non_overlapping_poses(WORKPIECE_SPECS, seed=42, randomize=True)
    assert len(poses) == 4
    for i in range(len(poses)):
        for j in range(i + 1, len(poses)):
            d = math.hypot(poses[i][1] - poses[j][1], poses[i][2] - poses[j][2])
            assert d >= 0.095, f"随机工件距离过近：{d:.3f}m"

    # 测试实拍桌面贴图转换工具
    with tempfile.TemporaryDirectory() as tmp:
        src_img = Path(tmp) / "phone_desk.jpg"
        dst_png = Path(tmp) / "desk_out.png"
        cv2.imwrite(str(src_img), np.full((600, 800, 3), (180, 200, 215), dtype=np.uint8))
        apply_desk_texture(src_img, dst_png, size=256)
        out = cv2.imread(str(dst_png))
        assert out is not None and out.shape == (256, 256, 3)
    print("[PASS] 全部 11 个 ROS 2/Gazebo 脚本语法、随机 3D 工件 SDF 与实拍桌面贴图工具全部通过！")


if __name__ == "__main__":
    test_action_interface_package()
    test_urdf_matches_kinematics_1_to_1()
    test_world_bridge_and_gazebo_calib()
    test_all_ros2_scripts_syntax_and_spawner_logic()
    print("\n🎉 V2.0 Phase 2 Gazebo Harmonic 3D 仿真工程离线全检通过！可直接进 VMware 编译运行！")
