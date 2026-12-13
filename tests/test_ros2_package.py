"""ROS 2 功能包离线静态安检测试：
1. 检查 package.xml / setup.py / launch / config 全部存在且格式合法；
2. 检查全部 ROS 2 节点、共享工具模块与 Launch 文件语法 100% 正确；
3. 检查 vision_detector_node.py 订阅 /camera/color/image_raw 必须使用 qos_profile_sensor_data。
"""

import ast
from pathlib import Path
import xml.etree.ElementTree as ET
import yaml

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "ros2_ws" / "src" / "arm_vision_grasp_ros2"


def test_ros2_package_files_and_syntax() -> None:
    pkg_xml = PKG_DIR / "package.xml"
    params_yaml = PKG_DIR / "config" / "ros2_params.yaml"
    launch_py = PKG_DIR / "launch" / "grasp_system.launch.py"
    for f in (pkg_xml, params_yaml, launch_py, PKG_DIR / "setup.py"):
        assert f.exists(), f"缺少 ROS 2 包关键文件：{f}"

    tree = ET.parse(pkg_xml)
    assert tree.getroot().findtext("name") == "arm_vision_grasp_ros2"
    params = yaml.safe_load(params_yaml.read_text(encoding="utf-8"))
    assert "vision_detector_node" in params and "grasp_executor_node" in params
    print("[PASS] ROS 2 package.xml / setup.py / launch / ros2_params.yaml 结构全部合规！")

    py_files = [
        launch_py,
        PKG_DIR / "arm_vision_grasp_ros2" / "path_utils.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "camera_sim_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "vision_detector_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "grasp_executor_node.py",
    ]
    for pf in py_files:
        ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
    print("[PASS] 全部 ROS 2 节点、共享工具与 Launch 脚本语法检查 100% 通过！")


def test_vision_node_uses_sensor_qos() -> None:
    """确保相机图像订阅使用 Best Effort 的 qos_profile_sensor_data，避免 QoS 不匹配静默丢帧。"""
    vision_file = PKG_DIR / "arm_vision_grasp_ros2" / "vision_detector_node.py"
    source = vision_file.read_text(encoding="utf-8")
    tree = ast.parse(source)
    found_qos_match = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "create_subscription":
            if len(node.args) >= 4 and isinstance(node.args[3], ast.Name) and node.args[3].id == "qos_profile_sensor_data":
                found_qos_match = True
    assert found_qos_match, "[安检拦截] vision_detector_node.py 必须使用 qos_profile_sensor_data 订阅图像！"
    print("[PASS] vision_detector_node.py 已正确使用 qos_profile_sensor_data！")


if __name__ == "__main__":
    test_ros2_package_files_and_syntax()
    test_vision_node_uses_sensor_qos()
    print("\n🎉 ROS 2 Jazzy 功能包安检全部通过！")
