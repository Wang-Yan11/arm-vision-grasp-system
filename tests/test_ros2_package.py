"""Stage 6 离线静态安检测试（无需切到虚拟机，先在 Windows 上 1 秒查清 ROS 2 功能包有没有低级坑！）：
1. 检查 package.xml / setup.py / launch / config 全部存在且格式合法；
2. 检查 3 个 ROS 2 节点源码语法 100% 正确；
3. 检查王同学是否已经修好了 vision_detector_node.py 里的 QoS 匹配坑（必须用 qos_profile_sensor_data）！
"""

import ast
from pathlib import Path
import xml.etree.ElementTree as ET
import yaml

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "ros2_ws" / "src" / "arm_vision_grasp_ros2"


def test_ros2_package_files_and_syntax() -> None:
    # 1. 检查关键元数据文件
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

    # 2. 语法编译检查所有 Python 节点和 Launch 文件
    py_files = [
        launch_py,
        PKG_DIR / "arm_vision_grasp_ros2" / "camera_sim_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "vision_detector_node.py",
        PKG_DIR / "arm_vision_grasp_ros2" / "grasp_executor_node.py",
    ]
    for pf in py_files:
        ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
    print("[PASS] 全部 3 个 ROS 2 节点 + Launch 脚本语法检查 100% 通过！")


def test_vision_node_uses_sensor_qos() -> None:
    """重点安检：防止订阅端误用 Reliable(10) 导致死活收不到 Best Effort 相机图像！"""
    vision_file = PKG_DIR / "arm_vision_grasp_ros2" / "vision_detector_node.py"
    source = vision_file.read_text(encoding="utf-8")
    # 找到 create_subscription 调用，检查第 4 个参数是不是 qos_profile_sensor_data
    tree = ast.parse(source)
    found_qos_match = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "create_subscription":
            if len(node.args) >= 4 and isinstance(node.args[3], ast.Name) and node.args[3].id == "qos_profile_sensor_data":
                found_qos_match = True
    assert found_qos_match, (
        "[安检拦截] vision_detector_node.py 订阅 /camera/color/image_raw 还没把 10 改成 qos_profile_sensor_data！"
        "如果直接上 ROS 2 会静默收不到图像！"
    )
    print("[PASS] vision_detector_node.py 已正确使用 qos_profile_sensor_data，彻底避开 QoS 静默丢消息大坑！")


if __name__ == "__main__":
    test_ros2_package_files_and_syntax()
    test_vision_node_uses_sensor_qos()
    print("\n🎉 Stage 6 ROS 2 Jazzy 功能包安检全部通过！可直接拷贝进 VMware colcon build 联调！")
