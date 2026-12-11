from glob import glob
import os
from setuptools import find_packages, setup

package_name = "arm_vision_grasp_ros2"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Wang Engineer",
    maintainer_email="wang@robotics.local",
    description="ROS 2 Jazzy wrapper for desktop ONNX visual grasping system",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera_sim_node = arm_vision_grasp_ros2.camera_sim_node:main",
            "vision_detector_node = arm_vision_grasp_ros2.vision_detector_node:main",
            "grasp_executor_node = arm_vision_grasp_ros2.grasp_executor_node:main",
        ],
    },
)
