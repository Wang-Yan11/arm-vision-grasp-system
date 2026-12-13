from glob import glob
import os
from setuptools import find_packages, setup

package_name = "arm_vision_grasp_ros2"

setup(
    name=package_name,
    version="2.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml") + glob("config/*.rviz")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*.xacro")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.sdf")),
        (os.path.join("share", package_name, "worlds", "textures"), glob("worlds/textures/*.png")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Wang Engineer",
    maintainer_email="wang@robotics.local",
    description="V2.0 ROS 2 Jazzy + Gazebo Harmonic 6-DOF visual grasping system",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera_sim_node = arm_vision_grasp_ros2.camera_sim_node:main",
            "vision_detector_node = arm_vision_grasp_ros2.vision_detector_node:main",
            "grasp_executor_node = arm_vision_grasp_ros2.grasp_executor_node:main",
            "grasp_action_server_node = arm_vision_grasp_ros2.grasp_action_server_node:main",
            "keyboard_arm_teleop_node = arm_vision_grasp_ros2.keyboard_arm_teleop_node:main",
            "nl_command_node = arm_vision_grasp_ros2.nl_command_node:main",
            "spawn_random_scene = arm_vision_grasp_ros2.spawn_random_scene:main",
            "gazebo_physics_benchmark = arm_vision_grasp_ros2.gazebo_physics_benchmark:main",
        ],
    },
)
