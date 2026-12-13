"""V2.0 一键启动 Gazebo Harmonic 3D 六轴视觉抓取完整仿真系统！

拉起组件清单：
1. Gazebo Harmonic (`worlds/desktop_grasp_world.sdf`，带可自定义书桌贴图与分拣区)；
2. `robot_state_publisher`（解析 `urdf/desktop_arm_6dof.urdf.xacro` 并广播完整 6-DOF + 相机 TF 树）；
3. `ros_gz_sim` 实体生成（将 6-DOF 机械臂部署至工作台底座原点）；
4. `ros_gz_bridge`（全链路桥接仿真时钟、关节状态、相机画面、动态物体 3D 位姿与 8 路关节控制指令）；
5. `spawn_random_scene`（延时 3 秒自动生成 4 类 3D 刚体工件，支持 `random_scene:=true/false`）；
6. `vision_detector_node`（使用 Gazebo 专用手眼标定 `configs/hand_eye_calib_gazebo.yaml` 实时 ONNX + OBB 检测）；
7. `grasp_action_server_node`（提供 `/grasp/pick_and_place` Action 服务 + 键盘遥操作支持）；
8. 可选 `rviz2`（实时查看 3D 机械臂 TF 与俯拍相机画面，默认开启，可用 `use_rviz:=false` 关闭省内存）。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    pkg = FindPackageShare("arm_vision_grasp_ros2")

    use_rviz = LaunchConfiguration("use_rviz")
    use_sim_time = LaunchConfiguration("use_sim_time")
    project_root = LaunchConfiguration("project_root")
    weights_file = LaunchConfiguration("weights_file")

    world_path = PathJoinSubstitution([pkg, "worlds", "desktop_grasp_world.sdf"])
    worlds_dir = PathJoinSubstitution([pkg, "worlds"])
    urdf_path = PathJoinSubstitution([pkg, "urdf", "desktop_arm_6dof.urdf.xacro"])
    bridge_cfg = PathJoinSubstitution([pkg, "config", "gazebo_bridge.yaml"])
    rviz_cfg = PathJoinSubstitution([pkg, "config", "arm_grasp.rviz"])

    robot_description = ParameterValue(
        Command([FindExecutable(name="xacro"), " ", urdf_path]),
        value_type=str,
    )

    set_gz_resource = SetEnvironmentVariable(name="GZ_SIM_RESOURCE_PATH", value=worlds_dir)

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_sim.launch.py"])
        ),
        launch_arguments={
            "gz_args": ["-r -v 3 ", world_path],
            "on_exit_shutdown": "true",
        }.items(),
    )

    robot_state_pub = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[
            {"robot_description": robot_description},
            {"use_sim_time": use_sim_time},
        ],
    )

    spawn_arm = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("ros_gz_sim"), "launch", "gz_spawn_model.launch.py"])
        ),
        launch_arguments={
            "world": "desktop_grasp_world",
            "topic": "robot_description",
            "entity_name": "desktop_arm_6dof",
            "allow_renaming": "False",
            "x": "0.0",
            "y": "0.0",
            "z": "0.0",
        }.items(),
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="ros_gz_bridge",
        output="screen",
        parameters=[
            {"config_file": bridge_cfg},
            {"use_sim_time": use_sim_time},
        ],
    )

    spawn_objects = ExecuteProcess(
        cmd=["ros2", "run", "arm_vision_grasp_ros2", "spawn_random_scene", "--delay", "3.5", "--fixed"],
        output="screen",
    )

    vision_node = Node(
        package="arm_vision_grasp_ros2",
        executable="vision_detector_node",
        name="vision_detector_node",
        output="screen",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "project_root": project_root,
                "calib_file": "configs/hand_eye_calib_gazebo.yaml",
                "weights_file": weights_file,
                "publish_static_tf": False,
                "conf_threshold": 0.30,
            }
        ],
    )

    action_server = Node(
        package="arm_vision_grasp_ros2",
        executable="grasp_action_server_node",
        name="grasp_action_server_node",
        output="screen",
        parameters=[
            {
                "use_sim_time": use_sim_time,
                "project_root": project_root,
            }
        ],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        output="screen",
        arguments=["-d", rviz_cfg],
        parameters=[{"use_sim_time": use_sim_time}],
        condition=IfCondition(use_rviz),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_rviz", default_value="false"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("project_root", default_value=""),
            DeclareLaunchArgument("weights_file", default_value="weights/best.onnx"),
            set_gz_resource,
            gazebo,
            robot_state_pub,
            spawn_arm,
            bridge,
            spawn_objects,
            vision_node,
            action_server,
            rviz,
        ]
    )
