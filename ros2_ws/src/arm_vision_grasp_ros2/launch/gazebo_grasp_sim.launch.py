"""V2.0 一键启动 Gazebo Harmonic 3D 六轴视觉抓取完整仿真系统！

支持两种场景模式（通过 `scene_mode:=real_desk` 或 `scene_mode:=sim` 一键切换）：
- `scene_mode:=real_desk`（默认！真实数字孪生模式）：
  在你的实拍木纹书桌上生成贴合真实照片的「茶包 / 耳机盒 / 透明喷雾瓶 / 空调遥控器」，
  加载你用 113 张实拍图训练的 `weights/real_desk_best.onnx`，直接用中文指令抓真桌面物品！
- `scene_mode:=sim`（标准彩色工件模式）：
  生成红方块 / 蓝圆柱 / 绿零件盒 / 黄瓶盖并加载 `weights/best.onnx`，用于标准 Benchmark 复现。
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def _build_mode_nodes(context, *args, **kwargs):
    scene_mode = LaunchConfiguration("scene_mode").perform(context)
    occlude_arg = LaunchConfiguration("occlude").perform(context).strip().lower()
    use_sim_time = LaunchConfiguration("use_sim_time")
    project_root = LaunchConfiguration("project_root")

    if scene_mode == "real_desk":
        weights_file = "weights/real_desk_best.onnx"
        class_names = "tea_pack,earbud_case,spray_bottle,remote_control"
        default_target = "tea_pack"
        conf_th = 0.25
        high_conf_th = 0.42
        low_conf_th = 0.25
    else:
        weights_file = "weights/best.onnx"
        class_names = "red_block,blue_cylinder,green_bolt_box,yellow_cap"
        default_target = "red_block"
        conf_th = 0.30
        high_conf_th = 0.75
        low_conf_th = 0.40

    spawn_cmd = [
        "ros2",
        "run",
        "arm_vision_grasp_ros2",
        "spawn_random_scene",
        "--mode",
        scene_mode,
        "--delay",
        "3.5",
    ]
    if occlude_arg in {"true", "1", "yes"}:
        spawn_cmd.append("--occlude")
    else:
        spawn_cmd.append("--fixed")

    spawn_objects = ExecuteProcess(
        cmd=spawn_cmd,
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
                "class_names": class_names,
                "target_class": default_target,
                "publish_static_tf": False,
                "conf_threshold": conf_th,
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
                "high_conf_thresh": high_conf_th,
                "low_conf_thresh": low_conf_th,
            }
        ],
    )
    return [spawn_objects, vision_node, action_server]


def generate_launch_description() -> LaunchDescription:
    pkg = FindPackageShare("arm_vision_grasp_ros2")

    use_rviz = LaunchConfiguration("use_rviz")
    use_sim_time = LaunchConfiguration("use_sim_time")
    project_root = LaunchConfiguration("project_root")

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
            DeclareLaunchArgument("scene_mode", default_value="real_desk", description="real_desk 或 sim"),
            DeclareLaunchArgument("occlude", default_value="false", description="是否开局随机投放压盖/遮挡几何体"),
            DeclareLaunchArgument("use_rviz", default_value="false"),
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("project_root", default_value=""),
            set_gz_resource,
            gazebo,
            robot_state_pub,
            spawn_arm,
            bridge,
            OpaqueFunction(function=_build_mode_nodes),
            rviz,
        ]
    )
