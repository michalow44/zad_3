from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    robot_nr = LaunchConfiguration('robot_nr')
    bag = LaunchConfiguration('bag')
    rate = LaunchConfiguration('rate')
    rviz_config = LaunchConfiguration('rviz_config')

    default_rviz = PathJoinSubstitution([FindPackageShare('environment_mapping'), 'config', 'slam.rviz'])

    args = [
        DeclareLaunchArgument('robot_nr', default_value='5'),
        DeclareLaunchArgument('bag', default_value=PathJoinSubstitution([
            FindPackageShare('environment_mapping'), 'rosbag', 'rosbag2_2026_01_29-19_48_56_0.mcap'])),
        DeclareLaunchArgument('rate', default_value='1.0'),
        DeclareLaunchArgument('rviz_config', default_value=default_rviz),
    ]

    slam = Node(
        package='environment_mapping',
        executable='slam',
        name='slam_node',
        arguments=[robot_nr],
        parameters=[{'use_sim_time': True}],
        output='screen',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        output='log',
    )

    bag_play = ExecuteProcess(
        cmd=['ros2', 'bag', 'play', bag, '--clock', '-r', rate,
             '--topics', ['/pioneer', robot_nr, '/odom'], ['/pioneer', robot_nr, '/scan'], '/tf', '/tf_static'],
        output='screen',
        condition=IfCondition(PythonExpression(["'", bag, "' != ''"])),
    )

    return LaunchDescription(args + [slam, rviz, bag_play])
