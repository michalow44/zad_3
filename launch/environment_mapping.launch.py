from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='environment_mapping',
            executable='slam_node',
            name='slam_node',
            parameters=[PathJoinSubstitution([
                FindPackageShare('environment_mapping'), 'config', 'slam_params.yaml'])
            ],
        )
    ])

