from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_share = FindPackageShare('rgbd_block_shape_vision')
    default_grasp_params = PathJoinSubstitution([
        package_share,
        'config',
        'grasp_params.yaml',
    ])

    grasp_params_arg = DeclareLaunchArgument(
        'grasp_params_file',
        default_value=default_grasp_params,
        description='YAML file containing RGB-D block grasp pose parameters.',
    )

    node = Node(
        package='rgbd_block_shape_vision',
        executable='rgbd_block_grasp_pose_node',
        name='rgbd_block_grasp_pose_node',
        output='screen',
        parameters=[LaunchConfiguration('grasp_params_file')],
    )

    return LaunchDescription([
        grasp_params_arg,
        node,
    ])
